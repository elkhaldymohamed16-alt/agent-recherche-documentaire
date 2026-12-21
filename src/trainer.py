"""Entraînement scalable de modèles ML de reranking, abstention et routage."""

from __future__ import annotations

import json
import logging
import zlib
from src.preprocessing import normaliser_accents
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models import FEATURE_NAMES

logger = logging.getLogger(__name__)


def _charger_dataset_features(
    chemin: Path, max_rows: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Charge un fichier `.npz` ou un dossier de shards `.npz`."""
    if chemin.is_dir():
        fichiers = sorted(chemin.glob("*.npz"))
    else:
        fichiers = [chemin]
    if not fichiers:
        raise FileNotFoundError(f"Aucun shard .npz trouvé dans {chemin}")

    xs, ys, gs = [], [], []
    total = 0
    for f in fichiers:
        with np.load(f) as data:
            x = data["X"].astype(np.float32, copy=False)
            y = data["y"].astype(np.uint8, copy=False)
            g = data["groups"].astype(np.int32, copy=False)
        if max_rows is not None and total + len(y) > max_rows:
            reste = max_rows - total
            xs.append(x[:reste])
            ys.append(y[:reste])
            gs.append(g[:reste])
            total += reste
            break
        xs.append(x)
        ys.append(y)
        gs.append(g)
        total += len(y)

    return np.vstack(xs), np.concatenate(ys), np.concatenate(gs)


def _split_par_groupes(
    groups: np.ndarray, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Découpe en train(70%) / val(10%) / calibration(10%) / test(10%) sans fuite."""
    uniques = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniques)

    n = len(uniques)
    if n < 10:
        raise ValueError("Au moins 10 groupes distincts requis")

    i1 = int(0.70 * n)
    i2 = int(0.80 * n)
    i3 = int(0.90 * n)
    g_train = set(uniques[:i1].tolist())
    g_val = set(uniques[i1:i2].tolist())
    g_cal = set(uniques[i2:i3].tolist())

    m_train = np.fromiter((g in g_train for g in groups), dtype=bool, count=len(groups))
    m_val = np.fromiter((g in g_val for g in groups), dtype=bool, count=len(groups))
    m_cal = np.fromiter((g in g_cal for g in groups), dtype=bool, count=len(groups))
    m_test = ~(m_train | m_val | m_cal)
    return (
        np.flatnonzero(m_train),
        np.flatnonzero(m_val),
        np.flatnonzero(m_cal),
        np.flatnonzero(m_test),
    )


def _evaluer_probas(
    y_true: np.ndarray, probas: np.ndarray, seuil: float = 0.5
) -> dict[str, Any]:
    """Calcule l'ensemble des métriques binaires et la matrice de confusion."""
    preds = (probas >= seuil).astype(np.uint8)
    binaire_ok = len(np.unique(y_true)) >= 2
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "threshold": round(float(seuil), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probas)), 5)
        if binaire_ok
        else 0.0,
        "pr_auc": round(float(average_precision_score(y_true, probas)), 5)
        if binaire_ok
        else 0.0,
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 5),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 5),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 5),
        "fpr": round(float(fpr), 5),
        "log_loss": round(float(log_loss(y_true, np.clip(probas, 1e-6, 1 - 1e-6))), 5)
        if binaire_ok
        else 0.0,
        "brier": round(float(brier_score_loss(y_true, probas)), 5),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def _calibrer_seuil(
    y_cal: np.ndarray, probas_cal: np.ndarray, max_fpr: float = 0.04
) -> tuple[float, list[dict[str, float]]]:
    """Sélectionne le seuil maximisant le F1 sous contrainte de faux positifs."""
    courbe: list[dict[str, float]] = []
    meilleur_seuil = 0.5
    meilleur_f1 = -1.0
    fallback_seuil = 0.5
    fallback_f1 = -1.0

    for t in np.linspace(0.10, 0.90, 33):
        m = _evaluer_probas(y_cal, probas_cal, seuil=float(t))
        courbe.append(
            {
                "threshold": round(float(t), 3),
                "f1": m["f1"],
                "precision": m["precision"],
                "recall": m["recall"],
                "fpr": m["fpr"],
            }
        )
        if m["f1"] > fallback_f1:
            fallback_f1 = m["f1"]
            fallback_seuil = float(t)
        if m["fpr"] <= max_fpr and m["f1"] > meilleur_f1:
            meilleur_f1 = m["f1"]
            meilleur_seuil = float(t)

    seuil_final = meilleur_seuil if meilleur_f1 >= 0 else fallback_seuil
    return round(seuil_final, 4), courbe


def _entrainer_sgd_out_of_core(
    x_train: np.ndarray, y_train: np.ndarray, seed: int, batch_size: int = 50_000
) -> Pipeline:
    """Entraîne un SGDClassifier log-loss par mini-batches (scalabilité 1M+)."""
    scaler = StandardScaler()
    clf = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-4,
        random_state=seed,
    )
    classes = np.array([0, 1], dtype=np.uint8)
    n = len(y_train)
    for start in range(0, n, batch_size):
        scaler.partial_fit(x_train[start : start + batch_size])
    for start in range(0, n, batch_size):
        xb = scaler.transform(x_train[start : start + batch_size])
        yb = y_train[start : start + batch_size]
        clf.partial_fit(xb, yb, classes=classes)
    return Pipeline([("scaler", scaler), ("clf", clf)])


def entrainer_reranker(
    features_path: Path,
    output_dir: Path,
    max_rows: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare 3 modèles supervisés, calibre le meilleur et sauvegarde l'artefact."""
    output_dir.mkdir(parents=True, exist_ok=True)
    x_all, y_all, groups = _charger_dataset_features(features_path, max_rows=max_rows)
    idx_tr, idx_va, idx_cal, idx_te = _split_par_groupes(groups, seed=seed)

    x_tr, y_tr = x_all[idx_tr], y_all[idx_tr]
    x_va, y_va = x_all[idx_va], y_all[idx_va]
    x_cal, y_cal = x_all[idx_cal], y_all[idx_cal]
    x_te, y_te = x_all[idx_te], y_all[idx_te]

    candidats: dict[str, tuple[Any, float]] = {}

    t0 = time.perf_counter()
    lr = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=400, random_state=seed)),
        ]
    )
    lr.fit(x_tr, y_tr)
    candidats["logistic_regression"] = (lr, time.perf_counter() - t0)

    t0 = time.perf_counter()
    sgd = _entrainer_sgd_out_of_core(x_tr, y_tr, seed=seed)
    candidats["sgd_log_loss_minibatch"] = (sgd, time.perf_counter() - t0)

    t0 = time.perf_counter()
    hgb = HistGradientBoostingClassifier(
        max_iter=180,
        max_depth=5,
        learning_rate=0.07,
        l2_regularization=2.0,
        monotonic_cst=[1] * len(FEATURE_NAMES),
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )
    hgb.fit(x_tr, y_tr)
    candidats["hist_gradient_boosting"] = (hgb, time.perf_counter() - t0)

    resultats_val: dict[str, dict[str, Any]] = {}
    meilleur_nom = ""
    meilleur_score = (-1.0, -1.0)

    for nom, (modele, duree) in candidats.items():
        probas_va = modele.predict_proba(x_va)[:, 1]
        metrics = _evaluer_probas(y_va, probas_va, seuil=0.5)
        metrics["train_seconds"] = round(float(duree), 2)
        resultats_val[nom] = metrics
        cle = (metrics["pr_auc"], metrics["f1"])
        if cle > meilleur_score:
            meilleur_score = cle
            meilleur_nom = nom

    meilleur_modele = candidats[meilleur_nom][0]
    probas_cal = meilleur_modele.predict_proba(x_cal)[:, 1]
    seuil_opt, courbe_seuil = _calibrer_seuil(y_cal, probas_cal, max_fpr=0.04)

    probas_te = meilleur_modele.predict_proba(x_te)[:, 1]
    metrics_test = _evaluer_probas(y_te, probas_te, seuil=seuil_opt)

    coefs_lr = {
        feat: round(float(w), 5)
        for feat, w in zip(FEATURE_NAMES, lr.named_steps["clf"].coef_[0].tolist())
    }

    trained_at = datetime.now(timezone.utc).isoformat()
    bundle = {
        "model_name": meilleur_nom,
        "estimator": meilleur_modele,
        "feature_names": list(FEATURE_NAMES),
        "threshold": seuil_opt,
        "training_rows": int(len(y_all)),
        "split_sizes": {
            "train": int(len(y_tr)),
            "val": int(len(y_va)),
            "calibration": int(len(y_cal)),
            "test": int(len(y_te)),
        },
        "trained_at": trained_at,
        "test_metrics": metrics_test,
        "version": "2.0.0",
    }
    joblib.dump(bundle, output_dir / "reranker.joblib", compress=3)

    rapport = {
        "version": "2.0.0",
        "trained_at": trained_at,
        "dataset_path": str(features_path),
        "total_rows": int(len(y_all)),
        "positive_rate": round(float(y_all.mean()), 5),
        "split_sizes": bundle["split_sizes"],
        "selected_model": meilleur_nom,
        "calibrated_threshold": seuil_opt,
        "validation_comparison": resultats_val,
        "test_metrics": metrics_test,
        "logistic_coefficients": coefs_lr,
        "threshold_curve": courbe_seuil,
    }
    (output_dir / "training_report.json").write_text(
        json.dumps(rapport, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return rapport


def entrainer_classifieur_domaine(
    jsonl_path: Path,
    output_dir: Path,
    max_rows: int | None = None,
    batch_size: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Entraîne un routeur de domaine en streaming (`HashingVectorizer` + SGD)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    vectorizer = HashingVectorizer(
        n_features=2**16,
        ngram_range=(1, 2),
        alternate_sign=False,
        norm="l2",
    )
    classes_set: set[str] = set()
    total_lues = 0
    with jsonl_path.open("r", encoding="utf-8") as f:
        for ligne in f:
            if not ligne.strip():
                continue
            obj = json.loads(ligne)
            classes_set.add(str(obj["domain"]))
            total_lues += 1
            if max_rows is not None and total_lues >= max_rows:
                break

    classes = sorted(classes_set)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    clf = SGDClassifier(loss="log_loss", alpha=1e-5, random_state=seed)

    batch_txts: list[str] = []
    batch_y: list[int] = []
    val_txts: list[str] = []
    val_y: list[int] = []
    lues = 0
    validation_seen = set()
    idx_classes = np.arange(len(classes), dtype=np.int32)
    t0 = time.perf_counter()

    with jsonl_path.open("r", encoding="utf-8") as f:
        for ligne in f:
            if not ligne.strip():
                continue
            obj = json.loads(ligne)
            texte = str(obj["text"])
            label = class_to_idx[str(obj["domain"])]
            lues += 1
            key = " ".join(normaliser_accents(texte.casefold()).split())
            if zlib.crc32(key.encode()) % 10 == 0:
                if key not in validation_seen:
                    val_txts.append(texte)
                    val_y.append(label)
                    validation_seen.add(key)
            else:
                batch_txts.append(texte)
                batch_y.append(label)
                if len(batch_txts) >= batch_size:
                    xv = vectorizer.transform(batch_txts)
                    clf.partial_fit(
                        xv, np.array(batch_y, dtype=np.int32), classes=idx_classes
                    )
                    batch_txts.clear()
                    batch_y.clear()
            if max_rows is not None and lues >= max_rows:
                break

    if batch_txts:
        xv = vectorizer.transform(batch_txts)
        clf.partial_fit(xv, np.array(batch_y, dtype=np.int32), classes=idx_classes)

    x_val = vectorizer.transform(val_txts)
    preds = clf.predict(x_val)
    y_val_arr = np.array(val_y, dtype=np.int32)
    acc = float((preds == y_val_arr).mean()) if len(y_val_arr) else 0.0
    duree = round(time.perf_counter() - t0, 2)

    bundle = {
        "vectorizer": vectorizer,
        "estimator": clf,
        "classes": classes,
        "total_rows": lues,
        "val_accuracy": round(acc, 5),
        "train_seconds": duree,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(bundle, output_dir / "domain_classifier.joblib", compress=3)
    rapport = {
        "classes": classes,
        "total_rows": lues,
        "val_rows": len(y_val_arr),
        "val_accuracy": round(acc, 5),
        "train_seconds": duree,
    }
    (output_dir / "domain_report.json").write_text(
        json.dumps(rapport, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return rapport
