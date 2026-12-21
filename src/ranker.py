"""Extraction de features IR, fusion hybride et reranking par modèle entraîné."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.config import Settings
from src.indexer import SearchIndex
from src.models import FEATURE_NAMES, AgentResponse, SearchResult
from src.preprocessing import calculer_ngrams, tokeniser

logger = logging.getLogger(__name__)
MESSAGE_ABSTENTION = "Information absente du corpus fourni (similarité insuffisante)."


def extraire_features_candidats(
    question: str,
    index: SearchIndex,
    tfidf_word: np.ndarray,
    tfidf_char: np.ndarray,
    bm25_norm: np.ndarray,
    lsa_cos: np.ndarray,
    q_tokens: list[str],
    candidats: np.ndarray,
) -> np.ndarray:
    """Calcule la matrice float32 alignée sur `FEATURE_NAMES` (invariante d'échelle)."""
    n_cand = len(candidats)
    matrice = np.zeros((n_cand, len(FEATURE_NAMES)), dtype=np.float32)
    q_set = set(q_tokens)
    q_bigrams = calculer_ngrams(q_tokens, n=2)
    q_idf_total = sum(index.bm25.idf_map.get(t, 1.0) for t in q_set) or 1.0

    # Planchers pour éviter que 0.04 / 0.04 = 1.0 sur une requête hors-corpus
    tw_max = max(float(tfidf_word.max()) if len(tfidf_word) else 0.0, 0.15)
    bm_max = max(float(bm25_norm.max()) if len(bm25_norm) else 0.0, 0.25)
    tc_max = max(float(tfidf_char.max()) if len(tfidf_char) else 0.0, 0.15)

    for row_i, doc_idx in enumerate(candidats):
        p_toks = index.tokens_passages[doc_idx]
        p_set = set(p_toks)
        inter = q_set & p_set
        union_len = len(q_set | p_set) or 1
        jaccard = len(inter) / union_len
        coverage = len(inter) / len(q_set) if q_set else 0.0
        bigram_ov = (
            len(q_bigrams & index.bigrams_passages[doc_idx]) / len(q_bigrams)
            if q_bigrams
            else 0.0
        )
        title_ov = (
            len(q_set & index.tokens_titres[doc_idx]) / len(q_set) if q_set else 0.0
        )
        idf_ov = sum(index.bm25.idf_map.get(t, 1.0) for t in inter) / q_idf_total

        tw_val = float(tfidf_word[doc_idx])
        tc_val = float(tfidf_char[doc_idx])
        bm_val = float(bm25_norm[doc_idx])
        ls_val = float(lsa_cos[doc_idx])

        matrice[row_i, 0] = tw_val
        matrice[row_i, 1] = tc_val
        matrice[row_i, 2] = bm_val
        matrice[row_i, 3] = ls_val
        matrice[row_i, 4] = min(tw_val / tw_max, 1.0)
        matrice[row_i, 5] = min(bm_val / bm_max, 1.0)
        matrice[row_i, 6] = min(tc_val / tc_max, 1.0)
        matrice[row_i, 7] = jaccard
        matrice[row_i, 8] = coverage
        matrice[row_i, 9] = bigram_ov
        matrice[row_i, 10] = title_ov
        matrice[row_i, 11] = idf_ov

    return matrice


def _selectionner_candidats(
    n_passages: int,
    tfidf_word: np.ndarray,
    tfidf_char: np.ndarray,
    bm25_norm: np.ndarray,
    lsa_cos: np.ndarray,
) -> np.ndarray:
    """Sélectionne un sous-ensemble compact de candidats pour les grands corpus."""
    if n_passages <= 250:
        return np.arange(n_passages, dtype=np.int32)
    pools = [
        np.argsort(tfidf_word)[::-1][:60],
        np.argsort(bm25_norm)[::-1][:60],
        np.argsort(tfidf_char)[::-1][:40],
        np.argsort(lsa_cos)[::-1][:30],
    ]
    return np.unique(np.concatenate(pools)).astype(np.int32)


class HybridRanker:
    """Classe les passages selon le mode choisi et gère l'abstention contrôlée."""

    def __init__(
        self,
        settings: Settings,
        model_bundle: dict[str, Any] | None = None,
        domain_bundle: dict[str, Any] | None = None,
    ) -> None:
        self.settings = settings
        self.model_bundle = model_bundle
        self.domain_bundle = domain_bundle

    @classmethod
    def charger_depuis_disque(cls, settings: Settings) -> HybridRanker:
        """Charge les modèles entraînés si présents dans `artifacts/model/`."""
        model_bundle = None
        domain_bundle = None
        reranker_path = Path(settings.model_dir) / "reranker.joblib"
        domain_path = Path(settings.model_dir) / "domain_classifier.joblib"

        if settings.auto_load_model and reranker_path.exists():
            try:
                model_bundle = joblib.load(reranker_path)
            except Exception as exc:
                logger.warning("Impossible de charger %s : %s", reranker_path, exc)

        if settings.auto_load_model and domain_path.exists():
            try:
                domain_bundle = joblib.load(domain_path)
            except Exception as exc:
                logger.warning("Impossible de charger %s : %s", domain_path, exc)

        return cls(settings, model_bundle=model_bundle, domain_bundle=domain_bundle)

    def _predire_domaine(self, question: str) -> tuple[str | None, float | None]:
        if not self.domain_bundle:
            return None, None
        vectorizer = self.domain_bundle.get("vectorizer")
        clf = self.domain_bundle.get("estimator")
        classes = self.domain_bundle.get("classes")
        if vectorizer is None or clf is None or classes is None:
            return None, None
        q_vec = vectorizer.transform([question])
        probas = clf.predict_proba(q_vec)[0]
        idx = int(np.argmax(probas))
        return str(classes[idx]), round(float(probas[idx]), 4)

    def _seuil_effectif(self, mode: str, override: float | None) -> float:
        if override is not None:
            return float(override)
        if mode == "bm25":
            return self.settings.seuil_bm25
        if mode == "lsa":
            return self.settings.seuil_lsa
        if mode == "ml" and self.model_bundle is not None:
            return float(self.model_bundle.get("threshold", self.settings.seuil_proba))
        return self.settings.seuil_abstention

    def repondre(
        self,
        question: str,
        index: SearchIndex,
        top_k: int | None = None,
        mode: str | None = None,
        seuil_override: float | None = None,
    ) -> AgentResponse:
        """Exécute la recherche, applique l'abstention et renvoie la réponse sourcée."""
        t0 = time.perf_counter()
        if not isinstance(question, str) or not question.strip():
            raise ValueError("La question ne doit pas être vide.")

        mode_actif = (mode or self.settings.retrieval_mode).strip().lower()
        k = int(top_k if top_k is not None else self.settings.top_k)
        q_tokens = tokeniser(question, retirer_stop_words=True, appliquer_stem=True)

        tfidf_word = index.scores_tfidf_word(question)
        tfidf_char = index.scores_tfidf_char(question)
        bm25_norm = index.scores_bm25(q_tokens)
        lsa_cos = index.scores_lsa(question)

        candidats = _selectionner_candidats(
            len(index.passages), tfidf_word, tfidf_char, bm25_norm, lsa_cos
        )
        probas_map: dict[int, float] = {}

        if mode_actif == "tfidf":
            scores_cand = tfidf_word[candidats]
        elif mode_actif == "bm25":
            scores_cand = bm25_norm[candidats]
        elif mode_actif == "lsa":
            scores_cand = lsa_cos[candidats]
        elif mode_actif in ("hybrid", "ml"):
            if mode_actif == "ml" and self.model_bundle is None:
                raise ValueError("Modèle ML absent")
            if self.model_bundle is not None:
                feats = extraire_features_candidats(
                    question,
                    index,
                    tfidf_word,
                    tfidf_char,
                    bm25_norm,
                    lsa_cos,
                    q_tokens,
                    candidats,
                )
                estimator = self.model_bundle["estimator"]
                probas = estimator.predict_proba(feats)[:, 1].astype(np.float32)
                sans_signal = (
                    (tfidf_word[candidats] < 0.06)
                    & (bm25_norm[candidats] < 0.14)
                    & (tfidf_char[candidats] < 0.16)
                )
                probas = np.where(sans_signal, 0.0, probas)
                # Le seuil calibré par paire ne décide pas du rejet en mode hybride.
                # Le signal lexical limite les faux positifs hors corpus.
                scores_cand = (
                    probas
                    if mode_actif == "ml"
                    else tfidf_word[candidats]
                    * (
                        1.0
                        + 0.20 * probas
                        + 0.10 * bm25_norm[candidats]
                        + 0.05 * np.maximum(0, lsa_cos[candidats])
                    )
                )
                if mode_actif == "hybrid":
                    lexical = tfidf_word[candidats]
                    gate = self._seuil_effectif(mode_actif, seuil_override)
                    scores_cand = np.where(lexical >= gate, scores_cand, lexical)
                for c_idx, p_val in zip(candidats.tolist(), probas.tolist()):
                    probas_map[c_idx] = float(p_val)
            else:
                scores_cand = (
                    0.45 * tfidf_word[candidats]
                    + 0.25 * bm25_norm[candidats]
                    + 0.15 * tfidf_char[candidats]
                    + 0.15 * lsa_cos[candidats]
                ).astype(np.float32)
        else:
            raise ValueError(f"Mode de recherche inconnu : {mode_actif}")

        seuil = self._seuil_effectif(mode_actif, seuil_override)
        ordre_local = np.argsort(scores_cand)[::-1][:k]
        meilleur_score = float(scores_cand[ordre_local[0]]) if len(ordre_local) else 0.0

        resultats: list[SearchResult] = []
        for pos in ordre_local:
            sc = float(scores_cand[pos])
            if sc <= 0:
                continue
            doc_idx = int(candidats[pos])
            resultats.append(
                SearchResult(
                    passage=index.passages[doc_idx],
                    score=sc,
                    score_tfidf=float(tfidf_word[doc_idx]),
                    score_bm25=float(bm25_norm[doc_idx]),
                    score_lsa=float(lsa_cos[doc_idx]),
                    score_char=float(tfidf_char[doc_idx]),
                    proba_pertinence=probas_map.get(doc_idx),
                )
            )

        domaine, conf_domaine = self._predire_domaine(question)
        latence_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if meilleur_score < seuil or not resultats:
            return AgentResponse(
                question=question,
                abstention=True,
                reponse=MESSAGE_ABSTENTION,
                score_max=round(meilleur_score, 4),
                citations=[],
                mode=mode_actif,
                seuil=round(seuil, 4),
                latence_ms=latence_ms,
                domaine_predit=domaine,
                confiance_domaine=conf_domaine,
            )

        top = resultats[0].passage
        return AgentResponse(
            question=question,
            abstention=False,
            reponse=f"D'après {top.source} ({top.section}) : {top.texte}",
            score_max=round(meilleur_score, 4),
            citations=[r.to_citation_dict() for r in resultats],
            mode=mode_actif,
            seuil=round(seuil, 4),
            latence_ms=latence_ms,
            domaine_predit=domaine,
            confiance_domaine=conf_domaine,
        )
