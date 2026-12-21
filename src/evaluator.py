"""Évaluation reproductible et comparaison multi-expériences (L2 vs L3 vs ML)."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from src.config import Settings
from src.indexer import SearchIndex
from src.ingestion import charger_passages
from src.ranker import HybridRanker


def _extraire_question(item: dict[str, Any]) -> str:
    return str(item.get("question") or item.get("query") or "").strip()


def _est_hors_corpus(item: dict[str, Any]) -> bool:
    if "hors_corpus" in item:
        return bool(item["hors_corpus"])
    if "in_corpus" in item:
        return not bool(item["in_corpus"])
    type_q = str(item.get("type", "")).lower()
    return any(
        mot in type_q
        for mot in ("hors", "out", "absent", "abstention", "negatif", "unanswerable")
    )


def _sources_attendues(item: dict[str, Any]) -> set[str]:
    for cle in ("sources_attendues", "expected_sources"):
        if cle in item and isinstance(item[cle], list):
            return {str(s) for s in item[cle] if s}
    for cle in ("source_attendue", "expected_source", "source"):
        val = item.get(cle)
        if isinstance(val, str) and val.strip():
            return {s.strip() for s in val.split(" + ") if s.strip()}
    return set()


def evaluer_configuration(
    questions: list[dict[str, Any]],
    index: SearchIndex,
    ranker: HybridRanker,
    mode: str,
    seuil: float | None = None,
    nom_exp: str = "EXP",
) -> dict[str, Any]:
    """Mesure Recall@1, Recall@3, MRR, abstention, citations inventées et latence."""
    passages_valides = {(p.source, p.section, p.texte) for p in index.passages}
    nb_couvert = 0
    nb_hors = 0
    hits_top1 = 0
    hits_top3 = 0
    somme_rr = 0.0
    abstentions_hors_ok = 0
    fausses_abstentions = 0
    citations_inventees = 0
    latences: list[float] = []
    details: list[dict[str, Any]] = []

    for item in questions:
        q = _extraire_question(item)
        if not q:
            continue
        hors = _est_hors_corpus(item)
        attendues = set() if hors else _sources_attendues(item)
        rep = ranker.repondre(q, index=index, top_k=3, mode=mode, seuil_override=seuil)
        latences.append(rep.latence_ms)

        for cit in rep.citations:
            cle = (cit["source"], cit["section"], cit["texte"])
            if cle not in passages_valides:
                citations_inventees += 1

        sources_ret = [c["source"] for c in rep.citations]
        if hors:
            nb_hors += 1
            if rep.abstention:
                abstentions_hors_ok += 1
            statut = "OK" if rep.abstention else "EC"
        else:
            nb_couvert += 1
            if rep.abstention:
                fausses_abstentions += 1
                statut = "FAUX_REFUS"
            elif attendues:
                hit1 = sources_ret[0] in attendues if sources_ret else False
                hit3 = bool(attendues.intersection(sources_ret[:3]))
                if hit1:
                    hits_top1 += 1
                if hit3:
                    hits_top3 += 1
                    for rang, src in enumerate(sources_ret[:3], start=1):
                        if src in attendues:
                            somme_rr += 1.0 / rang
                            break
                statut = (
                    "OK"
                    if attendues.issubset(sources_ret[:3])
                    else ("PARTIEL" if hit3 else "MISS")
                )
            else:
                raise ValueError(f"Source attendue absente : {q}")

        details.append(
            {
                "question": q,
                "hors_corpus": hors,
                "attendues": sorted(attendues),
                "abstention": rep.abstention,
                "score_max": rep.score_max,
                "sources_retournees": sources_ret,
                "statut": statut,
                "latence_ms": rep.latence_ms,
            }
        )

    recall1 = round(hits_top1 / nb_couvert, 4) if nb_couvert else 0.0
    recall3 = round(hits_top3 / nb_couvert, 4) if nb_couvert else 0.0
    mrr = round(somme_rr / nb_couvert, 4) if nb_couvert else 0.0
    taux_abs = round(abstentions_hors_ok / nb_hors, 4) if nb_hors else 0.0
    lat_moy = round(statistics.mean(latences), 2) if latences else 0.0
    lat_sorted = sorted(latences)
    p95 = lat_sorted[int(0.95 * (len(lat_sorted) - 1))] if lat_sorted else 0.0

    return {
        "experience": nom_exp,
        "mode": mode,
        "seuil": ranker._seuil_effectif(mode, seuil),
        "nb_questions": len(details),
        "nb_couvertes": nb_couvert,
        "nb_hors_corpus": nb_hors,
        "recall_at_1": recall1,
        "recall_at_3": recall3,
        "mrr": mrr,
        "taux_abstention_hors_corpus": taux_abs,
        "fausses_abstentions": fausses_abstentions,
        "couverture_complete_at_3": round(
            sum(d["statut"] == "OK" and bool(d["attendues"]) for d in details)
            / max(1, nb_couvert),
            4,
        ),
        "citations_inventees": citations_inventees,
        "latence_moyenne_ms": lat_moy,
        "latence_p95_ms": round(p95, 2),
        "details": details,
    }


def lancer_comparaison_experiences(
    dossier_corpus: Path,
    fichier_questions: Path,
    settings: Settings,
    dossier_rapport: Path | None = None,
) -> dict[str, Any]:
    """Compare EXP-01 (sans stop words), EXP-02 (TF-IDF FR) et EXP-03 (hybride)."""
    questions = json.loads(fichier_questions.read_text(encoding="utf-8"))
    passages = charger_passages(dossier_corpus, mode_chunking=settings.chunk_mode)

    index_brut = SearchIndex(
        passages,
        utiliser_stop_words=False,
        max_features_word=settings.max_features_word,
        max_features_char=settings.max_features_char,
        lsa_components=settings.lsa_components,
        bm25_k1=settings.bm25_k1,
        bm25_b=settings.bm25_b,
    ).build()
    index_fr = SearchIndex(
        passages,
        utiliser_stop_words=True,
        max_features_word=settings.max_features_word,
        max_features_char=settings.max_features_char,
        lsa_components=settings.lsa_components,
        bm25_k1=settings.bm25_k1,
        bm25_b=settings.bm25_b,
    ).build()
    ranker = HybridRanker.charger_depuis_disque(settings)

    exp1 = evaluer_configuration(
        questions,
        index_brut,
        ranker,
        mode="tfidf",
        seuil=settings.seuil_abstention,
        nom_exp="EXP-01 TF-IDF brut (sans stop words)",
    )
    exp2 = evaluer_configuration(
        questions,
        index_fr,
        ranker,
        mode="tfidf",
        seuil=settings.seuil_abstention,
        nom_exp=f"EXP-02 TF-IDF FR (stop words, seuil {settings.seuil_abstention:.2f})",
    )
    exp3 = evaluer_configuration(
        questions,
        index_fr,
        ranker,
        mode="hybrid",
        nom_exp="EXP-03 Hybride (TF-IDF + BM25 + LSA + ML)",
    )

    autres = [
        evaluer_configuration(questions, index_fr, ranker, mode=m, nom_exp=label)
        for m, label in [("bm25", "BM25"), ("lsa", "LSA"), ("ml", "ML seul")]
        if m != "ml" or ranker.model_bundle is not None
    ]
    rapport = {
        "corpus": str(dossier_corpus),
        "nb_passages": len(passages),
        "fichier_questions": str(fichier_questions),
        "experiences": [exp1, exp2, *autres, exp3],
    }

    if dossier_rapport is not None:
        dossier_rapport.mkdir(parents=True, exist_ok=True)
        (dossier_rapport / "evaluation_report.json").write_text(
            json.dumps(rapport, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return rapport
