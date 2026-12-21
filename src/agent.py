#!/usr/bin/env python
"""Façade principale de l'agent de recherche documentaire (modulaire v2)."""

from __future__ import annotations

import argparse
import json
import logging
import threading
from pathlib import Path
from typing import Any

from src.config import (
    DOSSIER_SAMPLE,
    RACINE,
    SEUIL_ABSTENTION,
    Settings,
    charger_config,
)
from src.indexer import SearchIndex
from src.ingestion import charger_corpus, charger_passages
from src.models import Passage
from src.preprocessing import STOP_WORDS_FR
from src.ranker import HybridRanker

__all__ = [
    "RACINE",
    "DOSSIER_SAMPLE",
    "SEUIL_ABSTENTION",
    "STOP_WORDS_FR",
    "Passage",
    "DocumentAgent",
    "charger_passages",
    "rechercher",
    "reinitialiser_cache",
    "main",
]

logger = logging.getLogger(__name__)
_CACHE_LOCK = threading.Lock()
_CACHE_INDEX: dict[tuple[Any, ...], SearchIndex] = {}


def _signature_dossier(
    dossier: Path, recursif: bool
) -> tuple[tuple[str, int, int], ...]:
    if not dossier.exists():
        return ()
    it = dossier.rglob("*") if recursif else dossier.iterdir()
    entrees: list[tuple[str, int, int]] = []
    for p in sorted(it):
        if p.is_file() and p.suffix.lower() in {".md", ".markdown", ".txt", ".pdf"}:
            st = p.stat()
            entrees.append((str(p.relative_to(dossier)), st.st_size, st.st_mtime_ns))
    return tuple(entrees)


def obtenir_index(
    dossier: Path = DOSSIER_SAMPLE,
    mode_chunking: str = "section",
    recursif: bool = False,
    settings: Settings | None = None,
) -> SearchIndex:
    """Construit ou réutilise en cache l'index de recherche d'un dossier."""
    cfg = settings or charger_config()
    cle = (
        str(dossier.resolve()),
        _signature_dossier(dossier, recursif),
        mode_chunking,
        recursif,
        cfg.chunk_max_mots,
        cfg.chunk_overlap_mots,
        cfg.max_features_word,
        cfg.max_features_char,
        cfg.lsa_components,
        cfg.bm25_k1,
        cfg.bm25_b,
    )
    with _CACHE_LOCK:
        if cle in _CACHE_INDEX:
            return _CACHE_INDEX[cle]

    _, passages, _ = charger_corpus(
        dossier=dossier,
        mode_chunking=mode_chunking,
        recursif=recursif,
        dedupliquer=(mode_chunking == "sliding"),
        max_mots=cfg.chunk_max_mots,
        overlap_mots=cfg.chunk_overlap_mots,
    )
    if not passages:
        raise FileNotFoundError(f"Aucun document exploitable dans {dossier}")

    index = SearchIndex(
        passages=passages,
        utiliser_stop_words=True,
        max_features_word=cfg.max_features_word,
        max_features_char=cfg.max_features_char,
        lsa_components=cfg.lsa_components,
        bm25_k1=cfg.bm25_k1,
        bm25_b=cfg.bm25_b,
    ).build()

    with _CACHE_LOCK:
        _CACHE_INDEX[cle] = index
    return index


def reinitialiser_cache() -> None:
    """Vide le cache mémoire des index construits."""
    with _CACHE_LOCK:
        _CACHE_INDEX.clear()


class DocumentAgent:
    """Agent complet gérant indexation, modèles entraînés et requêtes."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or charger_config()
        self.index: SearchIndex | None = None
        self.ranker = HybridRanker.charger_depuis_disque(self.settings)

    def charger(self, forcer_reconstruction: bool = False) -> SearchIndex:
        """Charge l'index persisté ou construit l'index depuis `data_dir`."""
        recursif = self.settings.data_dir.resolve() != DOSSIER_SAMPLE.resolve()
        if (
            not forcer_reconstruction
            and (self.settings.index_dir / "search_index.joblib").exists()
        ):
            try:
                self.index = SearchIndex.charger(self.settings.index_dir)
                return self.index
            except Exception as exc:
                logger.warning(
                    "Index persisté ignoré (%s) : %s", self.settings.index_dir, exc
                )
        self.index = obtenir_index(
            dossier=self.settings.data_dir,
            mode_chunking=self.settings.chunk_mode,
            recursif=recursif,
            settings=self.settings,
        )
        return self.index

    def demander(
        self,
        question: str,
        top_k: int | None = None,
        mode: str | None = None,
        seuil: float | None = None,
    ) -> dict[str, Any]:
        """Traite une question et renvoie la réponse JSON-compatible."""
        if self.index is None:
            self.charger()
        assert self.index is not None
        rep = self.ranker.repondre(
            question=question,
            index=self.index,
            top_k=top_k,
            mode=mode,
            seuil_override=seuil,
        )
        return rep.to_dict()

    def etat(self) -> dict[str, Any]:
        """Retourne l'état courant du moteur, de l'index et du modèle ML."""
        if self.index is None:
            self.charger()
        assert self.index is not None
        meta = self.index.metadata()
        meta["mode_defaut"] = self.settings.retrieval_mode
        meta["seuil_abstention"] = self.settings.seuil_abstention
        meta["modele_ml_charge"] = self.ranker.model_bundle is not None
        meta["routeur_domaine_charge"] = self.ranker.domain_bundle is not None
        if self.ranker.model_bundle is not None:
            meta["modele_ml_nom"] = self.ranker.model_bundle.get("model_name")
            meta["modele_ml_lignes"] = self.ranker.model_bundle.get("training_rows")
            meta["seuil_proba"] = self.ranker.model_bundle.get("threshold")
        return meta


def rechercher(
    question: str,
    dossier: Path = DOSSIER_SAMPLE,
    top_k: int = 3,
    mode: str | None = None,
    seuil: float | None = None,
) -> dict[str, Any]:
    """Point d'entrée compatible avec le squelette initial (S1-4)."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("La question ne doit pas être vide.")
    cfg = charger_config()
    recursif = Path(dossier).resolve() != DOSSIER_SAMPLE.resolve()
    index = obtenir_index(
        dossier=Path(dossier),
        mode_chunking="section",
        recursif=recursif,
        settings=cfg,
    )
    ranker = HybridRanker.charger_depuis_disque(cfg)
    rep = ranker.repondre(
        question=question,
        index=index,
        top_k=top_k,
        mode=mode or "tfidf",
        seuil_override=seuil,
    )
    return rep.to_dict()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Agent de recherche documentaire avec citations et abstention."
    )
    parser.add_argument("question", nargs="*", help="Question posée au corpus.")
    parser.add_argument(
        "--mode",
        choices=["tfidf", "bm25", "lsa", "hybrid", "ml"],
        default="tfidf",
        help="Stratégie de recherche.",
    )
    parser.add_argument("--top-k", type=int, default=3, help="Nombre de citations.")
    parser.add_argument("--dossier", type=Path, default=DOSSIER_SAMPLE)
    args = parser.parse_args(argv)
    if not args.question:
        parser.print_help()
        return 2
    res = rechercher(
        " ".join(args.question),
        dossier=args.dossier,
        top_k=args.top_k,
        mode=args.mode,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
