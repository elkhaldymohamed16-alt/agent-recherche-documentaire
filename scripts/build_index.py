#!/usr/bin/env python
"""Construit et persiste l'index multi-signaux dans artifacts/index/."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from src.config import charger_config  # noqa: E402
from src.indexer import SearchIndex  # noqa: E402
from src.ingestion import charger_corpus  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    cfg = charger_config()
    parser = argparse.ArgumentParser(
        description="Indexe un corpus documentaire et sauvegarde l'artefact."
    )
    parser.add_argument("--corpus", type=Path, default=cfg.data_dir)
    parser.add_argument("--output-dir", type=Path, default=cfg.index_dir)
    parser.add_argument(
        "--chunk-mode", choices=["section", "sliding"], default=cfg.chunk_mode
    )
    parser.add_argument("--recursif", action="store_true")
    args = parser.parse_args(argv)

    _, passages, rapport = charger_corpus(
        dossier=args.corpus,
        mode_chunking=args.chunk_mode,
        recursif=args.recursif,
        dedupliquer=True,
        max_mots=cfg.chunk_max_mots,
        overlap_mots=cfg.chunk_overlap_mots,
    )
    index = SearchIndex(
        passages=passages,
        utiliser_stop_words=True,
        max_features_word=cfg.max_features_word,
        max_features_char=cfg.max_features_char,
        lsa_components=cfg.lsa_components,
        bm25_k1=cfg.bm25_k1,
        bm25_b=cfg.bm25_b,
    ).build()
    saved = index.sauvegarder(args.output_dir)
    sortie = {
        "corpus": str(args.corpus),
        "saved_to": str(saved),
        "ingestion": rapport,
        "index_metadata": index.metadata(),
    }
    print(json.dumps(sortie, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
