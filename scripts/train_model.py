#!/usr/bin/env python
"""Entraîne et compare les modèles ML de reranking + le routeur de domaine."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from src.config import charger_config  # noqa: E402
from src.trainer import entrainer_classifieur_domaine, entrainer_reranker  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    cfg = charger_config()
    parser = argparse.ArgumentParser(
        description="Entraîne le reranker hybride et le classifieur de domaine."
    )
    parser.add_argument(
        "--shards-dir", type=Path, default=cfg.training_dir / "shards"
    )
    parser.add_argument(
        "--domain-jsonl",
        type=Path,
        default=cfg.training_dir / "domain_queries.jsonl",
    )
    parser.add_argument("--output-dir", type=Path, default=cfg.model_dir)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--max-domain-rows", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    rapport_ml = entrainer_reranker(
        features_path=args.shards_dir,
        output_dir=args.output_dir,
        max_rows=args.max_rows,
        seed=args.seed,
    )
    print("\n=== COMPARAISON DES 3 MODÈLES (VALIDATION) ===")
    print(f"{'Modèle':<26} {'ROC-AUC':>8} {'PR-AUC':>8} {'F1':>8} {'FPR':>8} {'Temps(s)':>9}")
    for nom, m in rapport_ml["validation_comparison"].items():
        print(
            f"{nom:<26} {m['roc_auc']:>8.4f} {m['pr_auc']:>8.4f} "
            f"{m['f1']:>8.4f} {m['fpr']:>8.4f} {m['train_seconds']:>9.2f}"
        )
    print(
        f"\nModèle retenu : {rapport_ml['selected_model']} "
        f"| Seuil calibré : {rapport_ml['calibrated_threshold']} "
        f"| Lignes : {rapport_ml['total_rows']}"
    )
    print("Métriques TEST :", json.dumps(rapport_ml["test_metrics"], ensure_ascii=False))

    if args.domain_jsonl.exists():
        rapport_dom = entrainer_classifieur_domaine(
            jsonl_path=args.domain_jsonl,
            output_dir=args.output_dir,
            max_rows=args.max_domain_rows,
            seed=args.seed,
        )
        print("\n=== ROUTEUR DE DOMAINE (STREAMING SGD) ===")
        print(json.dumps(rapport_dom, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
