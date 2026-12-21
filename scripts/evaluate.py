#!/usr/bin/env python
"""Compare EXP-01 / EXP-02 / EXP-03 sur le jeu 20 questions et le jeu étendu."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from src.config import charger_config  # noqa: E402
from src.evaluator import lancer_comparaison_experiences  # noqa: E402


def _afficher_tableau(titre: str, rapport: dict[str, Any]) -> None:
    print(f"\n=== {titre} ({rapport['nb_passages']} passages) ===")
    print(
        f"{'Expérience':<44} {'R@1':>6} {'R@3':>6} {'MRR':>6} "
        f"{'Abst':>6} {'FRef':>5} {'CitInv':>6} {'P95ms':>7}"
    )
    for exp in rapport["experiences"]:
        print(
            f"{exp['experience']:<44} "
            f"{exp['recall_at_1']:>6.2%} "
            f"{exp['recall_at_3']:>6.2%} "
            f"{exp['mrr']:>6.3f} "
            f"{exp['taux_abstention_hors_corpus']:>6.2%} "
            f"{exp['fausses_abstentions']:>5} "
            f"{exp['citations_inventees']:>6} "
            f"{exp['latence_p95_ms']:>7.2f}"
        )


def main(argv: list[str] | None = None) -> int:
    cfg = charger_config()
    parser = argparse.ArgumentParser(description="Évaluation multi-expériences.")
    parser.add_argument("--corpus", type=Path, default=cfg.data_dir)
    parser.add_argument(
        "--questions",
        type=Path,
        default=cfg.data_dir / "jeu_test_20_questions.json",
    )
    parser.add_argument("--skip-extended", action="store_true")
    args = parser.parse_args(argv)

    rapport_base = lancer_comparaison_experiences(
        dossier_corpus=args.corpus,
        fichier_questions=args.questions,
        settings=cfg,
        dossier_rapport=cfg.reports_dir,
    )
    _afficher_tableau("EVALUATION PRINCIPALE (20 QUESTIONS)", rapport_base)
    exp3 = rapport_base["experiences"][-1]
    erreurs = [d for d in exp3["details"] if d["statut"] != "OK"]
    if erreurs:
        print("\n  [Détail erreurs EXP-03 sur 20 questions]")
        for e in erreurs[:10]:
            print(
                f"  - {e['statut']} (score={e['score_max']:.3f}) : {e['question'][:70]} "
                f"| attendu={e['attendues']} | reçu={e['sources_retournees'][:2]}"
            )

    ext_q = cfg.training_dir / "eval_extended_questions.json"
    if not args.skip_extended and cfg.generated_dir.exists() and ext_q.exists():
        rapport_ext = lancer_comparaison_experiences(
            dossier_corpus=cfg.generated_dir,
            fichier_questions=ext_q,
            settings=cfg,
            dossier_rapport=None,
        )
        cfg.reports_dir.mkdir(parents=True, exist_ok=True)
        (cfg.reports_dir / "evaluation_extended_report.json").write_text(
            json.dumps(rapport_ext, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _afficher_tableau("EVALUATION ÉTENDUE (60 QUESTIONS)", rapport_ext)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
