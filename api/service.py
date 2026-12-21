"""Deux index distincts, un modèle partagé et des rapports sans chemins locaux."""

import json

from src.agent import obtenir_index
from src.config import Settings
from src.ranker import HybridRanker


class Catalogue:
    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.ranker = HybridRanker.charger_depuis_disque(cfg)
        self.indexes = {}
        self.rapports = {}
        for key, folder, report in (
            ("sample", cfg.data_dir, "evaluation_report.json"),
            ("extended", cfg.generated_dir, "evaluation_extended_report.json"),
        ):
            if key == "extended" and not folder.is_dir():
                continue
            self.indexes[key] = obtenir_index(folder, cfg.chunk_mode, settings=cfg)
            path = cfg.reports_dir / report
            if path.is_file():
                obj = json.loads(path.read_text(encoding="utf-8"))
                self.rapports[key] = [
                    {k: v for k, v in e.items() if k != "details"}
                    for e in obj["experiences"]
                ]

    def health(self, key):
        bundle = self.ranker.model_bundle or {}
        return {
            **self.indexes[key].metadata(),
            "status": "ok",
            "corpus": key,
            "moteur": self.cfg.retrieval_mode,
            "seuil_abstention": self.ranker._seuil_effectif(
                self.cfg.retrieval_mode, None
            ),
            "modele": bundle.get("model_name"),
            "lignes": bundle.get("training_rows"),
            "routeur": self.ranker.domain_bundle is not None,
        }
