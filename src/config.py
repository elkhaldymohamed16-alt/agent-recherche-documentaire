"""Configuration centralisée chargée depuis l'environnement et `.env`."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

RACINE = Path(__file__).resolve().parents[1]
load_dotenv(RACINE / ".env", override=False)

DOSSIER_SAMPLE = RACINE / "data" / "sample"
SEUIL_ABSTENTION = float(os.environ.get("SEUIL_ABSTENTION", "0.18"))


def _resoudre_chemin(valeur: str | None, defaut: Path) -> Path:
    if not valeur or not valeur.strip():
        return defaut
    chemin = Path(valeur.strip())
    return chemin if chemin.is_absolute() else RACINE / chemin


@dataclass(frozen=True)
class Settings:
    """Paramètres d'exécution de l'indexeur, de l'API et de l'entraînement."""

    racine: Path = RACINE
    data_dir: Path = DOSSIER_SAMPLE
    generated_dir: Path = RACINE / "data" / "generated"
    training_dir: Path = RACINE / "data" / "training"
    artifacts_dir: Path = RACINE / "artifacts"
    index_dir: Path = RACINE / "artifacts" / "index"
    model_dir: Path = RACINE / "artifacts" / "model"
    reports_dir: Path = RACINE / "artifacts" / "reports"
    retrieval_mode: str = "tfidf"
    seuil_abstention: float = 0.18
    seuil_bm25: float = 0.30
    seuil_lsa: float = 0.35
    seuil_proba: float = 0.55
    top_k: int = 3
    chunk_mode: str = "section"
    chunk_max_mots: int = 180
    chunk_overlap_mots: int = 35
    max_features_word: int = 120_000
    max_features_char: int = 80_000
    lsa_components: int = 64
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    max_question_chars: int = 500
    auto_load_model: bool = True

    @classmethod
    def from_env(cls) -> Settings:
        """Construit les paramètres à partir des variables d'environnement."""
        artifacts_dir = _resoudre_chemin(
            os.environ.get("ARTIFACTS_DIR"), RACINE / "artifacts"
        )
        return cls(
            racine=RACINE,
            data_dir=_resoudre_chemin(os.environ.get("DATA_DIR"), DOSSIER_SAMPLE),
            generated_dir=_resoudre_chemin(
                os.environ.get("GENERATED_DIR"), RACINE / "data" / "generated"
            ),
            training_dir=_resoudre_chemin(
                os.environ.get("TRAINING_DIR"), RACINE / "data" / "training"
            ),
            artifacts_dir=artifacts_dir,
            index_dir=_resoudre_chemin(
                os.environ.get("INDEX_DIR"), artifacts_dir / "index"
            ),
            model_dir=_resoudre_chemin(
                os.environ.get("MODEL_DIR"), artifacts_dir / "model"
            ),
            reports_dir=_resoudre_chemin(
                os.environ.get("REPORTS_DIR"), artifacts_dir / "reports"
            ),
            retrieval_mode=os.environ.get("RETRIEVAL_MODE", "tfidf").strip().lower(),
            seuil_abstention=float(os.environ.get("SEUIL_ABSTENTION", "0.18")),
            seuil_bm25=float(os.environ.get("SEUIL_BM25", "0.30")),
            seuil_lsa=float(os.environ.get("SEUIL_LSA", "0.35")),
            seuil_proba=float(os.environ.get("SEUIL_PROBA", "0.55")),
            top_k=int(os.environ.get("TOP_K", "3")),
            chunk_mode=os.environ.get("CHUNK_MODE", "section").strip().lower(),
            chunk_max_mots=int(os.environ.get("CHUNK_MAX_MOTS", "180")),
            chunk_overlap_mots=int(os.environ.get("CHUNK_OVERLAP_MOTS", "35")),
            max_features_word=int(os.environ.get("MAX_FEATURES_WORD", "120000")),
            max_features_char=int(os.environ.get("MAX_FEATURES_CHAR", "80000")),
            lsa_components=int(os.environ.get("LSA_COMPONENTS", "64")),
            bm25_k1=float(os.environ.get("BM25_K1", "1.5")),
            bm25_b=float(os.environ.get("BM25_B", "0.75")),
            max_question_chars=int(os.environ.get("MAX_QUESTION_CHARS", "500")),
            auto_load_model=os.environ.get("AUTO_LOAD_MODEL", "true").lower()
            in {"1", "true", "yes", "oui"},
        )


def charger_config() -> Settings:
    """Retourne la configuration active du projet."""
    return Settings.from_env()
