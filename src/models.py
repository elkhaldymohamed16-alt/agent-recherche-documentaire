"""Structures de données partagées entre ingestion, indexation, ML et API."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

FEATURE_NAMES: tuple[str, ...] = (
    "tfidf_word",
    "tfidf_char",
    "bm25_norm",
    "lsa_cosine",
    "tfidf_word_ratio",
    "bm25_ratio",
    "tfidf_char_ratio",
    "jaccard",
    "token_coverage",
    "bigram_overlap",
    "title_overlap",
    "idf_overlap",
)


@dataclass
class Document:
    """Métadonnées d'un document source ingéré."""

    doc_id: str
    source: str
    format_doc: str
    taille_octets: int
    sha256: str
    nb_mots: int
    nb_sections: int


@dataclass
class Passage:
    """Extrait documentaire indexé avec ses métadonnées de provenance."""

    source: str
    section: str
    texte: str
    doc_id: str = ""
    passage_id: str = ""
    index_dans_doc: int = 0
    format_doc: str = ""
    nb_mots: int = 0


@dataclass
class SearchResult:
    """Passage scoré avec le détail des signaux de recherche."""

    passage: Passage
    score: float
    score_tfidf: float = 0.0
    score_bm25: float = 0.0
    score_lsa: float = 0.0
    score_char: float = 0.0
    proba_pertinence: float | None = None

    def to_citation_dict(self) -> dict[str, Any]:
        """Convertit le résultat en citation compatible API / tests."""
        donnee = {
            "source": self.passage.source,
            "section": self.passage.section,
            "texte": self.passage.texte,
            "score": round(float(self.score), 4),
        }
        if self.passage.passage_id:
            donnee["passage_id"] = self.passage.passage_id
        if self.proba_pertinence is not None:
            donnee["proba_pertinence"] = round(float(self.proba_pertinence), 4)
        donnee["scores_detail"] = {
            "tfidf_word": round(float(self.score_tfidf), 4),
            "tfidf_char": round(float(self.score_char), 4),
            "bm25": round(float(self.score_bm25), 4),
            "lsa": round(float(self.score_lsa), 4),
        }
        return donnee


@dataclass
class AgentResponse:
    """Réponse finale de l'agent avec traçabilité complète."""

    question: str
    abstention: bool
    reponse: str
    score_max: float
    citations: list[dict[str, Any]] = field(default_factory=list)
    mode: str = "tfidf"
    seuil: float = 0.18
    latence_ms: float = 0.0
    domaine_predit: str | None = None
    confiance_domaine: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Sérialise la réponse en dictionnaire JSON-compatible."""
        return asdict(self)
