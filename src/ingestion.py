"""Ingestion sécurisée des documents Markdown, texte et PDF avec déduplication."""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from pypdf import PdfReader

from src.chunking import decouper_markdown, decouper_pdf_texte
from src.models import Document, Passage

logger = logging.getLogger(__name__)
EXTENSIONS_SUPPORTES = {".md", ".markdown", ".txt", ".pdf"}


def _sha256_fichier(chemin: Path) -> str:
    h = hashlib.sha256()
    with chemin.open("rb") as f:
        for morceau in iter(lambda: f.read(65536), b""):
            h.update(morceau)
    return h.hexdigest()


def _lister_fichiers(dossier: Path, recursif: bool) -> list[Path]:
    if not dossier.exists():
        raise FileNotFoundError(f"Dossier de corpus introuvable : {dossier}")
    if recursif:
        candidats = sorted(dossier.rglob("*"))
    else:
        candidats = sorted(dossier.iterdir())
    return [
        p
        for p in candidats
        if p.is_file() and p.suffix.lower() in EXTENSIONS_SUPPORTES
    ]


def charger_corpus(
    dossier: Path,
    mode_chunking: str = "section",
    recursif: bool = False,
    dedupliquer: bool = True,
    max_mots: int = 180,
    overlap_mots: int = 35,
) -> tuple[list[Document], list[Passage], dict[str, int]]:
    """Charge un corpus complet et retourne (documents, passages, rapport qualité)."""
    documents: list[Document] = []
    passages: list[Passage] = []
    empreintes_vues: set[str] = set()
    doublons_retires = 0
    fichiers_ignores = 0

    for fichier in _lister_fichiers(dossier, recursif=recursif):
        ext = fichier.suffix.lower()
        rel_name = (
            str(fichier.relative_to(dossier)) if recursif else fichier.name
        )
        try:
            digest = _sha256_fichier(fichier)
            doc_id = digest[:12]
            if ext in {".md", ".markdown", ".txt"}:
                contenu = fichier.read_text(encoding="utf-8")
                extraits = decouper_markdown(
                    contenu,
                    source=rel_name,
                    doc_id=doc_id,
                    mode=mode_chunking,
                    max_mots=max_mots,
                    overlap_mots=overlap_mots,
                )
                fmt = "pdf" if ext == ".pdf" else ext.lstrip(".")
            else:
                lecteur = PdfReader(str(fichier))
                texte_pdf = "\n".join(
                    (page.extract_text() or "") for page in lecteur.pages
                )
                extraits = decouper_pdf_texte(
                    texte_pdf,
                    source=rel_name,
                    doc_id=doc_id,
                    mode=mode_chunking,
                    max_mots=max_mots,
                    overlap_mots=overlap_mots,
                )
                fmt = "pdf"
        except Exception as exc:
            logger.warning("Fichier ignoré (%s) : %s", fichier, exc)
            fichiers_ignores += 1
            continue

        if not extraits:
            fichiers_ignores += 1
            continue

        passages_doc: list[Passage] = []
        for p in extraits:
            if dedupliquer:
                fp = hashlib.sha1(
                    " ".join(p.texte.lower().split()).encode("utf-8")
                ).hexdigest()
                if fp in empreintes_vues:
                    doublons_retires += 1
                    continue
                empreintes_vues.add(fp)
            passages_doc.append(p)

        if not passages_doc:
            continue

        documents.append(
            Document(
                doc_id=doc_id,
                source=rel_name,
                format_doc=fmt,
                taille_octets=fichier.stat().st_size,
                sha256=digest,
                nb_mots=sum(p.nb_mots for p in passages_doc),
                nb_sections=len(passages_doc),
            )
        )
        passages.extend(passages_doc)

    rapport = {
        "nb_documents": len(documents),
        "nb_passages": len(passages),
        "doublons_retires": doublons_retires,
        "fichiers_ignores": fichiers_ignores,
        "valeurs_manquantes": sum(
            1 for p in passages if not p.texte.strip() or not p.source.strip()
        ),
    }
    return documents, passages, rapport


def charger_passages(
    dossier: Path,
    mode_chunking: str = "section",
    recursif: bool = False,
) -> list[Passage]:
    """Wrapper simple retournant uniquement la liste des passages."""
    _, passages, _ = charger_corpus(
        dossier=dossier,
        mode_chunking=mode_chunking,
        recursif=recursif,
        dedupliquer=False,
    )
    return passages
