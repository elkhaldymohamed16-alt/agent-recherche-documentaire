"""Stratégies de découpage documentaire (par section ou fenêtre glissante)."""
from __future__ import annotations

import hashlib
import re

from src.models import Passage

_RE_SECTION_MD = re.compile(r"(?=^## )", flags=re.M)
_RE_SECTION_PDF = re.compile(r"(?=Section \d+\s*:)")
_RE_TITRE_PDF = re.compile(r"(Section \d+\s*:[^.]+)")


def generer_passage_id(
    source: str, section: str, index_dans_doc: int, texte: str
) -> str:
    """Calcule un identifiant déterministe court pour un passage."""
    empreinte = f"{source}|{section}|{index_dans_doc}|{texte[:120]}"
    return hashlib.sha1(empreinte.encode("utf-8")).hexdigest()[:12]


def _decouper_fenetre_glissante(
    texte: str, max_mots: int, overlap_mots: int
) -> list[str]:
    mots = texte.split()
    if len(mots) <= max_mots:
        return [texte]
    pas = max(1, max_mots - overlap_mots)
    segments: list[str] = []
    debut = 0
    while debut < len(mots):
        fin = min(debut + max_mots, len(mots))
        segments.append(" ".join(mots[debut:fin]))
        if fin == len(mots):
            break
        debut += pas
    return segments


def _construire_passages(
    blocs: list[tuple[str, str]],
    source: str,
    doc_id: str,
    format_doc: str,
    mode: str,
    max_mots: int,
    overlap_mots: int,
) -> list[Passage]:
    passages: list[Passage] = []
    idx = 0
    for titre, corps in blocs:
        if mode == "sliding":
            segments = _decouper_fenetre_glissante(corps, max_mots, overlap_mots)
        else:
            segments = [corps]
        for seg_idx, seg in enumerate(segments, start=1):
            idx += 1
            section_finale = (
                f"{titre} (partie {seg_idx})" if len(segments) > 1 else titre
            )
            pid = generer_passage_id(source, section_finale, idx, seg)
            passages.append(
                Passage(
                    source=source,
                    section=section_finale,
                    texte=seg,
                    doc_id=doc_id,
                    passage_id=pid,
                    index_dans_doc=idx,
                    format_doc=format_doc,
                    nb_mots=len(seg.split()),
                )
            )
    return passages


def decouper_markdown(
    contenu: str,
    source: str,
    doc_id: str,
    mode: str = "section",
    max_mots: int = 180,
    overlap_mots: int = 35,
) -> list[Passage]:
    """Découpe un texte Markdown/texte brut en passages avec titres de section."""
    blocs_bruts = _RE_SECTION_MD.split(contenu)
    blocs: list[tuple[str, str]] = []
    for bloc in blocs_bruts:
        bloc_propre = bloc.strip()
        if not bloc_propre:
            continue
        lignes = bloc_propre.splitlines()
        titre = lignes[0].lstrip("# ").strip() or "Introduction"
        corps = " ".join(ln.strip() for ln in lignes[1:] if ln.strip()) or titre
        blocs.append((titre, corps))
    return _construire_passages(
        blocs, source, doc_id, "md", mode, max_mots, overlap_mots
    )


def decouper_pdf_texte(
    texte_pdf: str,
    source: str,
    doc_id: str,
    mode: str = "section",
    max_mots: int = 180,
    overlap_mots: int = 35,
) -> list[Passage]:
    """Découpe le texte extrait d'un PDF en passages traçables."""
    blocs_bruts = _RE_SECTION_PDF.split(texte_pdf)
    blocs: list[tuple[str, str]] = []
    for idx, bloc in enumerate(blocs_bruts, start=1):
        bloc_propre = " ".join(bloc.split())
        if len(bloc_propre) < 20:
            continue
        match = _RE_TITRE_PDF.match(bloc_propre)
        titre = match.group(1).strip() if match else f"Page {idx}"
        blocs.append((titre, bloc_propre))
    return _construire_passages(
        blocs, source, doc_id, "pdf", mode, max_mots, overlap_mots
    )
