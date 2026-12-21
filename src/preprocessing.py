"""Prétraitement linguistique français déterministe (tokenisation, stemming)."""
from __future__ import annotations

import re
import unicodedata

STOP_WORDS_FR: list[str] = [
    "a", "au", "aux", "avec", "ce", "ces", "dans", "de", "des", "du", "elle",
    "en", "est", "et", "etre", "il", "ils", "je", "la", "le", "les", "leur",
    "lui", "ma", "mais", "me", "meme", "mes", "moi", "mon", "ne", "nos",
    "notre", "nous", "on", "ou", "par", "pas", "pour", "qu", "que", "quel",
    "quelle", "quelles", "quels", "qui", "sa", "sans", "se", "ses", "son",
    "sont", "sur", "ta", "te", "tes", "toi", "ton", "tu", "un", "une", "vos",
    "votre", "vous", "y", "à", "être", "d", "l", "n", "s", "c", "j",
]

_SUFFIXES_FR: tuple[str, ...] = (
    "ations", "ation", "ements", "ement", "itions", "ition", "ments", "ment",
    "iques", "ique", "istes", "iste", "ismes", "isme", "ables", "able",
    "ibles", "ible", "ences", "ence", "ances", "ance", "eurs", "eur",
    "euses", "euse", "ages", "age", "aux", "ees", "ee", "ers", "er",
    "ies", "ie", "es", "s",
)

_RE_APOSTROPHES = re.compile(r"[’`´]")
_RE_ESPACES = re.compile(r"\s+")
_RE_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def normaliser_accents(texte: str) -> str:
    """Supprime les diacritiques Unicode pour stabiliser l'appariement lexical."""
    decomp = unicodedata.normalize("NFKD", texte)
    return "".join(ch for ch in decomp if not unicodedata.combining(ch))


STOP_WORDS_NORMALISES: frozenset[str] = frozenset(
    normaliser_accents(mot.lower()) for mot in STOP_WORDS_FR
)


def nettoyer_texte(texte: str) -> str:
    """Normalise les apostrophes et les espaces sans altérer le sens du texte."""
    propre = _RE_APOSTROPHES.sub("'", texte)
    propre = _RE_ESPACES.sub(" ", propre).strip()
    return propre


def stem_fr_leger(mot: str) -> str:
    """Racinisation légère française préservant les identifiants numériques."""
    if len(mot) <= 4 or any(ch.isdigit() for ch in mot) or "-" in mot:
        return mot
    for suffixe in _SUFFIXES_FR:
        if mot.endswith(suffixe) and len(mot) - len(suffixe) >= 3:
            return mot[: -len(suffixe)]
    return mot


def tokeniser(
    texte: str,
    retirer_stop_words: bool = True,
    appliquer_stem: bool = False,
) -> list[str]:
    """Découpe un texte français en tokens normalisés et filtrés."""
    base = normaliser_accents(nettoyer_texte(texte).lower())
    tokens = _RE_TOKEN.findall(base)
    resultat: list[str] = []
    for tok in tokens:
        if retirer_stop_words and tok in STOP_WORDS_NORMALISES:
            continue
        if len(tok) < 2 and not tok.isdigit():
            continue
        resultat.append(stem_fr_leger(tok) if appliquer_stem else tok)
    return resultat


def calculer_ngrams(tokens: list[str], n: int = 2) -> set[tuple[str, ...]]:
    """Construit l'ensemble des n-grammes contigus d'une séquence de tokens."""
    if len(tokens) < n or n <= 0:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}
