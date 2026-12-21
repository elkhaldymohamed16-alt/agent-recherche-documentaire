"""Indexation vectorielle multi-signaux : TF-IDF mots/chars, BM25 et LSA."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import Normalizer

from src.models import Passage
from src.preprocessing import STOP_WORDS_FR, tokeniser


class BM25Index:
    """Index inversé Okapi BM25 vectorisé avec NumPy pour passages français."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = 0
        self.avgdl = 0.0
        self.doc_lengths = np.empty(0, dtype=np.float32)
        self.idf_map: dict[str, float] = {}
        self.postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def fit(self, textes: list[str]) -> BM25Index:
        """Construit l'index inversé BM25 à partir d'une liste de textes."""
        self.n_docs = len(textes)
        if self.n_docs == 0:
            self.avgdl = 0.0
            self.doc_lengths = np.empty(0, dtype=np.float32)
            self.idf_map = {}
            self.postings = {}
            return self

        longueurs = np.zeros(self.n_docs, dtype=np.float32)
        temp_postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

        for doc_idx, texte in enumerate(textes):
            toks = tokeniser(texte, retirer_stop_words=True, appliquer_stem=True)
            longueurs[doc_idx] = float(len(toks))
            counts: dict[str, int] = defaultdict(int)
            for tok in toks:
                counts[tok] += 1
            for tok, tf in counts.items():
                temp_postings[tok].append((doc_idx, tf))

        self.doc_lengths = longueurs
        self.avgdl = float(longueurs.mean()) if self.n_docs else 0.0
        self.idf_map = {}
        self.postings = {}

        for tok, entrees in temp_postings.items():
            df = len(entrees)
            idf = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            self.idf_map[tok] = float(idf)
            doc_ids = np.fromiter((e[0] for e in entrees), dtype=np.int32, count=df)
            tfs = np.fromiter((e[1] for e in entrees), dtype=np.float32, count=df)
            self.postings[tok] = (doc_ids, tfs)

        return self

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        """Retourne les scores BM25 bruts sur tous les passages."""
        resultat = np.zeros(self.n_docs, dtype=np.float32)
        if self.n_docs == 0 or self.avgdl == 0.0 or not query_tokens:
            return resultat

        denom_const = self.k1 * (
            1.0 - self.b + self.b * (self.doc_lengths / self.avgdl)
        )
        for tok in dict.fromkeys(query_tokens):
            entree = self.postings.get(tok)
            if entree is None:
                continue
            doc_ids, tfs = entree
            idf = self.idf_map[tok]
            num = tfs * (self.k1 + 1.0)
            den = tfs + denom_const[doc_ids]
            resultat[doc_ids] += (idf * (num / den)).astype(np.float32)
        return resultat


class SearchIndex:
    """Index complet combinant TF-IDF lexical, TF-IDF caractères, BM25 et LSA."""

    def __init__(
        self,
        passages: list[Passage],
        utiliser_stop_words: bool = True,
        max_features_word: int = 120_000,
        max_features_char: int = 80_000,
        lsa_components: int = 64,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ) -> None:
        self.passages = passages
        self.utiliser_stop_words = utiliser_stop_words
        self.max_features_word = max_features_word
        self.max_features_char = max_features_char
        self.lsa_components = lsa_components
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b

        self.word_vectorizer: TfidfVectorizer | None = None
        self.word_matrix: sp.csr_matrix | None = None
        self.char_vectorizer: TfidfVectorizer | None = None
        self.char_matrix: sp.csr_matrix | None = None
        self.lsa_svd: TruncatedSVD | None = None
        self.lsa_normalizer: Normalizer | None = None
        self.lsa_matrix: np.ndarray | None = None
        self.bm25 = BM25Index(k1=bm25_k1, b=bm25_b)

        self.corpus_hash = ""
        self.created_at = ""
        self.tokens_passages: list[list[str]] = []
        self.tokens_titres: list[set[str]] = []
        self.bigrams_passages: list[set[tuple[str, ...]]] = []

    def build(self) -> SearchIndex:
        """Construit toutes les représentations vectorielles du corpus."""
        corpus = [f"{p.section} {p.texte}" for p in self.passages]
        n_docs = len(corpus)
        if n_docs == 0:
            raise ValueError("Impossible d'indexer un corpus vide.")

        sw = STOP_WORDS_FR if self.utiliser_stop_words else None
        self.word_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words=sw,
            max_features=self.max_features_word,
            dtype=np.float32,
        )
        self.word_matrix = self.word_vectorizer.fit_transform(corpus).tocsr()

        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            max_features=self.max_features_char,
            dtype=np.float32,
        )
        self.char_matrix = self.char_vectorizer.fit_transform(corpus).tocsr()

        self.bm25 = BM25Index(k1=self.bm25_k1, b=self.bm25_b).fit(corpus)

        self.tokens_passages = [
            tokeniser(c, retirer_stop_words=True, appliquer_stem=True) for c in corpus
        ]
        self.tokens_titres = [
            set(tokeniser(p.section, retirer_stop_words=True, appliquer_stem=True))
            for p in self.passages
        ]
        self.bigrams_passages = [
            {tuple(toks[i : i + 2]) for i in range(len(toks) - 1)}
            for toks in self.tokens_passages
        ]

        n_vocab = self.word_matrix.shape[1]
        n_comp = min(self.lsa_components, n_docs - 1, n_vocab - 1)
        if n_comp >= 2:
            self.lsa_svd = TruncatedSVD(n_components=n_comp, random_state=42)
            self.lsa_normalizer = Normalizer(copy=False)
            reduit = self.lsa_svd.fit_transform(self.word_matrix)
            self.lsa_matrix = self.lsa_normalizer.fit_transform(reduit).astype(
                np.float32
            )
        else:
            self.lsa_svd = None
            self.lsa_normalizer = None
            self.lsa_matrix = None

        h = hashlib.sha256()
        for p in self.passages:
            h.update(f"{p.source}|{p.section}|{p.texte}".encode("utf-8"))
        self.corpus_hash = h.hexdigest()[:16]
        self.created_at = datetime.now(timezone.utc).isoformat()
        return self

    def scores_tfidf_word(self, question: str) -> np.ndarray:
        """Similarité cosinus TF-IDF (n-grammes de mots)."""
        assert self.word_vectorizer is not None and self.word_matrix is not None
        q_vec = self.word_vectorizer.transform([question])
        return (self.word_matrix @ q_vec.T).toarray().ravel().astype(np.float32)

    def scores_tfidf_char(self, question: str) -> np.ndarray:
        """Similarité cosinus TF-IDF (n-grammes de caractères)."""
        assert self.char_vectorizer is not None and self.char_matrix is not None
        q_vec = self.char_vectorizer.transform([question])
        return (self.char_matrix @ q_vec.T).toarray().ravel().astype(np.float32)

    def scores_bm25(self, question_tokens: list[str]) -> np.ndarray:
        """Scores BM25 normalisés dans [0, 1) par transformation saturante."""
        bruts = self.bm25.scores(question_tokens)
        return (bruts / (bruts + 4.0)).astype(np.float32)

    def scores_lsa(self, question: str) -> np.ndarray:
        """Similarité cosinus dans l'espace latent SVD/LSA."""
        if (
            self.lsa_svd is None
            or self.lsa_normalizer is None
            or self.lsa_matrix is None
            or self.word_vectorizer is None
        ):
            return np.zeros(len(self.passages), dtype=np.float32)
        q_vec = self.word_vectorizer.transform([question])
        q_red = self.lsa_svd.transform(q_vec)
        q_norm = self.lsa_normalizer.transform(q_red).ravel().astype(np.float32)
        sims = self.lsa_matrix @ q_norm
        return np.clip(sims, 0.0, 1.0).astype(np.float32)

    def metadata(self) -> dict[str, object]:
        """Retourne un résumé JSON-compatible de l'index."""
        sources = sorted({p.source for p in self.passages})
        vocab_w = self.word_matrix.shape[1] if self.word_matrix is not None else 0
        vocab_c = self.char_matrix.shape[1] if self.char_matrix is not None else 0
        lsa_dim = self.lsa_matrix.shape[1] if self.lsa_matrix is not None else 0
        return {
            "nb_documents": len(sources),
            "nb_passages": len(self.passages),
            "total_mots": sum(len(p.texte.split()) for p in self.passages),
            "vocab_word": int(vocab_w),
            "vocab_char": int(vocab_c),
            "lsa_components": int(lsa_dim),
            "corpus_hash": self.corpus_hash,
            "created_at": self.created_at,
        }

    def sauvegarder(self, dossier: Path) -> Path:
        """Persiste l'index complet et son manifeste JSON sur disque."""
        dossier.mkdir(parents=True, exist_ok=True)
        chemin_index = dossier / "search_index.joblib"
        joblib.dump(self, chemin_index, compress=3)
        (dossier / "manifest.json").write_text(
            json.dumps(self.metadata(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return chemin_index

    @classmethod
    def charger(cls, dossier: Path) -> SearchIndex:
        """Recharge un index sauvegardé depuis le disque."""
        chemin_index = dossier / "search_index.joblib"
        if not chemin_index.exists():
            raise FileNotFoundError(f"Index introuvable : {chemin_index}")
        return joblib.load(chemin_index)
