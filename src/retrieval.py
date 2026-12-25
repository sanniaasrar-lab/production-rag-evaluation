"""Hybrid retrieval: BM25 keyword search + TF-IDF vector similarity.

Why hybrid? Keyword search (BM25) is exact: it finds rare words, names
and numbers. Vector search finds meaning: "days off" can match a chunk
about "annual leave" even with different words. Production systems
combine both and merge the rankings. Here the vector side uses
scikit-learn TF-IDF so the whole project runs offline with no API key;
the same interface can later swap in OpenAI embeddings + FAISS.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .ingestion import Chunk

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "do", "does", "did",
    "how", "what", "when", "where", "who", "which", "can", "could",
    "i", "you", "we", "they", "it", "to", "of", "in", "on", "for",
    "and", "or", "if", "my", "me", "at", "by", "with", "from", "be",
    "many", "much", "get", "got", "have", "has", "will", "would",
}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


@dataclass
class SearchResult:
    chunk: Chunk
    score: float          # merged hybrid score
    bm25_score: float
    vector_score: float


class HybridRetriever:
    """BM25 + TF-IDF cosine similarity, merged with weighted scores."""

    def __init__(self, chunks: list[Chunk], bm25_weight: float = 0.5):
        if not chunks:
            raise ValueError("HybridRetriever needs at least one chunk")
        self.chunks = chunks
        self.bm25_weight = bm25_weight

        # --- Vector side: TF-IDF embeddings + cosine similarity ---
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])

        # --- Keyword side: BM25 statistics ---
        self.doc_tokens = [tokenize(c.text) for c in chunks]
        self.doc_lengths = [len(t) for t in self.doc_tokens]
        self.avg_length = sum(self.doc_lengths) / len(self.doc_lengths)
        self.term_freqs = [Counter(t) for t in self.doc_tokens]
        doc_freq: Counter = Counter()
        for tokens in self.doc_tokens:
            doc_freq.update(set(tokens))
        n = len(chunks)
        # Standard BM25 inverse document frequency.
        self.idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5))
            for term, df in doc_freq.items()
        }

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        scores = np.zeros(len(self.chunks))
        for term in tokenize(query):
            if term not in self.idf:
                continue
            for i, freqs in enumerate(self.term_freqs):
                tf = freqs.get(term, 0)
                if tf == 0:
                    continue
                denom = tf + k1 * (1 - b + b * self.doc_lengths[i] / self.avg_length)
                scores[i] += self.idf[term] * (tf * (k1 + 1)) / denom
        return scores

    def _vector_scores(self, query: str) -> np.ndarray:
        query_vec = self.vectorizer.transform([query])
        return cosine_similarity(query_vec, self.matrix).flatten()

    @staticmethod
    def _normalize(scores: np.ndarray) -> np.ndarray:
        peak = scores.max()
        return scores / peak if peak > 0 else scores

    def search(self, query: str, top_k: int = 4) -> list[SearchResult]:
        bm25 = self._normalize(self._bm25_scores(query))
        vector = self._normalize(self._vector_scores(query))
        merged = self.bm25_weight * bm25 + (1 - self.bm25_weight) * vector
        order = np.argsort(merged)[::-1][:top_k]
        return [
            SearchResult(
                chunk=self.chunks[i],
                score=float(merged[i]),
                bm25_score=float(bm25[i]),
                vector_score=float(vector[i]),
            )
            for i in order
            if merged[i] > 0
        ]
