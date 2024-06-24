"""Sparse BM25Okapi inverted index with stopword filtering."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

from .models import Document, RagError, SearchHit

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset({"the", "a", "an", "is", "are", "of", "to", "in", "and", "or", "for", "on", "with"})


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Lowercase alphanumeric tokenization with optional stopword removal."""
    tokens = _TOKEN_RE.findall(text.lower())
    if not remove_stopwords:
        return tokens
    filtered = [t for t in tokens if t not in _STOPWORDS]
    return filtered or tokens


class BM25Index:
    """In-memory BM25Okapi sparse retriever."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 <= 0 or not (0.0 <= b <= 1.0):
            raise RagError("k1 must be > 0 and b must be in [0, 1]")
        self.k1 = k1
        self.b = b
        self._docs: dict[str, Document] = {}
        self._tf: dict[str, Counter[str]] = {}
        self._df: Counter[str] = Counter()
        self._doc_lens: dict[str, int] = {}
        self._avg_len: float = 0.0

    def add_documents(self, docs: Sequence[Document]) -> None:
        for doc in docs:
            if doc.doc_id in self._docs:
                self._remove_doc_stats(doc.doc_id)
            tokens = tokenize(doc.text)
            counts = Counter(tokens)
            self._docs[doc.doc_id] = doc
            self._tf[doc.doc_id] = counts
            self._doc_lens[doc.doc_id] = len(tokens)
            for term in counts:
                self._df[term] += 1
        total_len = sum(self._doc_lens.values())
        self._avg_len = (total_len / len(self._docs)) if self._docs else 0.0

    def _remove_doc_stats(self, doc_id: str) -> None:
        old_counts = self._tf.pop(doc_id, Counter())
        for term in old_counts:
            self._df[term] -= 1
            if self._df[term] <= 0:
                del self._df[term]
        self._doc_lens.pop(doc_id, None)
        self._docs.pop(doc_id, None)
