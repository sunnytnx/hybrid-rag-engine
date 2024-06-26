"""Deterministic n-gram hash embedder and cosine dense vector index."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from .models import Document, RagError, SearchHit

_WORD_RE = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    """Embedding interface returning normalized dense vectors."""

    def embed(self, text: str) -> list[float]: ...


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b):
        raise RagError(f"Vector dimension mismatch: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class HashEmbedder:
    """Fast zero-dependency character+word hashed feature embedder."""

    def __init__(self, dims: int = 128) -> None:
        if dims <= 0:
            raise RagError("dims must be positive")
        self.dims = dims

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dims
        words = _WORD_RE.findall(text.lower())
        features = list(words)
        for w in words:
            if len(w) >= 3:
                features.extend(w[i : i + 3] for i in range(len(w) - 2))
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self.dims
            sign = 1.0 if ((val >> 8) & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec


class VectorIndex:
    """In-memory dense vector store with metadata filtering and JSON persistence."""

    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder: Embedder = embedder or HashEmbedder()
        self._docs: dict[str, Document] = {}
        self._vecs: dict[str, list[float]] = {}

    def add_documents(self, docs: Sequence[Document]) -> None:
        for doc in docs:
            self._docs[doc.doc_id] = doc
            self._vecs[doc.doc_id] = self.embedder.embed(doc.text)

    def vector_for(self, doc_id: str) -> list[float]:
        if doc_id not in self._vecs:
            raise RagError(f"Unknown doc_id '{doc_id}'")
        return self._vecs[doc_id]
