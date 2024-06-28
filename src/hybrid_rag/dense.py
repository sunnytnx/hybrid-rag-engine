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

    def search(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: dict[str, object] | None = None,
    ) -> list[SearchHit]:
        if top_k <= 0 or not self._docs:
            return []
        q_vec = self.embedder.embed(query)
        hits: list[SearchHit] = []
        for doc_id, doc in self._docs.items():
            if metadata_filter and any(doc.metadata.get(k) != v for k, v in metadata_filter.items()):
                continue
            sim = cosine_similarity(q_vec, self._vecs[doc_id])
            hits.append(
                SearchHit(doc_id=doc_id, text=doc.text, score=sim, source="dense", metadata=doc.metadata)
            )
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]

    def save_json(self, path: str | Path) -> None:
        payload = [
            {"doc_id": d.doc_id, "text": d.text, "metadata": d.metadata, "vector": self._vecs[d.doc_id]}
            for d in self._docs.values()
        ]
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path, embedder: Embedder | None = None) -> VectorIndex:
        idx = cls(embedder=embedder)
        for item in json.loads(Path(path).read_text(encoding="utf-8")):
            doc = Document(item["doc_id"], item["text"], item.get("metadata", {}))
            idx._docs[doc.doc_id] = doc
            idx._vecs[doc.doc_id] = item["vector"]
        return idx
