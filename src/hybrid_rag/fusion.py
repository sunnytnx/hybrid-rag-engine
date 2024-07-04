"""Hybrid fusion algorithms (RRF, weighted score blending) and MMR diversity reranking."""

from __future__ import annotations

from collections.abc import Sequence

from .bm25 import BM25Index
from .dense import VectorIndex, cosine_similarity
from .models import Document, RagError, SearchHit


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[SearchHit]],
    k: int = 60,
    top_k: int = 5,
) -> list[SearchHit]:
    """Merge heterogeneous ranked lists using Reciprocal Rank Fusion."""
    if k <= 0:
        raise RagError("RRF constant k must be positive")
    scores: dict[str, float] = {}
    best_hit: dict[str, SearchHit] = {}
    for hits in ranked_lists:
        for rank, hit in enumerate(hits, start=1):
            scores[hit.doc_id] = scores.get(hit.doc_id, 0.0) + (1.0 / (k + rank))
            if hit.doc_id not in best_hit:
                best_hit[hit.doc_id] = hit
    merged = [
        SearchHit(
            doc_id=doc_id,
            text=best_hit[doc_id].text,
            score=score,
            source="rrf",
            metadata=best_hit[doc_id].metadata,
        )
        for doc_id, score in scores.items()
    ]
    merged.sort(key=lambda h: h.score, reverse=True)
    return merged[:top_k]
