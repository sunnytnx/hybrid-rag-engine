"""Lightweight retrieval evaluation helpers (Recall@k and MRR)."""

from __future__ import annotations

from collections.abc import Sequence

from .models import SearchHit


def recall_at_k(hits: Sequence[SearchHit], relevant_ids: set[str], k: int | None = None) -> float:
    """Fraction of relevant documents retrieved in top k results."""
    if not relevant_ids:
        return 0.0
    subset = hits if k is None else hits[:k]
    found = {h.doc_id for h in subset} & relevant_ids
    return len(found) / len(relevant_ids)


