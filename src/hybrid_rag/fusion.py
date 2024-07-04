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


def mmr_rerank(
    query_vec: Sequence[float],
    candidates: Sequence[SearchHit],
    doc_vectors: dict[str, list[float]],
    lambda_mult: float = 0.7,
    top_k: int = 5,
) -> list[SearchHit]:
    """Select diverse top-k hits balancing query relevance against redundancy."""
    if not (0.0 <= lambda_mult <= 1.0):
        raise RagError("lambda_mult must be in [0.0, 1.0]")
    remaining = list(candidates)
    selected: list[SearchHit] = []
    while remaining and len(selected) < top_k:
        best_idx = 0
        best_mmr = float("-inf")
        for idx, cand in enumerate(remaining):
            rel = cosine_similarity(query_vec, doc_vectors[cand.doc_id])
            max_red = (
                max(cosine_similarity(doc_vectors[cand.doc_id], doc_vectors[s.doc_id]) for s in selected)
                if selected
                else 0.0
            )
            mmr = lambda_mult * rel - (1.0 - lambda_mult) * max_red
            if mmr > best_mmr:
                best_mmr = mmr
                best_idx = idx
        picked = remaining.pop(best_idx)
        selected.append(
            SearchHit(
                doc_id=picked.doc_id,
                text=picked.text,
                score=best_mmr,
                source="mmr",
                metadata=picked.metadata,
            )
        )
    return selected


class HybridRetriever:
    """Unified sparse + dense retriever supporting RRF and MMR reranking."""

    def __init__(self, bm25: BM25Index | None = None, vector: VectorIndex | None = None) -> None:
        self.bm25 = bm25 or BM25Index()
        self.vector = vector or VectorIndex()

    def index(self, docs: Sequence[Document]) -> None:
        self.bm25.add_documents(docs)
        self.vector.add_documents(docs)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 12,
        diversify: bool = False,
        lambda_mult: float = 0.7,
        metadata_filter: dict[str, object] | None = None,
    ) -> list[SearchHit]:
        sparse_hits = self.bm25.search(query, top_k=candidate_k, metadata_filter=metadata_filter)
        dense_hits = self.vector.search(query, top_k=candidate_k, metadata_filter=metadata_filter)
        fused = reciprocal_rank_fusion([sparse_hits, dense_hits], top_k=candidate_k if diversify else top_k)
        if not diversify or not fused:
            return fused[:top_k]
        q_vec = self.vector.embedder.embed(query)
        doc_vecs = {h.doc_id: self.vector.vector_for(h.doc_id) for h in fused}
        return mmr_rerank(q_vec, fused, doc_vecs, lambda_mult=lambda_mult, top_k=top_k)
