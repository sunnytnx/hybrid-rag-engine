import pytest

from hybrid_rag.fusion import HybridRetriever, mmr_rerank, reciprocal_rank_fusion
from hybrid_rag.models import Document, RagError, SearchHit
from hybrid_rag.pipeline import GroundedRAGPipeline


def test_rrf_boosts_consensus_documents() -> None:
    l1 = [SearchHit("d1", "a", 10.0, "bm25"), SearchHit("d2", "b", 8.0, "bm25")]
    l2 = [SearchHit("d2", "b", 0.9, "dense"), SearchHit("d3", "c", 0.8, "dense")]
    fused = reciprocal_rank_fusion([l1, l2], k=60, top_k=3)
    assert fused[0].doc_id == "d2"


def test_mmr_rerank_promotes_diversity() -> None:
    r = HybridRetriever()
    r.index([
        Document("d1", "Vector database HNSW graph indexing guide"),
        Document("d2", "Vector database HNSW graph indexing tutorial"),
        Document("d3", "BM25 sparse keyword search explanation"),
    ])
    hits = r.retrieve("vector indexing search", top_k=2, diversify=True, lambda_mult=0.5)
    assert len(hits) == 2
    with pytest.raises(RagError):
        mmr_rerank([1.0], [], {}, lambda_mult=1.5)


def test_grounded_pipeline_returns_citations_and_score() -> None:
    r = HybridRetriever()
    r.index([Document("doc1", "RRF merges sparse and dense retrieval ranks.")])
    pipe = GroundedRAGPipeline(r)
    ans = pipe.ask("How does RRF merge ranks?")
    assert "doc1" in ans.citations
    assert ans.grounding_score > 0.7
