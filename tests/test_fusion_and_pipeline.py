import pytest

from hybrid_rag.fusion import HybridRetriever, mmr_rerank, reciprocal_rank_fusion
from hybrid_rag.models import Document, RagError, SearchHit
from hybrid_rag.pipeline import GroundedRAGPipeline


def test_rrf_boosts_consensus_documents() -> None:
    l1 = [SearchHit("d1", "a", 10.0, "bm25"), SearchHit("d2", "b", 8.0, "bm25")]
    l2 = [SearchHit("d2", "b", 0.9, "dense"), SearchHit("d3", "c", 0.8, "dense")]
    fused = reciprocal_rank_fusion([l1, l2], k=60, top_k=3)
    assert fused[0].doc_id == "d2"


