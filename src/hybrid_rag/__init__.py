"""Public API for hybrid_rag."""

from .bm25 import BM25Index
from .dense import HashEmbedder, VectorIndex, cosine_similarity
from .fusion import HybridRetriever, mmr_rerank, reciprocal_rank_fusion
from .models import Document, RAGAnswer, RagError, SearchHit
from .pipeline import GroundedRAGPipeline

__all__ = [
    "BM25Index",
    "Document",
    "GroundedRAGPipeline",
    "HashEmbedder",
    "HybridRetriever",
    "RAGAnswer",
    "RagError",
    "SearchHit",
    "VectorIndex",
    "cosine_similarity",
    "mmr_rerank",
    "reciprocal_rank_fusion",
]
