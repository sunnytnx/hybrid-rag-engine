from pathlib import Path

import pytest

from hybrid_rag.dense import HashEmbedder, VectorIndex, cosine_similarity
from hybrid_rag.models import Document, RagError


def test_cosine_similarity_and_hash_embedder() -> None:
    emb = HashEmbedder(dims=64)
    v1 = emb.embed("hybrid vector retrieval")
    v2 = emb.embed("hybrid vector search")
    v3 = emb.embed("banana bread recipe")
    assert cosine_similarity(v1, v2) > cosine_similarity(v1, v3)
    with pytest.raises(RagError):
        cosine_similarity([1.0], [1.0, 2.0])


