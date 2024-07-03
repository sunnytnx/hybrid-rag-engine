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


def test_vector_index_persistence_roundtrip(tmp_path: Path) -> None:
    idx = VectorIndex()
    idx.add_documents([
        Document("d1", "Reciprocal rank fusion merges rankings"),
        Document("d2", "Kubernetes horizontal pod autoscaler"),
    ])
    out = tmp_path / "vec.json"
    idx.save_json(out)
    loaded = VectorIndex.load_json(out)
    hits = loaded.search("rank fusion", top_k=1)
    assert hits[0].doc_id == "d1"
