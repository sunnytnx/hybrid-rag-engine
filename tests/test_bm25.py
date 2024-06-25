import pytest

from hybrid_rag.bm25 import BM25Index, tokenize
from hybrid_rag.models import Document, RagError


def test_tokenize_removes_stopwords() -> None:
    toks = tokenize("The quick fox in the forest")
    assert "the" not in toks
    assert "quick" in toks


def test_bm25_ranks_exact_keyword_match_highest() -> None:
    idx = BM25Index()
    idx.add_documents([
        Document("d1", "BM25 sparse retrieval index", {"env": "prod"}),
        Document("d2", "Neural image segmentation model", {"env": "dev"}),
    ])
    hits = idx.search("sparse retrieval")
    assert hits[0].doc_id == "d1"
    filtered = idx.search("sparse", metadata_filter={"env": "dev"})
    assert filtered == []


def test_bm25_reindex_and_param_validation() -> None:
    with pytest.raises(RagError):
        BM25Index(k1=0.0)
    idx = BM25Index()
    idx.add_documents([Document("d1", "alpha beta")])
    idx.add_documents([Document("d1", "gamma delta")])
    assert idx.search("alpha") == []
    assert idx.search("gamma")[0].doc_id == "d1"
