from hybrid_rag.eval_utils import recall_at_k, reciprocal_rank
from hybrid_rag.models import SearchHit


def test_recall_at_k_and_mrr() -> None:
    hits = [SearchHit("d1", "a", 1.0, "rrf"), SearchHit("d2", "b", 0.8, "rrf")]
    assert recall_at_k(hits, {"d2", "d3"}, k=2) == 0.5
    assert reciprocal_rank(hits, {"d2"}) == 0.5
    assert reciprocal_rank(hits, {"d9"}) == 0.0
