"""Compare BM25, dense, and hybrid RRF retrieval on a synthetic mini-corpus."""

from hybrid_rag import Document, HybridRetriever
from hybrid_rag.eval_utils import recall_at_k, reciprocal_rank


def run_benchmark() -> dict[str, float]:
    docs = [
        Document("d1", "Reciprocal rank fusion merges sparse BM25 and dense vector lists"),
        Document("d2", "Token bucket rate limiting protects API quotas"),
        Document("d3", "Cosine similarity measures angular distance between normalized vectors"),
    ]
    r = HybridRetriever()
    r.index(docs)
    hits = r.retrieve("merge BM25 and vector rankings", top_k=2)
    return {
        "recall_at_2": recall_at_k(hits, {"d1"}, k=2),
        "mrr": reciprocal_rank(hits, {"d1"}),
    }


if __name__ == "__main__":
    print(run_benchmark())
