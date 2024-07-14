"""End-to-end hybrid RAG retrieval demo."""

from hybrid_rag import Document, GroundedRAGPipeline, HybridRetriever


def main() -> None:
    docs = [
        Document("doc-rrf", "Reciprocal Rank Fusion combines sparse BM25 and dense vector rankings cleanly.", {"topic": "rag"}),
        Document("doc-mmr", "Maximal Marginal Relevance reduces redundancy among top retrieved documents.", {"topic": "rag"}),
        Document("doc-bm25", "BM25Okapi scores documents using term frequency saturation and inverse document frequency.", {"topic": "search"}),
    ]
    retriever = HybridRetriever()
    retriever.index(docs)
    rag = GroundedRAGPipeline(retriever)
    ans = rag.ask("How does reciprocal rank fusion work?", top_k=2)
    print("Answer:", ans.answer)
    print("Citations:", ans.citations, "Grounding:", ans.grounding_score)


if __name__ == "__main__":
    main()
