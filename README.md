# hybrid-rag-engine

Zero-dependency hybrid retrieval engine combining BM25Okapi sparse matching, normalized dense vector cosine search, Reciprocal Rank Fusion (RRF), Maximal Marginal Relevance (MMR) diversity reranking, and citation-grounded context assembly.

## Architecture

1. **Sparse Index (`BM25Index`)**: Tokenization, stopword pruning, IDF computation, and document-length normalization (`k1`, `b`).
2. **Dense Vector Index (`VectorIndex`)**: Deterministic n-gram hashing embedder (or pluggable external embedder), cosine similarity scoring, and JSON index persistence.
3. **Hybrid Fusion (`HybridRetriever`)**: Combines sparse and dense rankings via Reciprocal Rank Fusion (`1 / (k + rank)`) or convex alpha blending, followed by optional MMR diversity reranking.
4. **Grounded RAG (`GroundedRAGPipeline`)**: Builds prompt context blocks with `[doc_id]` citations and checks lexical grounding support.
## Quickstart

```bash
python3 examples/quickstart.py
pytest -v
```
