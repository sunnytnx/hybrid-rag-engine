# Hybrid RAG Architecture

`hybrid-rag-engine` pairs exact lexical retrieval (`BM25Index`) with hashed dense representations (`VectorIndex`).

## Fusion Tradeoffs

- **RRF (`k=60`)**: Scale-invariant across unnormalized BM25 scores and cosine similarities.
- **MMR (`lambda_mult`)**: Prevents near-duplicate chunks from crowding the LLM context window.
