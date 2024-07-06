"""Citation-grounded RAG prompt builder and extractive answer synthesizer."""

from __future__ import annotations

from collections.abc import Callable

from .bm25 import tokenize
from .fusion import HybridRetriever
from .models import RAGAnswer, SearchHit


def default_extractive_generator(query: str, context: str, hits: tuple[SearchHit, ...]) -> str:
    """Deterministic offline synthesizer citing top retrieved snippets."""
    if not hits:
        return "No supporting documents found."
    top = hits[0]
    snippet = top.text.strip().rstrip(".")
    return f"{snippet} [{top.doc_id}]."


class GroundedRAGPipeline:
    """Retrieve hybrid evidence, format citations, and verify lexical grounding."""

    def __init__(
        self,
        retriever: HybridRetriever,
        generator: Callable[[str, str, tuple[SearchHit, ...]], str] | None = None,
    ) -> None:
        self.retriever = retriever
        self.generator = generator or default_extractive_generator

    def build_context(self, hits: list[SearchHit]) -> str:
        return "\n".join(f"[{h.doc_id}] {h.text}" for h in hits)
