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

    def compute_grounding(self, answer: str, hits: list[SearchHit]) -> float:
        ans_tokens = set(tokenize(answer))
        if not ans_tokens or not hits:
            return 0.0
        ctx_tokens = set()
        for h in hits:
            ctx_tokens.update(tokenize(h.text))
            ctx_tokens.add(h.doc_id.lower())
        return round(len(ans_tokens & ctx_tokens) / len(ans_tokens), 4)

    def ask(self, query: str, top_k: int = 3, diversify: bool = True) -> RAGAnswer:
        hits = self.retriever.retrieve(query, top_k=top_k, diversify=diversify)
        context = self.build_context(hits)
        hits_tuple = tuple(hits)
        answer = self.generator(query, context, hits_tuple)
        grounding = self.compute_grounding(answer, hits)
        return RAGAnswer(
            query=query,
            answer=answer,
            citations=tuple(h.doc_id for h in hits),
            hits=hits_tuple,
            grounding_score=grounding,
        )
