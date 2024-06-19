"""Core data structures for documents, hits, and grounded answers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class RagError(ValueError):
    """Raised on invalid documents, vectors, or retrieval configuration."""


@dataclass(frozen=True)
class Document:
    """Indexed document unit with arbitrary filterable metadata."""

    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.doc_id.strip():
            raise RagError("doc_id cannot be empty")


@dataclass(frozen=True)
class SearchHit:
    """Ranked retrieval result with provenance score."""

    doc_id: str
    text: str
    score: float
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RAGAnswer:
    """Grounded answer package with retrieved citations and support score."""

    query: str
    answer: str
    citations: tuple[str, ...]
    hits: tuple[SearchHit, ...]
    grounding_score: float
