"""CLI for running hybrid RAG queries over JSON document corpora."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .fusion import HybridRetriever
from .models import Document
from .pipeline import GroundedRAGPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hybrid-rag-engine")
    parser.add_argument("--corpus", required=True, help="Path to JSON array of {doc_id, text}")
    parser.add_argument("--query", required=True, help="Search query")
    parser.add_argument("--top-k", type=int, default=3)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    raw = json.loads(Path(args.corpus).read_text(encoding="utf-8"))
    docs = [Document(item["doc_id"], item["text"], item.get("metadata", {})) for item in raw]
    retriever = HybridRetriever()
    retriever.index(docs)
    pipeline = GroundedRAGPipeline(retriever)
    res = pipeline.ask(args.query, top_k=args.top_k)
    print(json.dumps({"answer": res.answer, "citations": res.citations, "grounding": res.grounding_score}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
