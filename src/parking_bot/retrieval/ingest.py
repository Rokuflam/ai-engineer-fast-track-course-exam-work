"""Ingestion pipeline: markdown on disk -> chunks -> embeddings -> vector store.

Run it directly:

    python -m parking_bot.retrieval.ingest
    python -m parking_bot.retrieval.ingest --backend memory --stats
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.vectorstores import VectorStore

from parking_bot.retrieval.documents import load_and_split
from parking_bot.retrieval.vector_store import add_documents, get_vector_store


@dataclass
class IngestReport:
    backend: str
    collection: str
    documents: int
    chunks: int
    elapsed_s: float
    by_sensitivity: dict[str, int] = field(default_factory=dict)
    by_category: dict[str, int] = field(default_factory=dict)

    def render(self) -> str:
        lines = [
            f"Ingested {self.chunks} chunks from {self.documents} documents "
            f"into {self.backend}:{self.collection} in {self.elapsed_s:.1f}s",
            "  by sensitivity: "
            + ", ".join(f"{k}={v}" for k, v in sorted(self.by_sensitivity.items())),
            "  by category:    "
            + ", ".join(f"{k}={v}" for k, v in sorted(self.by_category.items())),
        ]
        return "\n".join(lines)


def ingest(
    *,
    backend: str | None = None,
    collection: str | None = None,
    static_dir: Path | None = None,
    drop_old: bool = True,
    store: VectorStore | None = None,
) -> IngestReport:
    """Rebuild the index from the static corpus.

    Confidential documents are embedded alongside public ones on purpose. The point of the
    exercise is that clearance is enforced at retrieval time (see
    :mod:`parking_bot.guardrails.sensitivity`); simply omitting them here would prove nothing
    and would leave the corpus unable to answer internal questions in a future admin-facing
    mode.
    """
    started = time.perf_counter()

    chunks = load_and_split(static_dir)
    if store is None:
        store = get_vector_store(backend=backend, collection=collection, drop_old=drop_old)
    written = add_documents(store, chunks)

    from parking_bot.config import get_settings

    settings = get_settings()
    return IngestReport(
        backend=backend or settings.vector_store,
        collection=collection or settings.milvus_collection,
        documents=len({chunk.metadata["doc_id"] for chunk in chunks}),
        chunks=written,
        elapsed_s=time.perf_counter() - started,
        by_sensitivity=dict(Counter(c.metadata["sensitivity"] for c in chunks)),
        by_category=dict(Counter(c.metadata["category"] for c in chunks)),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the parking knowledge-base index.")
    parser.add_argument(
        "--backend",
        choices=("milvus", "memory"),
        help="override VECTOR_STORE for this run",
    )
    parser.add_argument("--collection", help="override the collection name")
    parser.add_argument(
        "--static-dir", type=Path, help="directory of markdown documents to ingest"
    )
    parser.add_argument(
        "--keep-existing",
        action="store_true",
        help="append instead of replacing the collection",
    )
    parser.add_argument("--stats", action="store_true", help="print a per-category breakdown")
    args = parser.parse_args(argv)

    try:
        report = ingest(
            backend=args.backend,
            collection=args.collection,
            static_dir=args.static_dir,
            drop_old=not args.keep_existing,
        )
    except Exception as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        return 1

    print(report.render() if args.stats else report.render().splitlines()[0])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
