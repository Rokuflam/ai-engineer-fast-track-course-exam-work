"""One-shot setup: create and seed the SQL database, then build the vector index.

    python scripts/bootstrap.py
    python scripts/bootstrap.py --backend memory
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from parking_bot.config import get_settings  # noqa: E402
from parking_bot.db.database import init_db  # noqa: E402
from parking_bot.retrieval.ingest import ingest  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Initialise the parking assistant's data.")
    parser.add_argument("--backend", choices=("milvus", "memory"), help="override VECTOR_STORE")
    parser.add_argument("--skip-index", action="store_true", help="only set up SQL")
    args = parser.parse_args(argv)

    settings = get_settings()

    print(f"SQL database: {settings.sqlite_path}")
    counts = init_db()
    print("  seeded " + ", ".join(f"{table}={n}" for table, n in counts.items()))

    if args.skip_index:
        return 0

    backend = args.backend or settings.vector_store
    print(f"Vector index: {backend}")
    try:
        report = ingest(backend=args.backend)
    except Exception as exc:
        print(f"  failed: {exc}", file=sys.stderr)
        if backend == "milvus":
            print(
                "  Start Milvus with `docker compose up -d`, or re-run with --backend memory.",
                file=sys.stderr,
            )
        return 1

    print("  " + report.render().replace("\n", "\n  "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
