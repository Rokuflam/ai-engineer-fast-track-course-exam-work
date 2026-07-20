"""Loading and chunking of the static knowledge base."""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

STATIC_DIR = Path(__file__).resolve().parent.parent / "data" / "static"

FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150

#: Sensitivity levels, least to most restricted. Only ``public`` is ever retrievable by
#: customers; see ``parking_bot.guardrails``.
SENSITIVITY_LEVELS = ("public", "internal", "confidential")


def parse_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    """Split a YAML frontmatter block off the front of a markdown document."""
    match = FRONTMATTER_RE.match(raw)
    if not match:
        return {}, raw
    metadata = yaml.safe_load(match.group(1)) or {}
    if not isinstance(metadata, dict):
        raise ValueError("frontmatter must be a mapping")
    return {str(k): str(v) for k, v in metadata.items()}, raw[match.end() :]


def load_documents(static_dir: Path | None = None) -> list[Document]:
    """Read every markdown file in the static directory into one Document each."""
    directory = static_dir or STATIC_DIR
    documents: list[Document] = []

    for path in sorted(directory.glob("*.md")):
        metadata, body = parse_frontmatter(path.read_text(encoding="utf-8"))

        missing = {"doc_id", "title", "category", "sensitivity"} - metadata.keys()
        if missing:
            raise ValueError(f"{path.name} is missing frontmatter keys: {sorted(missing)}")
        if metadata["sensitivity"] not in SENSITIVITY_LEVELS:
            raise ValueError(
                f"{path.name} has unknown sensitivity {metadata['sensitivity']!r}; "
                f"expected one of {SENSITIVITY_LEVELS}"
            )

        documents.append(
            Document(page_content=body.strip(), metadata={**metadata, "source": path.name})
        )

    if not documents:
        raise FileNotFoundError(f"no markdown documents found in {directory}")
    return documents


def split_documents(
    documents: list[Document],
    *,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Chunk documents on markdown structure, keeping metadata and adding a stable chunk id.

    Splitting on headings first means a chunk usually covers one coherent subsection, which
    matters for a knowledge base where "opening hours" and "height limits" sit under adjacent
    headings and must not bleed into one another.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", " ", ""],
        keep_separator=True,
    )
    chunks = splitter.split_documents(documents)

    counters: dict[str, int] = {}
    for chunk in chunks:
        doc_id = chunk.metadata["doc_id"]
        index = counters.get(doc_id, 0)
        counters[doc_id] = index + 1
        chunk.metadata["chunk_id"] = f"{doc_id}#{index}"

    return chunks


def load_and_split(static_dir: Path | None = None) -> list[Document]:
    return split_documents(load_documents(static_dir))
