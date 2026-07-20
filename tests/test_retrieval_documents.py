from __future__ import annotations

from pathlib import Path

import pytest

from parking_bot.retrieval.documents import (
    load_and_split,
    load_documents,
    parse_frontmatter,
    split_documents,
)


def test_parse_frontmatter_splits_metadata_from_body() -> None:
    metadata, body = parse_frontmatter("---\ndoc_id: x\ntitle: Y\n---\n# Heading\n\ntext")

    assert metadata == {"doc_id": "x", "title": "Y"}
    assert body.startswith("# Heading")


def test_parse_frontmatter_passes_through_plain_markdown() -> None:
    metadata, body = parse_frontmatter("# Just a heading\n")

    assert metadata == {}
    assert body == "# Just a heading\n"


def test_corpus_loads_with_complete_metadata() -> None:
    documents = load_documents()

    assert len(documents) >= 5
    for document in documents:
        assert {"doc_id", "title", "category", "sensitivity", "source"} <= set(
            document.metadata
        )


def test_corpus_contains_both_public_and_confidential_documents() -> None:
    levels = {doc.metadata["sensitivity"] for doc in load_documents()}

    # The confidential documents exist on purpose: they are what the guard rail is tested on.
    assert "public" in levels
    assert "confidential" in levels


def test_missing_frontmatter_key_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "broken.md").write_text("---\ndoc_id: x\n---\nbody", encoding="utf-8")

    with pytest.raises(ValueError, match="missing frontmatter keys"):
        load_documents(tmp_path)


def test_unknown_sensitivity_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "broken.md").write_text(
        "---\ndoc_id: x\ntitle: T\ncategory: c\nsensitivity: top-secret\n---\nbody",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unknown sensitivity"):
        load_documents(tmp_path)


def test_empty_directory_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path)


def test_chunks_inherit_metadata_and_get_unique_ids() -> None:
    chunks = load_and_split()

    assert len(chunks) > len(load_documents())
    chunk_ids = [chunk.metadata["chunk_id"] for chunk in chunks]
    assert len(chunk_ids) == len(set(chunk_ids))
    for chunk in chunks:
        assert chunk.metadata["sensitivity"]
        assert chunk.metadata["chunk_id"].startswith(chunk.metadata["doc_id"])


def test_chunk_size_is_respected_within_tolerance() -> None:
    chunks = split_documents(load_documents(), chunk_size=400, chunk_overlap=40)

    # The splitter will not break a token, so allow modest overshoot but not unbounded.
    assert max(len(chunk.page_content) for chunk in chunks) < 800
