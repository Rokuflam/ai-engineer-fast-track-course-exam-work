from __future__ import annotations

import pytest

from parking_bot.retrieval.documents import load_and_split
from parking_bot.retrieval.ingest import ingest
from parking_bot.retrieval.vector_store import (
    VectorStoreError,
    add_documents,
    get_vector_store,
    reset_memory_stores,
)


def test_memory_backend_is_reused_for_the_same_collection(embeddings) -> None:
    first = get_vector_store(backend="memory", collection="c1", embeddings=embeddings)
    second = get_vector_store(backend="memory", collection="c1", embeddings=embeddings)

    assert first is second


def test_different_collections_are_isolated(embeddings) -> None:
    first = get_vector_store(backend="memory", collection="a", embeddings=embeddings)
    second = get_vector_store(backend="memory", collection="b", embeddings=embeddings)

    assert first is not second


def test_drop_old_replaces_the_collection(embeddings) -> None:
    first = get_vector_store(backend="memory", collection="c2", embeddings=embeddings)
    second = get_vector_store(
        backend="memory", collection="c2", embeddings=embeddings, drop_old=True
    )

    assert first is not second


def test_unknown_backend_is_rejected(embeddings) -> None:
    with pytest.raises(VectorStoreError, match="unknown VECTOR_STORE"):
        get_vector_store(backend="redis", embeddings=embeddings)


def test_add_documents_normalises_metadata_keys(embeddings) -> None:
    store = get_vector_store(backend="memory", collection="c3", embeddings=embeddings)

    written = add_documents(store, load_and_split()[:5])

    assert written == 5
    hits = store.similarity_search("parking", k=1)
    assert set(hits[0].metadata) == {
        "doc_id",
        "chunk_id",
        "title",
        "category",
        "sensitivity",
        "source",
    }


def test_ingest_reports_what_it_wrote(embeddings) -> None:
    store = get_vector_store(
        backend="memory", collection="c4", embeddings=embeddings, drop_old=True
    )

    report = ingest(store=store)

    assert report.chunks > 0
    assert report.documents >= 5
    assert report.by_sensitivity.get("confidential", 0) > 0
    assert "Ingested" in report.render()


def test_reset_memory_stores_clears_the_cache(embeddings) -> None:
    first = get_vector_store(backend="memory", collection="c5", embeddings=embeddings)
    reset_memory_stores()
    second = get_vector_store(backend="memory", collection="c5", embeddings=embeddings)

    assert first is not second
