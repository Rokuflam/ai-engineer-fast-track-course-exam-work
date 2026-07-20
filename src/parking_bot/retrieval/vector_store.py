"""Vector store construction, with two interchangeable backends.

``milvus``  -- Milvus standalone over gRPC, the deployment target.
``memory``  -- an in-process store with the same LangChain interface, used by the test suite
               and CI so that neither needs Docker.

Both are plain ``VectorStore`` implementations, so nothing downstream knows which is in use.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from parking_bot.config import get_settings
from parking_bot.retrieval.embeddings import get_embeddings

if TYPE_CHECKING:  # pragma: no cover
    from langchain_core.embeddings import Embeddings

# Milvus stores metadata in typed columns, so every field must be declared up front.
_METADATA_FIELDS = ("doc_id", "chunk_id", "title", "category", "sensitivity", "source")

_memory_stores: dict[str, VectorStore] = {}


class VectorStoreError(RuntimeError):
    """Raised when the configured backend cannot be reached or built."""


def _build_milvus(embeddings: Embeddings, collection: str, *, drop_old: bool) -> VectorStore:
    try:
        from langchain_milvus import Milvus
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise VectorStoreError(
            "langchain-milvus is not installed; run `pip install -r requirements.txt`"
        ) from exc

    settings = get_settings()
    try:
        return Milvus(
            embedding_function=embeddings,
            collection_name=collection,
            connection_args={"uri": settings.milvus_uri},
            auto_id=True,
            drop_old=drop_old,
            index_params={"index_type": "AUTOINDEX", "metric_type": "COSINE"},
        )
    except Exception as exc:
        raise VectorStoreError(
            f"could not connect to Milvus at {settings.milvus_uri}. "
            "Start it with `docker compose up -d`, or set VECTOR_STORE=memory to run without it."
        ) from exc


def _build_memory(embeddings: Embeddings, collection: str, *, drop_old: bool) -> VectorStore:
    from langchain_core.vectorstores import InMemoryVectorStore

    if drop_old:
        _memory_stores.pop(collection, None)
    if collection not in _memory_stores:
        _memory_stores[collection] = InMemoryVectorStore(embedding=embeddings)
    return _memory_stores[collection]


def get_vector_store(
    *,
    backend: str | None = None,
    collection: str | None = None,
    embeddings: Embeddings | None = None,
    drop_old: bool = False,
) -> VectorStore:
    """Return the configured vector store.

    ``drop_old`` deletes any existing collection first -- ingestion uses it so that re-running
    the pipeline replaces the index instead of appending a second copy of every chunk.
    """
    settings = get_settings()
    backend = backend or settings.vector_store
    collection = collection or settings.milvus_collection
    embeddings = embeddings or get_embeddings()

    if backend == "milvus":
        return _build_milvus(embeddings, collection, drop_old=drop_old)
    if backend == "memory":
        return _build_memory(embeddings, collection, drop_old=drop_old)
    raise VectorStoreError(f"unknown VECTOR_STORE {backend!r}; expected 'milvus' or 'memory'")


def add_documents(store: VectorStore, documents: list[Document]) -> int:
    """Write chunks to the store, normalising metadata to the declared field set.

    Milvus rejects rows whose metadata keys differ between documents, so every chunk is given
    the same keys with an empty string standing in for anything absent.
    """
    normalised = [
        Document(
            page_content=doc.page_content,
            metadata={field: str(doc.metadata.get(field, "")) for field in _METADATA_FIELDS},
        )
        for doc in documents
    ]
    store.add_documents(normalised)
    return len(normalised)


def reset_memory_stores() -> None:
    """Drop every cached in-process store. Used between tests."""
    _memory_stores.clear()
