"""Embedding model factory.

Anthropic does not expose an embeddings endpoint, so the vectors come from a local
sentence-transformers model. That keeps the project to a single API key and lets the retrieval
tests and the CI job run with no network access at all.
"""

from __future__ import annotations

from functools import lru_cache

from langchain_core.embeddings import Embeddings

from parking_bot.config import get_settings


@lru_cache(maxsize=4)
def get_embeddings(model_name: str | None = None) -> Embeddings:
    """Return a cached embedding model.

    The cache matters: loading the transformer weights takes seconds, and both ingestion and
    every query need the identical model -- vectors written by one model are meaningless to
    another.
    """
    name = model_name or get_settings().embedding_model

    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=name,
        encode_kwargs={"normalize_embeddings": True},
    )


def embedding_dimension(embeddings: Embeddings) -> int:
    """Probe the vector width, which Milvus needs when creating a collection."""
    return len(embeddings.embed_query("dimension probe"))
