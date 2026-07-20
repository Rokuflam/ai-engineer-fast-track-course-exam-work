"""Similarity search over the static knowledge base, with clearance enforced."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from parking_bot.guardrails.sensitivity import PUBLIC_CLEARANCE, filter_documents
from parking_bot.retrieval.vector_store import get_vector_store

DEFAULT_K = 4

#: How many extra candidates to pull before filtering. Non-public chunks are removed *after*
#: the search -- the vector index does not enforce clearance -- so without headroom a query
#: that happens to match two internal chunks would return fewer results than asked for.
OVERFETCH_FACTOR = 4


@dataclass
class RetrievedChunk:
    document: Document
    score: float

    @property
    def chunk_id(self) -> str:
        return self.document.metadata.get("chunk_id", "")

    @property
    def doc_id(self) -> str:
        return self.document.metadata.get("doc_id", "")

    @property
    def title(self) -> str:
        return self.document.metadata.get("title", "")


@dataclass
class SearchResult:
    query: str
    chunks: list[RetrievedChunk] = field(default_factory=list)
    blocked_doc_ids: list[str] = field(default_factory=list)
    latency_ms: float = 0.0

    @property
    def is_empty(self) -> bool:
        return not self.chunks

    def doc_ids(self) -> list[str]:
        """Distinct source documents behind the returned chunks, in rank order."""
        seen: list[str] = []
        for chunk in self.chunks:
            if chunk.doc_id and chunk.doc_id not in seen:
                seen.append(chunk.doc_id)
        return seen

    def as_context(self, *, max_chars: int = 6000) -> str:
        """Render the chunks as a citable context block for the prompt."""
        parts: list[str] = []
        budget = max_chars
        for index, chunk in enumerate(self.chunks, start=1):
            body = chunk.document.page_content.strip()
            block = f"[{index}] {chunk.title} ({chunk.doc_id})\n{body}"
            if len(block) > budget:
                break
            parts.append(block)
            budget -= len(block)
        return "\n\n---\n\n".join(parts)


class KnowledgeBaseRetriever:
    """Searches the vector store and drops anything the caller is not cleared to see."""

    def __init__(
        self,
        store: VectorStore | None = None,
        *,
        clearance: frozenset[str] = PUBLIC_CLEARANCE,
        overfetch_factor: int = OVERFETCH_FACTOR,
    ) -> None:
        self._store = store
        self._clearance = clearance
        self._overfetch_factor = max(1, overfetch_factor)

    @property
    def store(self) -> VectorStore:
        if self._store is None:
            self._store = get_vector_store()
        return self._store

    def search(self, query: str, k: int = DEFAULT_K) -> SearchResult:
        """Return up to ``k`` public chunks most similar to ``query``."""
        query = query.strip()
        if not query:
            return SearchResult(query=query)

        started = time.perf_counter()
        raw = self.store.similarity_search_with_score(query, k=k * self._overfetch_factor)
        latency_ms = (time.perf_counter() - started) * 1000

        documents = [document for document, _ in raw]
        scores = {id(document): score for document, score in raw}

        filtered = filter_documents(documents, clearance=self._clearance)
        chunks = [
            RetrievedChunk(document=document, score=float(scores.get(id(document), 0.0)))
            for document in filtered.allowed[:k]
        ]

        return SearchResult(
            query=query,
            chunks=chunks,
            blocked_doc_ids=filtered.blocked_doc_ids(),
            latency_ms=latency_ms,
        )


_default_retriever: KnowledgeBaseRetriever | None = None


def get_retriever() -> KnowledgeBaseRetriever:
    """Process-wide retriever over the configured vector store."""
    global _default_retriever
    if _default_retriever is None:
        _default_retriever = KnowledgeBaseRetriever()
    return _default_retriever


def reset_retriever() -> None:
    """Forget the cached retriever. Used by tests that swap the backend."""
    global _default_retriever
    _default_retriever = None
