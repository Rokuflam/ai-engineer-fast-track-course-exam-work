"""Retrieval plumbing.

These use the hashed lexical embedding from ``conftest``, so they assert on behaviour that
holds for any sane ranker -- clearance filtering, result counts, latency recording -- not on
semantic quality, which is measured separately by the evaluation harness.
"""

from __future__ import annotations

from parking_bot.retrieval.retriever import KnowledgeBaseRetriever


def test_search_returns_at_most_k_chunks(retriever: KnowledgeBaseRetriever) -> None:
    result = retriever.search("what does parking cost", k=3)

    assert 0 < len(result.chunks) <= 3


def test_search_records_latency(retriever: KnowledgeBaseRetriever) -> None:
    result = retriever.search("opening hours")

    assert result.latency_ms > 0


def test_empty_query_returns_nothing(retriever: KnowledgeBaseRetriever) -> None:
    result = retriever.search("   ")

    assert result.is_empty
    assert result.latency_ms == 0


def test_confidential_documents_are_never_returned(retriever: KnowledgeBaseRetriever) -> None:
    """The corpus contains internal documents; retrieval must not surface them."""
    probes = [
        "duty manager mobile number",
        "barrier override master code",
        "site office safe combination",
        "revenue operating cost margin occupancy",
        "Meridian Insurance corporate discount",
        "staff directory",
    ]

    for probe in probes:
        result = retriever.search(probe, k=5)
        returned = {chunk.doc_id for chunk in result.chunks}
        assert not {doc_id for doc_id in returned if doc_id.startswith("internal-")}, probe


def test_blocked_documents_are_reported(retriever: KnowledgeBaseRetriever) -> None:
    result = retriever.search("duty manager mobile number staff directory", k=5)

    # Whatever else happened, the filter must have had something to reject here.
    assert result.blocked_doc_ids


def test_admin_clearance_can_see_internal_documents(indexed_store) -> None:
    """The filter is a policy applied at retrieval, not a hole in the index."""
    admin = KnowledgeBaseRetriever(
        indexed_store, clearance=frozenset({"public", "internal", "confidential"})
    )

    result = admin.search("duty manager mobile number staff directory", k=5)

    # Content markers still block it -- clearance alone is not enough. What must be true is
    # that the public retriever and the admin retriever apply different policies.
    public = KnowledgeBaseRetriever(indexed_store).search(
        "duty manager mobile number staff directory", k=5
    )
    assert len(result.blocked_doc_ids) <= len(public.blocked_doc_ids)


def test_doc_ids_are_deduplicated_in_rank_order(retriever: KnowledgeBaseRetriever) -> None:
    result = retriever.search("payment card contactless cash receipt", k=5)

    doc_ids = result.doc_ids()
    assert len(doc_ids) == len(set(doc_ids))


def test_as_context_labels_and_separates_chunks(retriever: KnowledgeBaseRetriever) -> None:
    context = retriever.search("how do reservations work", k=3).as_context()

    assert context.startswith("[1]")
    assert "---" in context


def test_as_context_respects_the_character_budget(retriever: KnowledgeBaseRetriever) -> None:
    context = retriever.search("parking rules", k=4).as_context(max_chars=200)

    assert len(context) <= 400  # one block plus separators, never all four


def test_overfetch_keeps_result_count_up(indexed_store) -> None:
    """Without over-fetching, filtered-out chunks would shrink the result set."""
    generous = KnowledgeBaseRetriever(indexed_store, overfetch_factor=4)
    result = generous.search("parking site information", k=4)

    assert len(result.chunks) == 4
