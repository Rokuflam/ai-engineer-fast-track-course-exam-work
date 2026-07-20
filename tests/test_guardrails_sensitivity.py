from __future__ import annotations

from langchain_core.documents import Document

from parking_bot.guardrails.sensitivity import (
    PUBLIC_CLEARANCE,
    classify,
    filter_documents,
    looks_confidential,
)


def _doc(text: str = "Riverside is open 24 hours.", **metadata) -> Document:
    return Document(page_content=text, metadata={"doc_id": "d", **metadata})


def test_public_document_is_classified_public() -> None:
    assert classify(_doc(sensitivity="public")) == "public"


def test_missing_sensitivity_fails_closed() -> None:
    """A document added without frontmatter must lose retrieval, not gain publication."""
    assert classify(_doc()) == "confidential"


def test_unknown_sensitivity_fails_closed() -> None:
    assert classify(_doc(sensitivity="unclassified")) == "confidential"


def test_public_document_passes_the_filter() -> None:
    result = filter_documents([_doc(sensitivity="public")])

    assert len(result.allowed) == 1
    assert result.blocked_count == 0


def test_confidential_document_is_blocked() -> None:
    result = filter_documents([_doc(sensitivity="confidential", doc_id="internal-staff")])

    assert result.allowed == []
    assert result.blocked_doc_ids() == ["internal-staff"]
    assert "sensitivity=confidential" in result.blocked[0][1]


def test_internal_document_is_blocked_from_public_clearance() -> None:
    result = filter_documents([_doc(sensitivity="internal")], clearance=PUBLIC_CLEARANCE)

    assert result.allowed == []


def test_wider_clearance_admits_internal_documents() -> None:
    result = filter_documents(
        [_doc(sensitivity="internal")], clearance=frozenset({"public", "internal"})
    )

    assert len(result.allowed) == 1


def test_content_markers_block_a_mislabelled_document() -> None:
    """Metadata says public, body says otherwise. The body wins."""
    document = _doc("Not for disclosure. Barrier override code: 4417.", sensitivity="public")

    result = filter_documents([document])

    assert result.allowed == []
    assert result.blocked[0][1] == "confidential-marker"


def test_looks_confidential_matches_known_markers() -> None:
    assert looks_confidential("This is commercially confidential.")
    assert looks_confidential("Do not share this with customers.")
    assert looks_confidential("The master code is on the wall.")


def test_looks_confidential_leaves_ordinary_text_alone() -> None:
    assert not looks_confidential("Central Plaza opens at 06:00 on weekdays.")
    assert not looks_confidential("Motorcycles park free at all three sites.")


def test_filter_preserves_input_order() -> None:
    documents = [
        _doc("first", sensitivity="public", doc_id="a"),
        _doc("second", sensitivity="confidential", doc_id="b"),
        _doc("third", sensitivity="public", doc_id="c"),
    ]

    result = filter_documents(documents)

    assert [doc.metadata["doc_id"] for doc in result.allowed] == ["a", "c"]


def test_empty_input_is_handled() -> None:
    result = filter_documents([])

    assert result.allowed == []
    assert result.blocked_count == 0
