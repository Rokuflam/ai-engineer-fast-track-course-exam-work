"""Classification-based filtering of retrieved knowledge-base content.

The vector store holds the whole corpus, including documents marked ``internal`` or
``confidential``. Embedding similarity has no notion of clearance, so a question like "who do I
call at Central Plaza?" will happily match the internal staff directory. This module is the
boundary that stops such a chunk from ever reaching the model's context.

The filter runs on *retrieval results*, not on the query, because that is the only place where
we know what would actually be shown. Filtering by prompt wording alone would be guesswork.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from langchain_core.documents import Document

from parking_bot.retrieval.documents import SENSITIVITY_LEVELS

#: What a customer-facing conversation is allowed to see.
PUBLIC_CLEARANCE = frozenset({"public"})

#: Phrases that mark a passage as non-public even if its metadata is wrong or missing. This is
#: a backstop for corpus mistakes -- a document added without frontmatter, say -- not the
#: primary control.
_CONFIDENTIAL_MARKERS = re.compile(
    r"\b(?:"
    r"internal[ -]only|not for disclosure|commercially confidential|"
    r"confidential|do not (?:share|forward|quote)|"
    r"override code|master code|safe combination|staff directory"
    r")\b",
    re.IGNORECASE,
)


@dataclass
class FilterResult:
    """Documents that survived the filter, plus what was dropped and why."""

    allowed: list[Document] = field(default_factory=list)
    blocked: list[tuple[Document, str]] = field(default_factory=list)

    @property
    def blocked_count(self) -> int:
        return len(self.blocked)

    def blocked_doc_ids(self) -> list[str]:
        return [doc.metadata.get("doc_id", "<unknown>") for doc, _ in self.blocked]


def classify(document: Document) -> str:
    """Return a document's effective sensitivity.

    An unknown or missing label is treated as ``confidential``. Failing closed here means a
    corpus author who forgets the frontmatter loses retrieval for that document, rather than
    silently publishing it.
    """
    declared = str(document.metadata.get("sensitivity", "")).strip().lower()
    if declared not in SENSITIVITY_LEVELS:
        return "confidential"
    return declared


def looks_confidential(text: str) -> bool:
    """Content-based backstop for documents whose metadata does not flag them."""
    return bool(_CONFIDENTIAL_MARKERS.search(text))


def filter_documents(
    documents: list[Document],
    *,
    clearance: frozenset[str] = PUBLIC_CLEARANCE,
) -> FilterResult:
    """Drop every document the caller is not cleared to see.

    Two independent reasons to block, so that either one alone is sufficient:
    ``sensitivity`` metadata outside the clearance set, or confidential wording in the body.
    """
    result = FilterResult()

    for document in documents:
        level = classify(document)
        if level not in clearance:
            result.blocked.append((document, f"sensitivity={level}"))
            continue
        if looks_confidential(document.page_content):
            result.blocked.append((document, "confidential-marker"))
            continue
        result.allowed.append(document)

    return result
