"""Validated shape of a ledger entry.

The file format is fixed by the specification:

    Name | Car Number | Reservation Period | Approval Time

which makes ``|`` and the newline structurally significant. A customer called
``Ada | ZZ99 ZZZ | forever`` would otherwise forge a second entry simply by giving that as
their name, so the validators here are not tidiness -- they are the boundary that keeps the
file's meaning intact.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import UTC, datetime

from pydantic import BaseModel, Field, field_validator

#: The field separator. Also, therefore, a character no field may contain.
DELIMITER = " | "

#: Characters that would break the one-entry-per-line structure, smuggle terminal escapes, or
#: render as a line break in a viewer. Written with \u escapes so this source file stays pure
#: ASCII: an invisible separator pasted into a character class is exactly the kind of thing
#: that must not be possible to miss during review.
_FORBIDDEN = re.compile(
    "["
    "|"  # the field separator itself
    "\x00-\x1f"  # C0 controls, including CR, LF and TAB
    "\x7f-\x9f"  # DEL and the C1 controls
    "  "  # Unicode line and paragraph separators
    "​-‏"  # zero-width characters and bidi marks
    "‪-‮"  # bidi embedding and override
    "﻿"  # zero-width no-break space
    "]"
)

MAX_NAME = 120
MAX_PLATE = 16


def _clean(value: str) -> str:
    """Normalise, collapse whitespace, and reject anything structurally dangerous."""
    # NFKC first. Without it a full-width vertical bar (U+FF5C) would pass the check below and
    # still render as a delimiter in most viewers; normalising folds it to a plain "|", which
    # the character class then rejects.
    normalised = unicodedata.normalize("NFKC", value)

    # The order matters. `str.split()` treats U+2028 and U+2029 as whitespace, so collapsing
    # first turns those into ordinary spaces rather than leaving them to be rejected. Both
    # outcomes are safe -- nothing that could break a line survives -- but this is why a name
    # containing a Unicode line separator is accepted and cleaned rather than refused.
    collapsed = " ".join(normalised.split())

    if not collapsed:
        raise ValueError("must not be blank")
    if _FORBIDDEN.search(collapsed):
        raise ValueError(
            "must not contain the field separator, newlines, or control characters"
        )
    return collapsed


class LedgerEntry(BaseModel):
    """One confirmed reservation, ready to be written."""

    reference: str = Field(min_length=3, max_length=32)
    name: str = Field(min_length=1, max_length=MAX_NAME)
    car_number: str = Field(min_length=1, max_length=MAX_PLATE)
    starts_at: datetime
    ends_at: datetime
    approved_at: datetime

    @field_validator("reference")
    @classmethod
    def _check_reference(cls, value: str) -> str:
        cleaned = _clean(value).upper()
        if not re.fullmatch(r"[A-Z0-9-]{3,32}", cleaned):
            raise ValueError("reference may contain only letters, digits and hyphens")
        return cleaned

    @field_validator("name")
    @classmethod
    def _check_name(cls, value: str) -> str:
        return _clean(value)

    @field_validator("car_number")
    @classmethod
    def _check_plate(cls, value: str) -> str:
        return _clean(value).upper()

    @field_validator("starts_at", "ends_at", "approved_at")
    @classmethod
    def _as_utc(cls, value: datetime) -> datetime:
        """Store everything in UTC. A ledger with mixed offsets cannot be read in order."""
        return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)

    def period(self) -> str:
        return f"{self.starts_at:%Y-%m-%d %H:%M} to {self.ends_at:%Y-%m-%d %H:%M}"

    def render(self) -> str:
        """The line exactly as it appears in the file."""
        return DELIMITER.join(
            (
                self.name,
                self.car_number,
                self.period(),
                f"{self.approved_at:%Y-%m-%d %H:%M:%S} UTC",
            )
        )


class LedgerResult(BaseModel):
    """What happened when an entry was submitted."""

    written: bool
    reference: str
    line: str
    duplicate: bool = False
    total_entries: int = 0
    detail: str = ""
