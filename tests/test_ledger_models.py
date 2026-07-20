"""Entry validation.

The file format makes ``|`` and the newline structurally significant, so these are the tests
that stop a customer's name from forging a ledger entry.

Dangerous characters are written as ``chr(...)`` rather than pasted in literally: an invisible
separator sitting in a test file is unreviewable, and a tool that rewrites the file could
silently normalise it away and take the test's meaning with it.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from parking_bot.ledger.models import DELIMITER, LedgerEntry

START = datetime(2026, 8, 14, 9, 0)

LINE_SEPARATOR = chr(0x2028)
PARAGRAPH_SEPARATOR = chr(0x2029)
ZERO_WIDTH_SPACE = chr(0x200B)
BIDI_OVERRIDE = chr(0x202E)
BYTE_ORDER_MARK = chr(0xFEFF)
FULL_WIDTH_PIPE = chr(0xFF5C)


def _entry(**overrides) -> LedgerEntry:
    payload = {
        "reference": "PK-ABC234",
        "name": "Ada Lovelace",
        "car_number": "AB12 CDE",
        "starts_at": START,
        "ends_at": START + timedelta(hours=8),
        "approved_at": datetime(2026, 8, 1, 12, 34, 56),
    }
    payload.update(overrides)
    return LedgerEntry(**payload)


def test_render_matches_the_specified_format() -> None:
    """Name | Car Number | Reservation Period | Approval Time."""
    line = _entry().render()

    assert line == (
        "Ada Lovelace | AB12 CDE | "
        "2026-08-14 09:00 to 2026-08-14 17:00 | 2026-08-01 12:34:56 UTC"
    )
    assert line.count(DELIMITER) == 3


def test_a_rendered_line_is_always_one_line() -> None:
    assert len(_entry().render().splitlines()) == 1


def test_whitespace_is_collapsed() -> None:
    assert _entry(name="  Ada    Lovelace  ").name == "Ada Lovelace"


def test_plate_and_reference_are_upper_cased() -> None:
    entry = _entry(car_number="ab12 cde", reference="pk-abc234")

    assert entry.car_number == "AB12 CDE"
    assert entry.reference == "PK-ABC234"


@pytest.mark.parametrize(
    ("label", "name"),
    [
        ("delimiter", "Ada | ZZ99 ZZZ | forever"),
        ("bare pipe", "Ada|Bob"),
        ("null byte", "Ada" + chr(0) + "Bob"),
        ("ansi escape", "Ada" + chr(0x1B) + "[31mBob"),
        ("full-width pipe", "Ada" + FULL_WIDTH_PIPE + "Bob"),
        ("zero width space", "Ada" + ZERO_WIDTH_SPACE + "Bob"),
        ("bidi override", "Ada" + BIDI_OVERRIDE + "Bob"),
        ("byte order mark", "Ada" + BYTE_ORDER_MARK + "Bob"),
    ],
)
def test_structurally_dangerous_names_are_rejected(label: str, name: str) -> None:
    """Each of these would let a name forge or corrupt an entry."""
    with pytest.raises(ValidationError):
        _entry(name=name)


@pytest.mark.parametrize(
    ("label", "name"),
    [
        ("unicode line separator", "Ada" + LINE_SEPARATOR + "Lovelace"),
        ("paragraph separator", "Ada" + PARAGRAPH_SEPARATOR + "Lovelace"),
        ("carriage return", "Ada\rLovelace"),
        ("tab", "Ada\tLovelace"),
        ("newline with padding", "Ada\n   Lovelace"),
    ],
)
def test_whitespace_like_characters_are_neutralised_rather_than_rejected(
    label: str, name: str
) -> None:
    """``str.split()`` treats these as whitespace, so they collapse before the check sees them.

    That is safe -- nothing capable of breaking a line survives -- but it means they are
    cleaned rather than refused. Pinned here so a future change to the cleaning order cannot
    silently start letting a real separator through.
    """
    entry = _entry(name=name)

    assert entry.name == "Ada Lovelace"
    assert len(entry.render().splitlines()) == 1


def test_a_dangerous_plate_is_rejected() -> None:
    with pytest.raises(ValidationError):
        _entry(car_number="AB12|CDE")


@pytest.mark.parametrize("reference", ["PK ABC", "PK/ABC234", "PK.ABC", "../../etc", "AB"])
def test_implausible_references_are_rejected(reference: str) -> None:
    with pytest.raises(ValidationError):
        _entry(reference=reference)


def test_blank_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        _entry(name="   ")


def test_over_long_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        _entry(name="A" * 200)


def test_naive_timestamps_are_treated_as_utc() -> None:
    assert _entry().approved_at.tzinfo == UTC


def test_aware_timestamps_are_converted_to_utc() -> None:
    """A ledger with mixed offsets cannot be read in chronological order."""
    entry = _entry(approved_at=datetime(2026, 8, 1, 14, 0, tzinfo=timezone(timedelta(hours=2))))

    assert entry.approved_at.tzinfo == UTC
    assert entry.approved_at.hour == 12


def test_period_is_rendered_readably() -> None:
    assert _entry().period() == "2026-08-14 09:00 to 2026-08-14 17:00"
