from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from pydantic import ValidationError

from parking_bot.db.models import Availability, OpeningHours, ReservationRequest

START = datetime(2026, 8, 14, 9, 0)


def _request(**overrides) -> ReservationRequest:
    payload = {
        "lot_code": "RIVERSIDE",
        "first_name": "Ada",
        "last_name": "Lovelace",
        "plate": "ab12 cde",
        "starts_at": START,
        "ends_at": START + timedelta(hours=8),
    }
    payload.update(overrides)
    return ReservationRequest(**payload)


def test_plate_is_upper_cased_and_whitespace_collapsed() -> None:
    assert _request(plate="  ab12   cde ").plate == "AB12 CDE"


def test_names_are_trimmed() -> None:
    request = _request(first_name="  Ada  ", last_name="  Lovelace ")
    assert (request.first_name, request.last_name) == ("Ada", "Lovelace")


@pytest.mark.parametrize("plate", ["", "!", "@@@@", "A"])
def test_implausible_plate_is_rejected(plate: str) -> None:
    with pytest.raises(ValidationError):
        _request(plate=plate)


def test_period_must_move_forwards() -> None:
    with pytest.raises(ValidationError, match="after its start"):
        _request(ends_at=START - timedelta(hours=1))


def test_period_longer_than_thirty_days_is_rejected() -> None:
    with pytest.raises(ValidationError, match="30 consecutive days"):
        _request(ends_at=START + timedelta(days=31))


def test_blank_name_is_rejected() -> None:
    with pytest.raises(ValidationError):
        _request(first_name="   ")


def test_availability_reports_full_lot() -> None:
    availability = Availability(
        lot_code="RIVERSIDE", available_spaces=0, updated_at=datetime(2026, 1, 1)
    )
    assert availability.is_full


def test_opening_hours_describe_each_shape() -> None:
    assert OpeningHours(lot_code="X", day_of_week=0, is_24h=True).describe() == (
        "Monday: open 24 hours"
    )
    assert OpeningHours(lot_code="X", day_of_week=6, is_closed=True).describe() == (
        "Sunday: closed"
    )
    assert "06:00" in OpeningHours(
        lot_code="X", day_of_week=1, opens="06:00", closes="23:00"
    ).describe()
