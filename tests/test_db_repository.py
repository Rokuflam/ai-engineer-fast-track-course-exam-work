from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta

import pytest

from parking_bot.db import repository as repo
from parking_bot.db.models import ReservationRequest
from parking_bot.db.repository import LotNotFoundError

START = datetime(2026, 8, 14, 9, 0)


def _request(**overrides) -> ReservationRequest:
    payload = {
        "lot_code": "RIVERSIDE",
        "first_name": "Ada",
        "last_name": "Lovelace",
        "plate": "AB12 CDE",
        "starts_at": START,
        "ends_at": START + timedelta(hours=8),
    }
    payload.update(overrides)
    return ReservationRequest(**payload)


def test_list_lots_returns_every_site(conn: sqlite3.Connection) -> None:
    codes = {lot.code for lot in repo.list_lots(conn)}
    assert codes == {"CENTRAL_PLAZA", "RIVERSIDE", "STATION_NORTH"}


@pytest.mark.parametrize(
    "query",
    ["RIVERSIDE", "riverside", "Riverside Open Lot", "riverside open lot", "  Riverside  "],
)
def test_resolve_lot_accepts_many_spellings(conn: sqlite3.Connection, query: str) -> None:
    assert repo.resolve_lot(conn, query).code == "RIVERSIDE"


def test_resolve_lot_handles_underscored_and_spaced_codes(conn: sqlite3.Connection) -> None:
    assert repo.resolve_lot(conn, "station north").code == "STATION_NORTH"
    assert repo.resolve_lot(conn, "STATION_NORTH").code == "STATION_NORTH"


def test_resolve_lot_rejects_unknown_site(conn: sqlite3.Connection) -> None:
    with pytest.raises(LotNotFoundError, match="Known sites"):
        repo.resolve_lot(conn, "Heathrow long stay")


def test_resolve_lot_rejects_blank(conn: sqlite3.Connection) -> None:
    with pytest.raises(LotNotFoundError):
        repo.resolve_lot(conn, "   ")


def test_availability_round_trips(conn: sqlite3.Connection) -> None:
    updated = repo.set_availability(conn, "RIVERSIDE", 7, accessible_available=2, ev_available=1)

    assert updated.available_spaces == 7
    assert repo.get_availability(conn, "RIVERSIDE").available_spaces == 7


def test_opening_hours_cover_the_week(conn: sqlite3.Connection) -> None:
    hours = repo.get_opening_hours(conn, "CENTRAL_PLAZA")

    assert [entry.day_of_week for entry in hours] == list(range(7))


def test_tariffs_are_returned_for_a_site(conn: sqlite3.Connection) -> None:
    types = {tariff.tariff_type for tariff in repo.get_tariffs(conn, "CENTRAL_PLAZA")}

    assert {"hourly", "daily_max"} <= types


def test_create_reservation_starts_pending(conn: sqlite3.Connection) -> None:
    reservation = repo.create_reservation(conn, _request())

    assert reservation.status == "pending"
    assert reservation.reference.startswith("PK-")
    assert repo.get_reservation(conn, reservation.reference) is not None


def test_create_reservation_rejects_unknown_lot(conn: sqlite3.Connection) -> None:
    with pytest.raises(LotNotFoundError):
        repo.create_reservation(conn, _request(lot_code="NO_SUCH_LOT"))


def test_references_are_unique(conn: sqlite3.Connection) -> None:
    references = {repo.create_reservation(conn, _request()).reference for _ in range(20)}
    assert len(references) == 20


def test_count_overlapping_counts_only_intersecting_periods(conn: sqlite3.Connection) -> None:
    repo.create_reservation(conn, _request())

    overlapping = repo.count_overlapping(
        conn, "RIVERSIDE", START + timedelta(hours=4), START + timedelta(hours=12)
    )
    disjoint = repo.count_overlapping(
        conn, "RIVERSIDE", START + timedelta(days=2), START + timedelta(days=2, hours=4)
    )

    assert overlapping == 1
    assert disjoint == 0


def test_count_overlapping_ignores_rejected(conn: sqlite3.Connection) -> None:
    reservation = repo.create_reservation(conn, _request())
    repo.set_reservation_status(conn, reservation.reference, "rejected", note="site closed")

    assert repo.count_overlapping(conn, "RIVERSIDE", START, START + timedelta(hours=8)) == 0


def test_set_reservation_status_records_the_note(conn: sqlite3.Connection) -> None:
    reservation = repo.create_reservation(conn, _request())

    updated = repo.set_reservation_status(
        conn, reservation.reference, "confirmed", note="bay 3B allocated"
    )

    assert updated.status == "confirmed"
    assert updated.decision_note == "bay 3B allocated"


def test_set_reservation_status_rejects_unknown_reference(conn: sqlite3.Connection) -> None:
    with pytest.raises(LookupError):
        repo.set_reservation_status(conn, "PK-NOPE00", "confirmed")


def test_list_reservations_filters_by_status(conn: sqlite3.Connection) -> None:
    first = repo.create_reservation(conn, _request())
    repo.create_reservation(conn, _request(plate="ZZ99 ZZZ"))
    repo.set_reservation_status(conn, first.reference, "confirmed")

    assert len(repo.list_reservations(conn, status="pending")) == 1
    assert len(repo.list_reservations(conn)) == 2
