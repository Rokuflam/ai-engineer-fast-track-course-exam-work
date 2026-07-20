from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta

import pytest

from parking_bot.admin_agent.risk import assess
from parking_bot.db import repository as repo
from parking_bot.db.models import ReservationRequest

NOW = datetime(2026, 8, 1, 12, 0, tzinfo=UTC)


def _book(conn: sqlite3.Connection, **overrides):
    start = NOW.replace(tzinfo=None) + timedelta(days=7)
    payload = {
        "lot_code": "RIVERSIDE",
        "first_name": "Ada",
        "last_name": "Lovelace",
        "plate": "AB12 CDE",
        "starts_at": start,
        "ends_at": start + timedelta(hours=8),
    }
    payload.update(overrides)
    return repo.create_reservation(conn, ReservationRequest(**payload))


def _codes(assessment) -> set[str]:
    return {finding.code for finding in assessment.findings}


def test_an_ordinary_booking_has_no_findings(conn: sqlite3.Connection) -> None:
    assessment = assess(conn, _book(conn), now=NOW)

    assert assessment.findings == []
    assert assessment.recommendation == "approve"


def test_a_period_already_in_the_past_is_a_blocker(conn: sqlite3.Connection) -> None:
    start = NOW.replace(tzinfo=None) - timedelta(days=2)
    reservation = _book(conn, starts_at=start, ends_at=start + timedelta(hours=4))

    assessment = assess(conn, reservation, now=NOW)

    assert "starts_in_past" in _codes(assessment)
    assert assessment.recommendation == "reject"


def test_booking_beyond_the_policy_horizon_is_a_blocker(conn: sqlite3.Connection) -> None:
    start = NOW.replace(tzinfo=None) + timedelta(days=120)
    reservation = _book(conn, starts_at=start, ends_at=start + timedelta(hours=4))

    assert "beyond_horizon" in _codes(assess(conn, reservation, now=NOW))


def test_a_week_long_stay_is_a_warning_not_a_blocker(conn: sqlite3.Connection) -> None:
    start = NOW.replace(tzinfo=None) + timedelta(days=7)
    reservation = _book(conn, starts_at=start, ends_at=start + timedelta(days=10))

    assessment = assess(conn, reservation, now=NOW)

    assert "long_stay" in _codes(assessment)
    assert assessment.recommendation == "review"


def test_starting_within_two_hours_is_only_informational(conn: sqlite3.Connection) -> None:
    start = NOW.replace(tzinfo=None) + timedelta(minutes=30)
    reservation = _book(conn, starts_at=start, ends_at=start + timedelta(hours=3))

    assessment = assess(conn, reservation, now=NOW)

    assert "short_notice" in _codes(assessment)
    assert assessment.recommendation == "approve"  # info alone does not block


def test_arriving_before_a_site_opens_is_a_warning(conn: sqlite3.Connection) -> None:
    """Central Plaza opens at 06:00 on weekdays; Riverside is 24 hours."""
    monday = datetime(2026, 8, 3, 4, 30)  # a Monday, 04:30
    reservation = _book(
        conn, lot_code="CENTRAL_PLAZA", starts_at=monday, ends_at=monday + timedelta(hours=6)
    )

    assessment = assess(conn, reservation, now=NOW)

    assert "outside_hours_on_arrival" in _codes(assessment)
    assert assessment.recommendation == "review"


def test_a_twenty_four_hour_site_never_triggers_an_hours_warning(
    conn: sqlite3.Connection
) -> None:
    monday = datetime(2026, 8, 3, 4, 30)
    reservation = _book(
        conn, lot_code="RIVERSIDE", starts_at=monday, ends_at=monday + timedelta(hours=6)
    )

    assert not {code for code in _codes(assess(conn, reservation, now=NOW))
                if code.startswith("outside_hours")}


def test_past_midnight_closing_is_understood(conn: sqlite3.Connection) -> None:
    """Central Plaza closes at 01:00 on Friday, so 23:30 Friday is inside opening hours."""
    friday_night = datetime(2026, 8, 7, 23, 30)  # a Friday
    reservation = _book(
        conn,
        lot_code="CENTRAL_PLAZA",
        starts_at=friday_night,
        ends_at=friday_night + timedelta(hours=1),
    )

    assert "outside_hours_on_arrival" not in _codes(assess(conn, reservation, now=NOW))


def test_capacity_pressure_is_a_warning(conn: sqlite3.Connection) -> None:
    start = NOW.replace(tzinfo=None) + timedelta(days=7)
    # Riverside holds 240. Fill it past the 85% warning line but below capacity.
    for index in range(210):
        _book(conn, plate=f"ZZ{index:02d} AAA", starts_at=start, ends_at=start + timedelta(hours=8))

    assessment = assess(conn, _book(conn, plate="QQ11 QQQ"), now=NOW)

    assert "near_capacity" in _codes(assessment)
    assert assessment.recommendation == "review"


def test_exceeding_capacity_is_a_blocker(conn: sqlite3.Connection) -> None:
    start = NOW.replace(tzinfo=None) + timedelta(days=7)
    for index in range(241):
        _book(conn, plate=f"YY{index:03d}A", starts_at=start, ends_at=start + timedelta(hours=8))

    assessment = assess(conn, _book(conn, plate="QQ11 QQQ"), now=NOW)

    assert "over_capacity" in _codes(assessment)
    assert assessment.recommendation == "reject"


def test_the_reservation_under_review_is_not_counted_against_itself(
    conn: sqlite3.Connection
) -> None:
    """It is already stored as pending, so a naive count would always be one too high."""
    reservation = _book(conn)

    assessment = assess(conn, reservation, now=NOW)

    assert "near_capacity" not in _codes(assessment)
    assert "over_capacity" not in _codes(assessment)


def test_an_overlapping_booking_for_the_same_vehicle_is_flagged(
    conn: sqlite3.Connection
) -> None:
    start = NOW.replace(tzinfo=None) + timedelta(days=7)
    _book(conn, starts_at=start, ends_at=start + timedelta(hours=8))
    duplicate = _book(
        conn, starts_at=start + timedelta(hours=1), ends_at=start + timedelta(hours=5)
    )

    assessment = assess(conn, duplicate, now=NOW)

    assert "duplicate_booking" in _codes(assessment)


def test_too_many_future_bookings_for_one_vehicle_is_flagged(
    conn: sqlite3.Connection
) -> None:
    base = NOW.replace(tzinfo=None) + timedelta(days=7)
    for day in range(4):
        _book(
            conn,
            starts_at=base + timedelta(days=day * 2),
            ends_at=base + timedelta(days=day * 2, hours=4),
        )

    latest = repo.list_reservations(conn)[0]
    assert "too_many_reservations" in _codes(assess(conn, latest, now=NOW))


def test_a_rejected_booking_does_not_count_towards_capacity(
    conn: sqlite3.Connection
) -> None:
    start = NOW.replace(tzinfo=None) + timedelta(days=7)
    stale = _book(conn, plate="ZZ99 ZZZ", starts_at=start, ends_at=start + timedelta(hours=8))
    repo.set_reservation_status(conn, stale.reference, "rejected")

    assessment = assess(conn, _book(conn), now=NOW)

    assert "duplicate_booking" not in _codes(assessment)


@pytest.mark.parametrize("naive", [True, False])
def test_naive_and_aware_timestamps_are_both_accepted(
    conn: sqlite3.Connection, naive: bool
) -> None:
    """Reservation times arrive naive; datetime.now(UTC) is aware. Comparing them must work."""
    now = NOW.replace(tzinfo=None) if naive else NOW

    assess(conn, _book(conn), now=now)  # must not raise
