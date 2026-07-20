from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta

import pytest

from parking_bot.db import repository as repo
from parking_bot.db.models import ReservationRequest
from parking_bot.escalation import store
from parking_bot.escalation.models import AdminDecision

START = datetime(2026, 8, 14, 9, 0)


@pytest.fixture
def booking(conn: sqlite3.Connection):
    return repo.create_reservation(
        conn,
        ReservationRequest(
            lot_code="RIVERSIDE",
            first_name="Ada",
            last_name="Lovelace",
            plate="AB12 CDE",
            starts_at=START,
            ends_at=START + timedelta(hours=8),
        ),
    )


def _create(conn: sqlite3.Connection, reference: str, **overrides):
    payload = {
        "reservation_reference": reference,
        "channel": "inbox",
        "briefing": "Recommend approving.",
        "recommendation": "approve",
        "risk_notes": [],
    }
    payload.update(overrides)
    return store.create_request(conn, **payload)


def test_create_request_starts_pending(conn: sqlite3.Connection, booking) -> None:
    request = _create(conn, booking.reference)

    assert request.status == "pending"
    assert request.is_open
    assert request.id.startswith("AR-")
    assert not request.was_delivered


def test_risk_notes_round_trip(conn: sqlite3.Connection, booking) -> None:
    request = _create(conn, booking.reference, risk_notes=["site nearly full", "long stay"])

    assert store.get_request(conn, request.id).risk_notes == ["site nearly full", "long stay"]


def test_only_one_open_request_per_reservation(conn: sqlite3.Connection, booking) -> None:
    """A resubmitted booking must not notify the administrator twice."""
    _create(conn, booking.reference)

    with pytest.raises(store.DuplicateEscalationError, match="already has an open"):
        _create(conn, booking.reference)


def test_a_second_request_is_allowed_once_the_first_closes(
    conn: sqlite3.Connection, booking
) -> None:
    first = _create(conn, booking.reference)
    store.record_decision(
        conn, first.id, AdminDecision(decision="rejected"), decided_by="tester"
    )

    second = _create(conn, booking.reference)

    assert second.id != first.id


def test_delivery_success_is_recorded(conn: sqlite3.Connection, booking) -> None:
    request = _create(conn, booking.reference)

    store.mark_delivered(conn, request.id)

    assert store.get_request(conn, request.id).was_delivered


def test_delivery_failure_leaves_the_request_open(conn: sqlite3.Connection, booking) -> None:
    """A mail server being down is not a decision."""
    request = _create(conn, booking.reference)

    store.mark_delivery_failed(conn, request.id, "SMTPConnectError: refused")

    reloaded = store.get_request(conn, request.id)
    assert reloaded.is_open
    assert not reloaded.was_delivered
    assert "SMTPConnectError" in reloaded.delivery_error


def test_record_decision_closes_the_request(conn: sqlite3.Connection, booking) -> None:
    request = _create(conn, booking.reference)

    decided = store.record_decision(
        conn,
        request.id,
        AdminDecision(decision="approved", note="bay 3B"),
        decided_by="Dana",
        raw_reply="yes fine, bay 3B",
    )

    assert decided.status == "approved"
    assert decided.decided_by == "Dana"
    assert decided.decision_note == "bay 3B"
    assert decided.raw_reply == "yes fine, bay 3B"
    assert decided.decided_at is not None


def test_a_request_cannot_be_decided_twice(conn: sqlite3.Connection, booking) -> None:
    """A resent email or a double-clicked button must not overwrite the first decision."""
    request = _create(conn, booking.reference)
    store.record_decision(conn, request.id, AdminDecision(decision="approved"), decided_by="a")

    with pytest.raises(ValueError, match="already approved"):
        store.record_decision(
            conn, request.id, AdminDecision(decision="rejected"), decided_by="b"
        )


def test_an_unclear_decision_cannot_be_recorded(conn: sqlite3.Connection, booking) -> None:
    request = _create(conn, booking.reference)

    with pytest.raises(ValueError, match="unclear"):
        store.record_decision(
            conn, request.id, AdminDecision(decision="unclear"), decided_by="a"
        )


def test_deciding_an_unknown_request_raises(conn: sqlite3.Connection) -> None:
    with pytest.raises(LookupError):
        store.record_decision(
            conn, "AR-NOPE22", AdminDecision(decision="approved"), decided_by="a"
        )


def test_expire_stale_closes_only_overdue_requests(conn: sqlite3.Connection, booking) -> None:
    fresh = _create(conn, booking.reference, ttl_hours=24)

    expired = store.expire_stale(conn, now=datetime.now(UTC) + timedelta(hours=1))
    assert expired == []

    expired = store.expire_stale(conn, now=datetime.now(UTC) + timedelta(hours=48))
    assert expired == [fresh.id]
    assert store.get_request(conn, fresh.id).status == "expired"


def test_list_requests_filters_by_status(conn: sqlite3.Connection, booking) -> None:
    request = _create(conn, booking.reference)
    store.record_decision(conn, request.id, AdminDecision(decision="approved"), decided_by="a")

    assert len(store.list_requests(conn, status="pending")) == 0
    assert len(store.list_requests(conn, status="approved")) == 1


def test_events_form_an_ordered_audit_trail(conn: sqlite3.Connection, booking) -> None:
    request = _create(conn, booking.reference)

    store.log_event(conn, request.id, actor="customer_agent", kind="created")
    store.log_event(conn, request.id, actor="admin_agent", kind="briefed", detail="approve")
    store.log_event(conn, request.id, actor="administrator", kind="decided")

    events = store.list_events(conn, request.id)
    assert [event.kind for event in events] == ["created", "briefed", "decided"]
    assert events[1].detail == "approve"


def test_customer_notifications_queue_and_drain(conn: sqlite3.Connection, booking) -> None:
    store.queue_customer_notification(conn, booking.reference, "Confirmed.")

    waiting = store.list_customer_notifications(conn, booking.reference, undelivered_only=True)
    assert [n.message for n in waiting] == ["Confirmed."]

    store.mark_notification_delivered(conn, waiting[0].id)

    assert store.list_customer_notifications(
        conn, booking.reference, undelivered_only=True
    ) == []
    assert len(store.list_customer_notifications(conn, booking.reference)) == 1


def test_request_ids_are_unique(conn: sqlite3.Connection) -> None:
    assert len({store.generate_request_id() for _ in range(200)}) == 200
