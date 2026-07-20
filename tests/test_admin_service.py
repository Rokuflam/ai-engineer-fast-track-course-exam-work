"""The seam between the two agents, end to end."""

from __future__ import annotations

import pytest

from parking_bot.admin_agent.service import AdminService, EscalationError
from parking_bot.db import repository as repo
from parking_bot.db.database import session
from parking_bot.escalation import store
from parking_bot.escalation.channels.base import DeliveryResult
from parking_bot.escalation.models import AdminDecision


class BrokenChannel:
    """A channel that always fails, for testing the degraded path."""

    name = "broken"

    def send(self, message):
        return DeliveryResult.failed("SMTPConnectError: connection refused")

    def poll(self):
        return []


# --- escalation --------------------------------------------------------------------


def test_escalate_creates_and_delivers_a_request(admin_service, reservation, inbox) -> None:
    request = admin_service.escalate(reservation.reference)

    assert request.status == "pending"
    assert request.was_delivered
    assert inbox.last_message().request_id == request.id
    assert reservation.reference in inbox.last_message().reservation_reference


def test_the_briefing_reaches_the_channel(admin_service, reservation, inbox) -> None:
    admin_service.escalate(reservation.reference)

    body = inbox.last_message().body
    assert reservation.reference in body
    assert "Ada Lovelace" in body


def test_escalation_is_idempotent(admin_service, reservation, inbox) -> None:
    """A retried submission must not notify the administrator twice."""
    first = admin_service.escalate(reservation.reference)
    second = admin_service.escalate(reservation.reference)

    assert first.id == second.id
    assert len(inbox.sent) == 1


def test_escalating_an_unknown_reservation_raises(admin_service) -> None:
    with pytest.raises(EscalationError, match="no reservation"):
        admin_service.escalate("PK-NOPE00")


def test_an_already_decided_reservation_cannot_be_escalated(
    admin_service, reservation
) -> None:
    with session() as conn:
        repo.set_reservation_status(conn, reservation.reference, "confirmed")

    with pytest.raises(EscalationError, match="not pending"):
        admin_service.escalate(reservation.reference)


def test_delivery_failure_still_leaves_an_actionable_request(
    seeded_file_db, reservation
) -> None:
    """A mail server being down must not lose the booking."""
    from tests.conftest import TemplateOnlyAgent

    service = AdminService(agent=TemplateOnlyAgent(), channel=BrokenChannel())

    request = service.escalate(reservation.reference)

    assert request.status == "pending"
    assert not request.was_delivered
    assert "connection refused" in request.delivery_error
    assert [item.request.id for item in service.pending()] == [request.id]


def test_escalation_writes_an_audit_trail(admin_service, reservation) -> None:
    request = admin_service.escalate(reservation.reference)

    kinds = [event.kind for event in admin_service.history(request.id)]
    actors = {event.actor for event in admin_service.history(request.id)}

    assert kinds == ["created", "briefed", "sent"]
    assert actors == {"customer_agent", "admin_agent", "system"}


def test_the_recommendation_comes_from_the_risk_assessment(
    admin_service, reservation
) -> None:
    request = admin_service.escalate(reservation.reference)

    assert request.recommendation == "approve"
    assert request.risk_notes == []


# --- the queue ---------------------------------------------------------------------


def test_pending_lists_the_open_requests(admin_service, reservation) -> None:
    admin_service.escalate(reservation.reference)

    pending = admin_service.pending()

    assert len(pending) == 1
    assert pending[0].customer == "Ada Lovelace"
    assert pending[0].site_name == "Riverside Open Lot"


def test_get_returns_none_for_an_unknown_request(admin_service) -> None:
    assert admin_service.get("AR-NOPE22") is None


# --- decisions ---------------------------------------------------------------------


def test_approval_confirms_the_reservation(admin_service, reservation) -> None:
    request = admin_service.escalate(reservation.reference)

    resolution = admin_service.resolve(
        request.id, AdminDecision(decision="approved", note="bay 3B"), decided_by="Dana"
    )

    assert resolution.applied
    assert resolution.reservation_status == "confirmed"
    with session() as conn:
        assert repo.get_reservation(conn, reservation.reference).status == "confirmed"


def test_rejection_rejects_the_reservation(admin_service, reservation) -> None:
    request = admin_service.escalate(reservation.reference)

    resolution = admin_service.resolve(
        request.id, AdminDecision(decision="rejected", note="site closed"), decided_by="Dana"
    )

    assert resolution.reservation_status == "rejected"
    with session() as conn:
        stored = repo.get_reservation(conn, reservation.reference)
    assert stored.status == "rejected"
    assert stored.decision_note == "site closed"


def test_a_decision_queues_a_message_for_the_customer(admin_service, reservation) -> None:
    request = admin_service.escalate(reservation.reference)

    resolution = admin_service.resolve(
        request.id, AdminDecision(decision="approved"), decided_by="Dana"
    )

    assert reservation.reference in resolution.customer_message
    assert admin_service.customer_updates(reservation.reference) == [
        resolution.customer_message
    ]


def test_customer_updates_are_delivered_only_once(admin_service, reservation) -> None:
    request = admin_service.escalate(reservation.reference)
    admin_service.resolve(request.id, AdminDecision(decision="approved"), decided_by="Dana")

    assert len(admin_service.customer_updates(reservation.reference)) == 1
    assert admin_service.customer_updates(reservation.reference) == []


def test_an_unclear_decision_changes_nothing(admin_service, reservation) -> None:
    request = admin_service.escalate(reservation.reference)

    resolution = admin_service.resolve(
        request.id, AdminDecision(decision="unclear", note="asked a question")
    )

    assert not resolution.applied
    assert admin_service.get(request.id).request.is_open
    with session() as conn:
        assert repo.get_reservation(conn, reservation.reference).status == "pending"


def test_an_unclear_decision_is_still_recorded_in_the_trail(
    admin_service, reservation
) -> None:
    request = admin_service.escalate(reservation.reference)
    admin_service.resolve(request.id, AdminDecision(decision="unclear", note="?"))

    assert "reply_unclear" in [e.kind for e in admin_service.history(request.id)]


def test_a_request_cannot_be_decided_twice(admin_service, reservation) -> None:
    request = admin_service.escalate(reservation.reference)
    admin_service.resolve(request.id, AdminDecision(decision="approved"), decided_by="Dana")

    with pytest.raises(ValueError, match="already approved"):
        admin_service.resolve(
            request.id, AdminDecision(decision="rejected"), decided_by="Marek"
        )


# --- replies -----------------------------------------------------------------------


def test_a_plain_approval_reply_is_applied(admin_service, reservation) -> None:
    request = admin_service.escalate(reservation.reference)

    resolution = admin_service.handle_reply(request.id, "APPROVE")

    assert resolution.applied
    assert resolution.reservation_status == "confirmed"


def test_an_unreadable_reply_leaves_the_request_open(admin_service, reservation) -> None:
    request = admin_service.escalate(reservation.reference)

    resolution = admin_service.handle_reply(request.id, "what is the height limit there?")

    assert not resolution.applied
    assert admin_service.get(request.id).request.is_open


def test_every_reply_is_recorded_even_when_unreadable(admin_service, reservation) -> None:
    request = admin_service.escalate(reservation.reference)
    admin_service.handle_reply(request.id, "what is the height limit?")

    kinds = [event.kind for event in admin_service.history(request.id)]
    assert "reply_received" in kinds


def test_replying_to_a_closed_request_is_refused(admin_service, reservation) -> None:
    request = admin_service.escalate(reservation.reference)
    admin_service.resolve(request.id, AdminDecision(decision="approved"), decided_by="Dana")

    resolution = admin_service.handle_reply(request.id, "actually, reject it")

    assert not resolution.applied
    assert "already approved" in resolution.decision.note


def test_replying_to_an_unknown_request_raises(admin_service) -> None:
    with pytest.raises(EscalationError):
        admin_service.handle_reply("AR-NOPE22", "approve")


def test_poll_channel_drains_and_applies_replies(admin_service, reservation, inbox) -> None:
    request = admin_service.escalate(reservation.reference)
    inbox.push_reply(request.id, "APPROVE")

    resolutions = admin_service.poll_channel()

    assert len(resolutions) == 1
    assert resolutions[0].reservation_status == "confirmed"


def test_poll_channel_ignores_replies_that_name_no_request(
    admin_service, reservation, inbox
) -> None:
    admin_service.escalate(reservation.reference)
    inbox.push_reply(None, "yes ok")  # type: ignore[arg-type]

    assert admin_service.poll_channel() == []


# --- expiry ------------------------------------------------------------------------


def test_stale_requests_are_expired_when_the_queue_is_read(
    admin_service, reservation
) -> None:
    request = admin_service.escalate(reservation.reference)

    with session() as conn:
        conn.execute(
            "UPDATE approval_requests SET expires_at = '2020-01-01T00:00:00+00:00' WHERE id = ?",
            (request.id,),
        )

    assert admin_service.pending() == []
    with session() as conn:
        assert store.get_request(conn, request.id).status == "expired"
