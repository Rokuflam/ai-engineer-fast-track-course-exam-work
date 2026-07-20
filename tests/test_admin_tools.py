from __future__ import annotations

import pytest

from parking_bot.admin_agent.tools import (
    ADMIN_TOOLS,
    check_site_load,
    explain_approval,
    find_reservations_for_vehicle,
    list_pending_approvals,
    record_admin_decision,
    show_request_history,
    summarise_queue_health,
)
from parking_bot.db import repository as repo
from parking_bot.db.database import session


@pytest.fixture
def escalated(admin_service, reservation):
    """One reservation, escalated and waiting for a decision."""
    return admin_service.escalate(reservation.reference), reservation


# --- reading the queue -------------------------------------------------------------


def test_empty_queue_is_reported_plainly(admin_service) -> None:
    assert "Nothing is waiting" in list_pending_approvals.invoke({})


def test_pending_approvals_lists_the_essentials(escalated) -> None:
    request, reservation = escalated

    output = list_pending_approvals.invoke({})

    assert request.id in output
    assert reservation.reference in output
    assert "Ada Lovelace" in output
    assert "AB12 CDE" in output


def test_explain_approval_returns_the_briefing_and_findings(escalated) -> None:
    request, reservation = escalated

    output = explain_approval.invoke({"request_id": request.id})

    assert request.id in output
    assert reservation.reference in output
    assert "Briefing sent to the manager" in output


def test_explain_approval_accepts_a_lowercase_id(escalated) -> None:
    request, _ = escalated

    assert request.id in explain_approval.invoke({"request_id": request.id.lower()})


def test_explain_approval_handles_an_unknown_id(admin_service) -> None:
    assert "No approval request" in explain_approval.invoke({"request_id": "AR-NOPE22"})


def test_history_shows_the_audit_trail(escalated) -> None:
    request, _ = escalated

    output = show_request_history.invoke({"request_id": request.id})

    assert "[customer_agent] created" in output
    assert "[admin_agent] briefed" in output


def test_history_of_an_unknown_request_is_reported(admin_service) -> None:
    assert "No history" in show_request_history.invoke({"request_id": "AR-NOPE22"})


# --- lookups -----------------------------------------------------------------------


def test_site_load_counts_overlapping_reservations(escalated) -> None:
    _, reservation = escalated

    output = check_site_load.invoke(
        {
            "site": "Riverside",
            "starts_at": reservation.starts_at.isoformat(),
            "ends_at": reservation.ends_at.isoformat(),
        }
    )

    assert "Riverside Open Lot" in output
    assert "against 240 spaces" in output


def test_site_load_rejects_an_unreadable_period(admin_service) -> None:
    output = check_site_load.invoke(
        {"site": "Riverside", "starts_at": "next tuesday", "ends_at": "later"}
    )

    assert "Could not read the period" in output


def test_site_load_rejects_an_unknown_site(admin_service, reservation) -> None:
    output = check_site_load.invoke(
        {
            "site": "Heathrow",
            "starts_at": reservation.starts_at.isoformat(),
            "ends_at": reservation.ends_at.isoformat(),
        }
    )

    assert "Could not identify that site" in output


def test_vehicle_lookup_finds_the_booking(escalated) -> None:
    _, reservation = escalated

    output = find_reservations_for_vehicle.invoke({"plate": "ab12 cde"})

    assert reservation.reference in output
    assert "pending" in output


def test_vehicle_lookup_handles_an_unknown_plate(admin_service) -> None:
    assert "No reservations" in find_reservations_for_vehicle.invoke({"plate": "ZZ99 ZZZ"})


def test_queue_health_counts_by_status(escalated) -> None:
    output = summarise_queue_health.invoke({})

    assert "Pending: 1" in output
    assert "Oldest waiting" in output


def test_queue_health_surfaces_delivery_failures(admin_service, reservation) -> None:
    from parking_bot.db.database import session as db_session
    from parking_bot.escalation import store

    request = admin_service.escalate(reservation.reference)
    with db_session() as conn:
        store.mark_delivery_failed(conn, request.id, "SMTPConnectError")

    output = summarise_queue_health.invoke({})

    assert "Delivery failed for 1" in output
    assert request.id in output


# --- the one write tool ------------------------------------------------------------


def test_recording_an_approval_confirms_the_reservation(escalated) -> None:
    request, reservation = escalated

    output = record_admin_decision.invoke(
        {"request_id": request.id, "decision": "approve", "note": "bay 3B"}
    )

    assert "approved" in output
    with session() as conn:
        assert repo.get_reservation(conn, reservation.reference).status == "confirmed"


def test_recording_a_rejection_rejects_the_reservation(escalated) -> None:
    request, reservation = escalated

    record_admin_decision.invoke({"request_id": request.id, "decision": "rejected"})

    with session() as conn:
        assert repo.get_reservation(conn, reservation.reference).status == "rejected"


@pytest.mark.parametrize("word", ["approve", "approved", "yes", "reject", "rejected", "no"])
def test_common_decision_words_are_understood(escalated, word: str) -> None:
    request, _ = escalated

    assert "not a decision" not in record_admin_decision.invoke(
        {"request_id": request.id, "decision": word}
    )


def test_an_ambiguous_decision_word_is_refused(escalated) -> None:
    """The tool must not guess when the manager was vague."""
    request, _ = escalated

    output = record_admin_decision.invoke({"request_id": request.id, "decision": "maybe"})

    assert "not a decision I can record" in output


def test_a_closed_request_cannot_be_decided_again(escalated) -> None:
    request, _ = escalated
    record_admin_decision.invoke({"request_id": request.id, "decision": "approved"})

    output = record_admin_decision.invoke({"request_id": request.id, "decision": "rejected"})

    assert "already approved" in output


def test_deciding_an_unknown_request_is_reported(admin_service) -> None:
    output = record_admin_decision.invoke({"request_id": "AR-NOPE22", "decision": "approved"})

    assert "No approval request" in output


def test_exactly_one_tool_can_change_anything() -> None:
    """The write surface is deliberately a single tool; a second would need justifying."""
    write_tools = [tool for tool in ADMIN_TOOLS if "record" in tool.name]

    assert [tool.name for tool in write_tools] == ["record_admin_decision"]


def test_every_admin_tool_documents_when_to_use_it() -> None:
    for tool in ADMIN_TOOLS:
        assert tool.description and len(tool.description) > 40, tool.name
