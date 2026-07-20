"""The pipeline's nodes, called directly.

Nodes are plain functions taking their collaborators as arguments, so each can be exercised
without a graph, a checkpointer or a thread. The graph's wiring is tested separately.
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from parking_bot.agent.service import ChatReply, ToolInvocation
from parking_bot.orchestration.nodes import (
    converse_node,
    escalate_node,
    read_resume,
    record_node,
    reference_from_reply,
)
from parking_bot.orchestration.state import PipelineState


def _state(**overrides) -> PipelineState:
    state = PipelineState(messages=[HumanMessage(content="hello")], stage="conversing", errors=[])
    state.update(overrides)  # type: ignore[typeddict-item]
    return state


class _Chat:
    def __init__(self, reply: ChatReply | None = None, error: Exception | None = None) -> None:
        self._reply = reply or ChatReply(reply="ok", thread_id="t", latency_ms=1.0)
        self._error = error
        self.threads: list[str | None] = []

    def chat(self, message: str, thread_id: str | None = None) -> ChatReply:
        self.threads.append(thread_id)
        if self._error:
            raise self._error
        return self._reply


# --- converse ------------------------------------------------------------------------


def test_converse_returns_the_reply_and_stays_conversing() -> None:
    update = converse_node(_state(), None, _Chat())

    assert update["reply"] == "ok"
    assert update["stage"] == "conversing"
    assert isinstance(update["messages"][0], AIMessage)


def test_converse_passes_the_thread_id_from_the_config() -> None:
    """The customer agent keeps its own history, and it has to stay in step with ours."""
    chat = _Chat()

    converse_node(_state(), {"configurable": {"thread_id": "T7"}}, chat)

    assert chat.threads == ["T7"]


def test_converse_with_no_messages_does_nothing() -> None:
    update = converse_node(PipelineState(messages=[]), None, _Chat())

    assert update["stage"] == "conversing"
    assert update["reply"] == ""


def test_converse_records_a_reservation_it_finds_in_the_tool_trace() -> None:
    reply = ChatReply(
        reply="Submitted.",
        thread_id="t",
        latency_ms=1.0,
        tools_used=[
            ToolInvocation("submit_reservation", {}, "Reservation PK-ABC234 submitted for Ada.")
        ],
    )

    update = converse_node(_state(), None, _Chat(reply))

    assert update["reservation_reference"] == "PK-ABC234"


def test_converse_ignores_a_reference_that_was_only_mentioned() -> None:
    """The reference is read from the tool result, not the model's prose."""
    reply = ChatReply(
        reply="Your booking PK-ZZZ999 is confirmed.",  # the model making things up
        thread_id="t",
        latency_ms=1.0,
    )

    assert "reservation_reference" not in converse_node(_state(), None, _Chat(reply))


def test_a_model_outage_fails_the_stage_rather_than_raising() -> None:
    """A pipeline that dies mid-turn leaves a booking in an indeterminate state."""
    update = converse_node(_state(), None, _Chat(error=RuntimeError("model down")))

    assert update["stage"] == "failed"
    assert "0800 555 0142" in update["reply"]
    assert any("converse" in error for error in update["errors"])


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ("Reservation PK-ABC234 submitted.", "PK-ABC234"),
        ("Reservation PK-ABC234 submitted for Ada Lovelace", "PK-ABC234"),
        ("Could not identify that site: no match", None),
    ],
)
def test_reference_extraction(result: str, expected: str | None) -> None:
    reply = ChatReply(
        reply="",
        thread_id="t",
        latency_ms=1.0,
        tools_used=[ToolInvocation("submit_reservation", {}, result)],
    )

    assert reference_from_reply(reply) == expected


def test_reference_extraction_ignores_other_tools() -> None:
    reply = ChatReply(
        reply="",
        thread_id="t",
        latency_ms=1.0,
        tools_used=[ToolInvocation("get_site_prices", {}, "PK-ABC234 is not a price")],
    )

    assert reference_from_reply(reply) is None


# --- escalate ------------------------------------------------------------------------


def test_escalate_records_the_request_on_the_state(admin_service, reservation) -> None:
    update = escalate_node(
        _state(reservation_reference=reservation.reference), None, admin_service
    )

    assert update["stage"] == "escalated"
    assert update["approval_request_id"].startswith("AR-")
    assert update["recommendation"] in ("approve", "review", "reject")


def test_escalate_without_a_reservation_is_a_no_op(admin_service) -> None:
    assert escalate_node(_state(), None, admin_service)["stage"] == "conversing"


def test_escalate_is_idempotent(admin_service, reservation) -> None:
    """`submit_reservation` escalates too, so this usually finds the request already open."""
    first = admin_service.escalate(reservation.reference)

    update = escalate_node(
        _state(reservation_reference=reservation.reference), None, admin_service
    )

    assert update["approval_request_id"] == first.id


def test_a_failing_escalation_does_not_raise(admin_service) -> None:
    class Broken:
        def escalate(self, reference, **kwargs):
            raise RuntimeError("queue down")

    update = escalate_node(_state(reservation_reference="PK-ABC234"), None, Broken())

    assert update["stage"] == "failed"
    assert any("escalate" in error for error in update["errors"])


# --- resume parsing --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ("approved", "approved"),
        ("approve", "approved"),
        ("YES", "approved"),
        ("rejected", "rejected"),
        ("reject", "rejected"),
        ("no", "rejected"),
        ({"decision": "approved"}, "approved"),
        ({"decision": "reject"}, "rejected"),
    ],
)
def test_resume_values_are_understood(payload, expected: str) -> None:
    assert read_resume(payload)[0] == expected


@pytest.mark.parametrize("payload", ["maybe", "", {"decision": "perhaps"}, {}, None, 42])
def test_an_unreadable_resume_is_refused(payload) -> None:
    """Guessing means either confirming a refused booking or refusing an approved one."""
    assert read_resume(payload)[0] is None


def test_a_resume_carries_the_note_and_the_author() -> None:
    decision, note, by = read_resume(
        {"decision": "approved", "note": "bay 3B", "decided_by": "Dana"}
    )

    assert (decision, note, by) == ("approved", "bay 3B", "Dana")


# --- record ----------------------------------------------------------------------------


def test_record_applies_the_decision_and_writes_the_ledger(
    admin_service, reservation, ledger_store
) -> None:
    request = admin_service.escalate(reservation.reference)

    update = record_node(
        _state(
            approval_request_id=request.id,
            decision="approved",
            decision_note="bay 3B",
            decided_by="Dana",
        ),
        None,
        admin_service,
    )

    assert update["stage"] == "complete"
    assert update["ledger_written"] is True
    assert len(ledger_store.read()) == 1


def test_record_of_a_rejection_writes_nothing(
    admin_service, reservation, ledger_store
) -> None:
    request = admin_service.escalate(reservation.reference)

    update = record_node(
        _state(approval_request_id=request.id, decision="rejected"), None, admin_service
    )

    assert update["stage"] == "complete"
    assert ledger_store.read() == []


def test_record_without_a_decision_fails(admin_service) -> None:
    update = record_node(_state(approval_request_id="AR-ABC234"), None, admin_service)

    assert update["stage"] == "failed"


def test_recording_an_already_decided_request_is_completion_not_failure(
    admin_service, reservation
) -> None:
    """A double resume, or the admin panel got there first. The wanted outcome is already true."""
    from parking_bot.escalation.models import AdminDecision

    request = admin_service.escalate(reservation.reference)
    admin_service.resolve(request.id, AdminDecision(decision="approved"), decided_by="panel")

    update = record_node(
        _state(approval_request_id=request.id, decision="approved"), None, admin_service
    )

    assert update["stage"] == "complete"
    assert any("already" in error for error in update["errors"])
