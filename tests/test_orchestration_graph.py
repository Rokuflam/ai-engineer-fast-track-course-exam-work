"""The unified pipeline, end to end.

These are the integration tests the brief asks for: one workflow spanning the RAG chatbot, the
human-in-the-loop approval and the MCP recording, driven through the graph rather than through
each component in turn.
"""

from __future__ import annotations

import threading

import pytest

from parking_bot.db import repository as repo
from parking_bot.db.database import session
from parking_bot.orchestration.service import PipelineError, PipelineService
from parking_bot.orchestration.state import TERMINAL_STAGES

# --- the conversational path ----------------------------------------------------------


def test_a_question_answers_without_escalating(pipeline_service: PipelineService) -> None:
    result = pipeline_service.chat("what time do you open?", thread_id="T1")

    assert result.stage == "conversing"
    assert not result.awaiting_approval
    assert "24 hours" in result.reply
    assert result.state["reservation_reference"] is None


def test_a_question_leaves_nothing_pending(pipeline_service: PipelineService) -> None:
    pipeline_service.chat("what time do you open?", thread_id="T1")

    assert not pipeline_service.is_awaiting_approval("T1")


# --- the full three-stage path ---------------------------------------------------------


def test_a_booking_pauses_the_pipeline_for_approval(
    pipeline_service: PipelineService,
) -> None:
    result = pipeline_service.chat("I'd like to book a space", thread_id="T2")

    assert result.awaiting_approval
    assert result.stage == "awaiting_approval"
    payload = result.interrupt_payload
    assert payload["reservation_reference"].startswith("PK-")
    assert payload["approval_request_id"].startswith("AR-")
    assert payload["recommendation"] in ("approve", "review", "reject")


def test_the_pause_survives_as_queryable_state(pipeline_service: PipelineService) -> None:
    """The interrupt is checkpointed, so the pause is a fact about the thread, not a variable."""
    pipeline_service.chat("book me a space", thread_id="T3")

    state = pipeline_service.state("T3")

    assert state["stage"] == "awaiting_approval"
    assert state["awaiting_approval"] is True
    assert "await_decision" in state["next_nodes"]


def test_approving_completes_the_pipeline_and_writes_the_ledger(
    pipeline_service: PipelineService, ledger_store
) -> None:
    pipeline_service.chat("book me a space", thread_id="T4")

    result = pipeline_service.decide("T4", "approved", note="bay 3B", decided_by="Dana")

    assert result.stage == "complete"
    assert result.is_terminal
    assert result.state["ledger_written"] is True

    lines = ledger_store.read()
    assert len(lines) == 1
    assert lines[0].count(" | ") == 3
    assert lines[0].startswith("Ada Lovelace | AB12 CDE | ")


def test_approving_confirms_the_reservation(pipeline_service: PipelineService) -> None:
    turn = pipeline_service.chat("book me a space", thread_id="T5")
    reference = turn.interrupt_payload["reservation_reference"]

    pipeline_service.decide("T5", "approved")

    with session() as conn:
        assert repo.get_reservation(conn, reference).status == "confirmed"


def test_approving_tells_the_customer(pipeline_service: PipelineService) -> None:
    pipeline_service.chat("book me a space", thread_id="T6")

    result = pipeline_service.decide("T6", "approved", note="bay 3B")

    assert "confirmed" in result.reply
    assert "bay 3B" in result.reply


def test_rejecting_completes_without_writing_the_ledger(
    pipeline_service: PipelineService, ledger_store
) -> None:
    turn = pipeline_service.chat("book me a space", thread_id="T7")
    reference = turn.interrupt_payload["reservation_reference"]

    result = pipeline_service.decide("T7", "rejected", note="site closed")

    assert result.stage == "complete"
    assert result.state["ledger_written"] is False
    assert ledger_store.read() == []
    with session() as conn:
        assert repo.get_reservation(conn, reference).status == "rejected"


def test_the_three_stages_are_all_visible_in_one_thread(
    pipeline_service: PipelineService, admin_service
) -> None:
    """Conversation, approval and recording, on one workflow, in order."""
    turn = pipeline_service.chat("book me a space", thread_id="T8")
    request_id = turn.interrupt_payload["approval_request_id"]

    pipeline_service.decide("T8", "approved")

    kinds = [event.kind for event in admin_service.history(request_id)]
    assert "created" in kinds  # stage 1 handed off
    assert "decided" in kinds  # stage 2 resolved
    assert "ledger_written" in kinds  # stage 3 recorded


# --- guarding the resume ----------------------------------------------------------------


def test_deciding_a_thread_that_is_not_paused_is_refused(
    pipeline_service: PipelineService,
) -> None:
    pipeline_service.chat("what time do you open?", thread_id="T9")

    with pytest.raises(PipelineError, match="not waiting"):
        pipeline_service.decide("T9", "approved")


def test_deciding_an_unknown_thread_is_refused(pipeline_service: PipelineService) -> None:
    with pytest.raises(PipelineError):
        pipeline_service.decide("no-such-thread", "approved")


def test_a_thread_cannot_be_decided_twice(pipeline_service: PipelineService) -> None:
    pipeline_service.chat("book me a space", thread_id="T10")
    pipeline_service.decide("T10", "approved")

    with pytest.raises(PipelineError):
        pipeline_service.decide("T10", "rejected")


def test_state_of_an_unknown_thread_says_so(pipeline_service: PipelineService) -> None:
    assert pipeline_service.state("nope")["stage"] == "unknown"


# --- isolation ---------------------------------------------------------------------------


def test_threads_do_not_interfere(pipeline_service: PipelineService, ledger_store) -> None:
    pipeline_service.chat("book me a space", thread_id="A")
    pipeline_service.chat("book me a space", thread_id="B")

    pipeline_service.decide("A", "approved")

    assert pipeline_service.state("A")["stage"] == "complete"
    assert pipeline_service.state("B")["stage"] == "awaiting_approval"
    assert len(ledger_store.read()) == 1


def test_pending_threads_filters_to_those_awaiting_approval(
    pipeline_service: PipelineService,
) -> None:
    pipeline_service.chat("what time do you open?", thread_id="quiet")
    pipeline_service.chat("book me a space", thread_id="waiting")

    pending = pipeline_service.pending_threads(["quiet", "waiting", "unknown"])

    assert [state["thread_id"] for state in pending] == ["waiting"]


def test_concurrent_threads_each_complete(pipeline_service: PipelineService, ledger_store) -> None:
    """The bug the load test found: a shared lazy graph must not be built more than once."""
    errors: list[Exception] = []

    def run(index: int) -> None:
        try:
            thread = f"C{index}"
            result = pipeline_service.chat("book me a space", thread_id=thread)
            assert result.awaiting_approval, f"{thread} did not pause"
            pipeline_service.decide(thread, "approved")
        except Exception as exc:  # noqa: BLE001 - reported after the join
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(index,)) for index in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors, [str(error) for error in errors]
    assert len(ledger_store.read()) == 8


# --- the graph itself ----------------------------------------------------------------------


def test_the_graph_exposes_every_stage() -> None:
    from parking_bot.orchestration.graph import build_pipeline

    nodes = set(build_pipeline().get_graph().nodes)

    assert {"converse", "escalate", "await_decision", "record"} <= nodes


def test_the_graph_renders_as_mermaid() -> None:
    from parking_bot.orchestration.graph import render_mermaid

    diagram = render_mermaid()

    assert "converse" in diagram
    assert "await_decision" in diagram


def test_terminal_stages_are_what_the_service_reports() -> None:
    assert {"complete", "failed"} == TERMINAL_STAGES
