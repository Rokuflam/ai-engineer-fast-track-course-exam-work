from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage

from parking_bot.orchestration.state import (
    TERMINAL_STAGES,
    PipelineState,
    initial_state,
    summarise,
)


def test_initial_state_starts_conversing() -> None:
    state = initial_state(HumanMessage(content="hello"))

    assert state["stage"] == "conversing"
    assert state["errors"] == []
    assert len(state["messages"]) == 1


def test_initial_state_accepts_a_bare_string() -> None:
    state = initial_state("hello")  # type: ignore[arg-type]

    assert isinstance(state["messages"][0], HumanMessage)


def test_summarise_reports_every_stage_field() -> None:
    summary = summarise(
        PipelineState(
            stage="complete",
            reply="done",
            reservation_reference="PK-ABC234",
            approval_request_id="AR-ABC234",
            recommendation="approve",
            risk_notes=["nearly full"],
            decision="approved",
            decision_note="bay 3B",
            ledger_written=True,
            ledger_line="Ada | AB12 CDE | x | y",
        )
    )

    assert summary["stage"] == "complete"
    assert summary["reservation_reference"] == "PK-ABC234"
    assert summary["decision"] == "approved"
    assert summary["ledger_written"] is True
    assert summary["risk_notes"] == ["nearly full"]


def test_summarise_omits_the_transcript() -> None:
    """The messages would dominate every status payload and are available elsewhere."""
    summary = summarise(
        PipelineState(messages=[HumanMessage(content="a"), AIMessage(content="b")])
    )

    assert "messages" not in summary


def test_summarise_of_an_empty_state_has_safe_defaults() -> None:
    summary = summarise(PipelineState())

    assert summary["stage"] == "conversing"
    assert summary["reply"] == ""
    assert summary["risk_notes"] == []
    assert summary["ledger_written"] is False


def test_summarise_copies_its_lists() -> None:
    """A caller mutating the summary must not reach back into the checkpointed state."""
    notes = ["one"]
    summary = summarise(PipelineState(risk_notes=notes))

    summary["risk_notes"].append("two")

    assert notes == ["one"]


def test_terminal_stages_are_the_ones_that_stop_the_pipeline() -> None:
    assert frozenset({"complete", "failed"}) == TERMINAL_STAGES
