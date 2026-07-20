"""State carried through the end-to-end pipeline.

One state object spans all three stages -- conversation, approval, recording -- because the
whole point of the orchestration is that they are one workflow rather than three systems that
happen to share a database.

Fields are deliberately flat and JSON-serialisable. LangGraph checkpoints this to storage
between the interrupt and the resume, which may be minutes or hours later and may be a
different process; anything holding a live object (a connection, a client, a model) could not
survive that round trip.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

#: Where the pipeline is. Exposed to callers so a UI can render the right thing.
PipelineStage = Literal[
    "conversing",  # talking to the customer, nothing pending
    "escalated",  # an approval request exists and has been sent
    "awaiting_approval",  # paused on the interrupt, waiting for a human
    "recording",  # decision taken, writing to the ledger
    "complete",  # the reservation reached a terminal state
    "failed",  # something went wrong that the pipeline could not absorb
]

TERMINAL_STAGES: frozenset[str] = frozenset({"complete", "failed"})


class PipelineState(TypedDict, total=False):
    """The end-to-end workflow state."""

    # --- conversation ---
    messages: Annotated[list[BaseMessage], add_messages]
    reply: str
    tools_used: list[str]
    pii_redactions: list[str]
    injection_flagged: bool

    # --- reservation being carried through ---
    reservation_reference: str | None
    approval_request_id: str | None
    briefing: str
    recommendation: str
    risk_notes: list[str]

    # --- decision ---
    decision: str | None  # approved | rejected
    decision_note: str
    decided_by: str

    # --- recording ---
    ledger_line: str
    ledger_written: bool
    ledger_detail: str

    # --- bookkeeping ---
    stage: PipelineStage
    errors: list[str]


def initial_state(message: BaseMessage) -> PipelineState:
    from langchain_core.messages import HumanMessage

    return PipelineState(
        messages=[message if isinstance(message, BaseMessage) else HumanMessage(content=message)],
        stage="conversing",
        errors=[],
    )


def summarise(state: PipelineState) -> dict[str, Any]:
    """A caller-facing view of the state.

    Deliberately excludes ``messages``: the transcript is large, is available through the
    conversation API, and would dominate every status payload.
    """
    return {
        "stage": state.get("stage", "conversing"),
        "reply": state.get("reply", ""),
        "reservation_reference": state.get("reservation_reference"),
        "approval_request_id": state.get("approval_request_id"),
        "recommendation": state.get("recommendation", ""),
        "risk_notes": list(state.get("risk_notes") or []),
        "decision": state.get("decision"),
        "decision_note": state.get("decision_note", ""),
        "ledger_written": bool(state.get("ledger_written")),
        "ledger_line": state.get("ledger_line", ""),
        "tools_used": list(state.get("tools_used") or []),
        "pii_redactions": list(state.get("pii_redactions") or []),
        "injection_flagged": bool(state.get("injection_flagged")),
        "errors": list(state.get("errors") or []),
    }
