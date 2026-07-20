"""The pipeline's nodes.

Each is a thin adapter: it calls the component that already does the work and folds the result
into the shared state. Nothing here re-implements conversation, approval or file writing --
that would give the system two versions of each behaviour to keep in step, and the graph would
become the place bugs hide rather than the place the flow is visible.

Nodes take their collaborators as explicit arguments and are bound into closures by
:mod:`parking_bot.orchestration.graph`. That keeps them ordinary functions -- callable, and
therefore testable, without a graph, a checkpointer or a thread.

Nodes catch their own failures and record them in ``errors`` rather than raising. A pipeline
that dies halfway leaves a reservation in an indeterminate state; one that records a failure
and moves to a terminal stage can be inspected, retried and reasoned about.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from parking_bot.orchestration.state import PipelineState

logger = logging.getLogger(__name__)

#: What the interrupt hands to whoever is going to make the decision.
APPROVAL_PROMPT = "A reservation needs an approve/reject decision."


def _thread_id(config: RunnableConfig | None) -> str | None:
    """The conversation thread, so the customer agent keeps its own history in step."""
    if not config:
        return None
    return (config.get("configurable") or {}).get("thread_id")


def _with_error(state: PipelineState, message: str) -> list[str]:
    return [*(state.get("errors") or []), message]


# --- stage 1: conversation -----------------------------------------------------------


def converse_node(
    state: PipelineState, config: RunnableConfig | None, chat_service
) -> dict[str, Any]:
    """Talk to the customer through the RAG agent.

    Delegates to the existing customer agent so that retrieval, guard rails and the
    reservation tools behave identically whether the agent is driven through this pipeline or
    on its own.
    """
    messages = state.get("messages") or []
    if not messages:
        return {"stage": "conversing", "reply": ""}

    latest = messages[-1]
    text = latest.content if isinstance(latest.content, str) else str(latest.content)

    try:
        reply = chat_service.chat(text, thread_id=_thread_id(config))
    except Exception as exc:  # noqa: BLE001 - a model outage must not kill the pipeline
        logger.warning("conversation failed: %s", exc)
        return {
            "stage": "failed",
            "reply": (
                "I'm having trouble reaching my systems right now. Please try again shortly, "
                "or call the support desk on 0800 555 0142."
            ),
            "errors": _with_error(state, f"converse: {exc}"),
        }

    update: dict[str, Any] = {
        "messages": [AIMessage(content=reply.reply)],
        "reply": reply.reply,
        "tools_used": reply.tool_names,
        "pii_redactions": reply.pii_redactions,
        "injection_flagged": reply.injection_flagged,
        "stage": "conversing",
    }

    reference = reference_from_reply(reply)
    if reference:
        update["reservation_reference"] = reference

    return update


def reference_from_reply(reply) -> str | None:
    """Find a reservation created during this turn.

    Read out of the tool trace rather than the prose: the reply is model-generated and may
    paraphrase or omit the reference, while the tool result is the system's own record of what
    it actually did.
    """
    for call in reply.tools_used:
        if call.name != "submit_reservation":
            continue
        for word in call.result.split():
            candidate = word.strip(".,;:")
            if candidate.startswith("PK-") and len(candidate) >= 6:
                return candidate
    return None


# --- stage 2: human in the loop --------------------------------------------------------


def escalate_node(
    state: PipelineState, config: RunnableConfig | None, admin_service
) -> dict[str, Any]:
    """Raise the approval request and send it to the administrator.

    ``escalate`` is idempotent, which matters here: ``submit_reservation`` also escalates when
    the agent is used on its own, so under the pipeline this call usually finds the request
    already open and returns it rather than notifying the manager a second time.
    """
    reference = state.get("reservation_reference")
    if not reference:
        return {"stage": "conversing"}

    try:
        request = admin_service.escalate(reference)
    except Exception as exc:  # noqa: BLE001 - the booking is stored already; do not lose it
        logger.warning("escalation of %s failed: %s", reference, exc)
        return {"stage": "failed", "errors": _with_error(state, f"escalate: {exc}")}

    return {
        "stage": "escalated",
        "approval_request_id": request.id,
        "briefing": request.briefing,
        "recommendation": request.recommendation,
        "risk_notes": list(request.risk_notes),
    }


def await_decision_node(state: PipelineState) -> dict[str, Any]:
    """Pause until a human decides.

    ``interrupt`` suspends the graph and checkpoints it. Nothing is held in memory, so the
    pipeline can be resumed minutes later, from a different process, by the admin panel, an
    email reply or the REST callback. That is the reason this stage is a graph node rather
    than a function blocking on a queue.
    """
    payload = interrupt(
        {
            "prompt": APPROVAL_PROMPT,
            "approval_request_id": state.get("approval_request_id"),
            "reservation_reference": state.get("reservation_reference"),
            "recommendation": state.get("recommendation"),
            "risk_notes": list(state.get("risk_notes") or []),
            "briefing": state.get("briefing", ""),
        }
    )

    decision, note, decided_by = read_resume(payload)
    if decision is None:
        # An unreadable resume must not be guessed at: the two possible guesses are "confirm a
        # booking the manager refused" and "refuse one they approved". Staying paused is the
        # only safe answer.
        return {
            "stage": "awaiting_approval",
            "errors": _with_error(state, f"await_decision: unusable resume value {payload!r}"),
        }

    return {
        "stage": "recording",
        "decision": decision,
        "decision_note": note,
        "decided_by": decided_by,
    }


def read_resume(payload: Any) -> tuple[str | None, str, str]:
    """Accept either a bare string or a mapping when the pipeline is resumed."""
    aliases = {"approve": "approved", "yes": "approved", "reject": "rejected", "no": "rejected"}

    if isinstance(payload, str):
        value = payload.strip().lower()
        mapped = aliases.get(value, value)
        return (mapped if mapped in ("approved", "rejected") else None), "", "administrator"

    if isinstance(payload, dict):
        raw = str(payload.get("decision", "")).strip().lower()
        mapped = aliases.get(raw, raw)
        return (
            mapped if mapped in ("approved", "rejected") else None,
            str(payload.get("note", "")),
            str(payload.get("decided_by", "administrator")),
        )

    return None, "", "administrator"


# --- stage 3: recording ----------------------------------------------------------------


def record_node(
    state: PipelineState, config: RunnableConfig | None, admin_service
) -> dict[str, Any]:
    """Apply the decision and record it through the MCP server.

    ``resolve`` closes the approval request, moves the reservation, queues the customer's
    notification and, on approval, calls the ledger. Calling it here rather than repeating
    those steps keeps one implementation of what a decision means.
    """
    from parking_bot.escalation.models import AdminDecision

    request_id = state.get("approval_request_id")
    decision = state.get("decision")

    if not request_id or decision not in ("approved", "rejected"):
        return {"stage": "failed", "errors": _with_error(state, "record: no decision to apply")}

    try:
        resolution = admin_service.resolve(
            request_id,
            AdminDecision(decision=decision, note=state.get("decision_note", "")),  # type: ignore[arg-type]
            decided_by=state.get("decided_by", "administrator"),
        )
    except ValueError as exc:
        # Already decided -- a double resume, or the admin panel got there first. The outcome
        # the caller wanted is already true, so this is completion, not failure.
        logger.info("request %s was already resolved: %s", request_id, exc)
        return {"stage": "complete", "errors": _with_error(state, str(exc))}
    except Exception as exc:  # noqa: BLE001
        logger.error("could not apply the decision for %s: %s", request_id, exc)
        return {"stage": "failed", "errors": _with_error(state, f"record: {exc}")}

    update: dict[str, Any] = {
        "stage": "complete",
        "ledger_written": resolution.recorded_in_ledger,
    }
    if resolution.ledger is not None:
        update["ledger_line"] = resolution.ledger.line
        update["ledger_detail"] = resolution.ledger.detail
    if resolution.customer_message:
        update["messages"] = [AIMessage(content=resolution.customer_message)]
        update["reply"] = resolution.customer_message

    return update
