"""The unified pipeline.

    START
      │
      ▼
  ┌──────────┐   no reservation this turn
  │ converse │ ─────────────────────────────────────────────► END
  └────┬─────┘
       │ a reservation was submitted
       ▼
  ┌──────────┐   escalation failed
  │ escalate │ ─────────────────────────────────────────────► END  (stage=failed)
  └────┬─────┘
       │
       ▼
  ┌────────────────┐
  │ await_decision │  ◄── interrupt: the graph suspends here and is checkpointed
  └────┬───────────┘      resumed by the panel, an email reply, or the REST callback
       │
       ▼
  ┌────────┐
  │ record │ ──► apply the decision, write to the ledger via MCP, notify the customer
  └────┬───┘
       ▼
      END

All three stages of the project sit in one graph: the RAG chatbot, the human-in-the-loop
approval, and the MCP recording. The value is not that it is drawn as a graph -- it is that
the pause is a real suspension. ``interrupt`` checkpoints the workflow to storage, so an
approval that takes a human three hours costs nothing while it waits, survives a restart, and
can be resolved by whichever channel the manager happens to reach for.

The pipeline composes the existing components rather than replacing them. The customer agent
is still its own graph with its own guard rails, the admin service still owns what a decision
means, and the MCP server still owns the file. Running them together does not change any of
their behaviour, which is what makes it safe to use either entry point.
"""

from __future__ import annotations

from typing import Any, Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from parking_bot.orchestration.nodes import (
    await_decision_node,
    converse_node,
    escalate_node,
    record_node,
)
from parking_bot.orchestration.state import PipelineState


def _route_after_converse(state: PipelineState) -> Literal["escalate", "__end__"]:
    """Escalate only when this turn actually produced a reservation."""
    if state.get("stage") == "failed":
        return END
    if state.get("reservation_reference") and not state.get("approval_request_id"):
        return "escalate"
    return END


def _route_after_escalate(state: PipelineState) -> Literal["await_decision", "__end__"]:
    if state.get("stage") == "failed" or not state.get("approval_request_id"):
        return END
    return "await_decision"


def _route_after_decision(state: PipelineState) -> Literal["record", "__end__"]:
    """Only proceed to recording once a decision was actually read.

    A resume the node could not interpret leaves the stage at ``awaiting_approval``; ending
    here rather than recording means the next resume attempt re-enters the interrupt instead
    of writing something nobody agreed to.
    """
    return "record" if state.get("stage") == "recording" else END


def build_pipeline(
    *,
    chat_service=None,
    admin_service=None,
    checkpointer: Any | None = None,
):
    """Compile the end-to-end graph.

    A checkpointer is **required**, not optional: ``interrupt`` has nothing to suspend to
    without one, and the approval stage would silently never pause. ``MemorySaver`` is the
    default so a demo works out of the box; a deployment that needs approvals to survive a
    restart should pass a SQLite or Postgres saver.

    Services are resolved lazily inside the closures rather than at build time, so importing
    or compiling the graph never constructs a model client or spawns an MCP subprocess.
    """

    def _chat():
        if chat_service is not None:
            return chat_service
        from parking_bot.agent.service import get_chat_service

        return get_chat_service()

    def _admin():
        if admin_service is not None:
            return admin_service
        from parking_bot.admin_agent.service import get_admin_service

        return get_admin_service()

    builder = StateGraph(PipelineState)

    builder.add_node("converse", lambda state, config: converse_node(state, config, _chat()))
    builder.add_node("escalate", lambda state, config: escalate_node(state, config, _admin()))
    builder.add_node("await_decision", await_decision_node)
    builder.add_node("record", lambda state, config: record_node(state, config, _admin()))

    builder.add_edge(START, "converse")
    builder.add_conditional_edges("converse", _route_after_converse)
    builder.add_conditional_edges("escalate", _route_after_escalate)
    builder.add_conditional_edges("await_decision", _route_after_decision)
    builder.add_edge("record", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())


def render_mermaid() -> str:
    """The graph as Mermaid, for the documentation and the deck."""
    return build_pipeline().get_graph().draw_mermaid()
