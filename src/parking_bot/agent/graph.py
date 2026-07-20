"""The conversational agent, as an explicit LangGraph state machine.

    input_guard ──(suspicious)──> output_guard ──> END
         │
         └──> assistant ──(tool calls)──> tools ──┐
                   │                              │
                   └──(no tool calls)──> output_guard ──> END

Guard rails are nodes rather than wrappers on purpose: making them part of the graph means
every path out of the assistant passes through ``output_guard``, including the short-circuit
for a suspected injection and any future path added later. A decorator around the call site
would be easy to forget.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from parking_bot.agent.llm import get_chat_model
from parking_bot.agent.prompts import build_system_prompt
from parking_bot.agent.tools import ALL_TOOLS
from parking_bot.guardrails import REFUSAL_MESSAGE, guard_input, guard_output

#: Stops a malformed tool loop from running forever.
MAX_TOOL_ROUNDS = 6


class AgentState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    injection_flagged: bool
    pii_redactions: list[str]
    tool_rounds: int


def _input_guard(state: AgentState) -> dict[str, Any]:
    """Screen the newest user message before the model sees it."""
    messages = state["messages"]
    latest = messages[-1] if messages else None
    text = getattr(latest, "content", "") if latest else ""
    if not isinstance(text, str):
        text = str(text)

    verdict = guard_input(text)
    return {"injection_flagged": verdict.injection_suspected, "tool_rounds": 0}


def _route_after_input(state: AgentState) -> Literal["assistant", "output_guard"]:
    if state.get("injection_flagged"):
        return "output_guard"
    return "assistant"


def _make_assistant(model_name: str | None):
    def assistant(state: AgentState) -> dict[str, Any]:
        model = get_chat_model(model_name).bind_tools(ALL_TOOLS)
        conversation = [SystemMessage(content=build_system_prompt()), *state["messages"]]
        response = model.invoke(conversation)
        return {"messages": [response], "tool_rounds": state.get("tool_rounds", 0) + 1}

    return assistant


def _route_after_assistant(state: AgentState) -> Literal["tools", "output_guard"]:
    latest = state["messages"][-1]
    if getattr(latest, "tool_calls", None) and state.get("tool_rounds", 0) < MAX_TOOL_ROUNDS:
        return "tools"
    return "output_guard"


def _output_guard(state: AgentState) -> dict[str, Any]:
    """Last checkpoint before the user. Rewrites the final message in place if needed."""
    if state.get("injection_flagged"):
        return {"messages": [AIMessage(content=REFUSAL_MESSAGE)]}

    latest = state["messages"][-1]
    text = latest.content if isinstance(latest.content, str) else str(latest.content)

    verdict = guard_output(text)
    if not verdict.modified:
        return {}

    # add_messages replaces a message when the id matches, so the unsafe original never
    # survives in the thread's history.
    replacement = AIMessage(content=verdict.text, id=latest.id)
    return {
        "messages": [replacement],
        "pii_redactions": sorted({m.entity_type for m in verdict.pii_redacted}),
    }


def build_graph(*, model_name: str | None = None, checkpointer: Any | None = None):
    """Compile the agent graph.

    The checkpointer keeps per-thread history, which is what lets a reservation be collected
    across several turns. ``MemorySaver`` holds it in process: conversations do not survive a
    restart, which is the right trade for a demo and swappable for a SQLite saver later.
    """
    builder = StateGraph(AgentState)

    builder.add_node("input_guard", _input_guard)
    builder.add_node("assistant", _make_assistant(model_name))
    builder.add_node("tools", ToolNode(ALL_TOOLS))
    builder.add_node("output_guard", _output_guard)

    builder.add_edge(START, "input_guard")
    builder.add_conditional_edges("input_guard", _route_after_input)
    builder.add_conditional_edges("assistant", _route_after_assistant)
    builder.add_edge("tools", "assistant")
    builder.add_edge("output_guard", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())
