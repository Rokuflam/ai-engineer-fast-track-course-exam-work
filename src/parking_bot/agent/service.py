"""A small facade over the graph, so the API and the UI share one entry point."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from parking_bot.lazy import Lazy


@dataclass
class ToolInvocation:
    name: str
    arguments: dict[str, Any]
    result: str


@dataclass
class ChatReply:
    reply: str
    thread_id: str
    latency_ms: float
    tools_used: list[ToolInvocation] = field(default_factory=list)
    pii_redactions: list[str] = field(default_factory=list)
    injection_flagged: bool = False

    @property
    def tool_names(self) -> list[str]:
        return [call.name for call in self.tools_used]


class ChatService:
    """Runs one turn of the conversation and reports what happened during it.

    The trace is not decoration: the evaluation harness reads ``tools_used`` to check that a
    pricing question actually hit the pricing tool rather than being answered from the model's
    imagination, and ``latency_ms`` is the performance measurement.
    """

    def __init__(self, graph: Any | None = None, *, model_name: str | None = None) -> None:
        self._model_name = model_name
        # Built under a lock. The graph owns the checkpointer that holds every conversation
        # thread, so two threads racing to build one would split the histories between two
        # stores and a customer's reservation details would vanish mid-collection.
        self._lazy: Lazy = Lazy(self._build)
        if graph is not None:
            self._lazy.set(graph)

    def _build(self):
        from parking_bot.agent.graph import build_graph

        return build_graph(model_name=self._model_name)

    @property
    def graph(self):
        return self._lazy.get()

    def chat(self, message: str, thread_id: str | None = None) -> ChatReply:
        thread_id = thread_id or uuid.uuid4().hex

        started = time.perf_counter()
        state = self.graph.invoke(
            {"messages": [HumanMessage(content=message)]},
            config={"configurable": {"thread_id": thread_id}},
        )
        latency_ms = (time.perf_counter() - started) * 1000

        return ChatReply(
            reply=_final_text(state["messages"]),
            thread_id=thread_id,
            latency_ms=latency_ms,
            tools_used=_tool_trace(state["messages"]),
            pii_redactions=list(state.get("pii_redactions") or []),
            injection_flagged=bool(state.get("injection_flagged")),
        )

    def history(self, thread_id: str) -> list[dict[str, str]]:
        """Return the user-visible turns of a thread, oldest first."""
        snapshot = self.graph.get_state(config={"configurable": {"thread_id": thread_id}})
        messages = snapshot.values.get("messages", []) if snapshot else []

        turns: list[dict[str, str]] = []
        for message in messages:
            if isinstance(message, HumanMessage):
                turns.append({"role": "user", "content": _as_text(message.content)})
            elif isinstance(message, AIMessage) and not message.tool_calls:
                text = _as_text(message.content)
                if text:
                    turns.append({"role": "assistant", "content": text})
        return turns


def _as_text(content: Any) -> str:
    """Flatten a message body to plain text.

    Content is a list of blocks whenever thinking or tool use is in play, so indexing it as a
    string would break exactly when the interesting things happen.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return "".join(parts).strip()
    return str(content)


def _final_text(messages: list[Any]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = _as_text(message.content)
            if text:
                return text
    return ""


def _tool_trace(messages: list[Any]) -> list[ToolInvocation]:
    """Pair each tool call with the result it produced."""
    calls: dict[str, dict[str, Any]] = {}
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls or []:
                calls[call["id"]] = {"name": call["name"], "args": call.get("args", {})}

    trace: list[ToolInvocation] = []
    for message in messages:
        if isinstance(message, ToolMessage):
            call = calls.get(message.tool_call_id, {})
            trace.append(
                ToolInvocation(
                    name=call.get("name", message.name or "unknown"),
                    arguments=call.get("args", {}),
                    result=_as_text(message.content),
                )
            )
    return trace


_default_service: Lazy[ChatService] = Lazy(lambda: ChatService())


def get_chat_service() -> ChatService:
    return _default_service.get()


def reset_chat_service() -> None:
    _default_service.reset()
