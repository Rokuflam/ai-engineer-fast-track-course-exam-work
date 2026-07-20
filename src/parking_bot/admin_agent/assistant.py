"""The administrator's conversational assistant.

Built with LangChain's own :func:`langchain.agents.create_agent`, where the customer agent is a
hand-built LangGraph ``StateGraph``. The difference is deliberate. The customer agent needs
custom nodes — guard rails standing on every exit path — which is exactly what you drop to a
graph for. This one is a standard tool-calling loop over a short session with one trusted
operator, so the prebuilt constructor is the right amount of machinery.

(``AgentExecutor`` would have been the LangChain 0.x answer; it was removed in LangChain 1.0
and ``create_agent`` replaces it.)

Output still passes through the same output guard as the customer agent. The administrator is
cleared to see far more, but a stray payment card in a free-text note should not be echoed
back into a transcript that gets pasted elsewhere.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from parking_bot.admin_agent.prompts import ASSISTANT_SYSTEM
from parking_bot.admin_agent.tools import ADMIN_TOOLS
from parking_bot.guardrails import guard_output

logger = logging.getLogger(__name__)


@dataclass
class AdminReply:
    reply: str
    thread_id: str
    latency_ms: float
    tools_used: list[str] = field(default_factory=list)
    pii_redactions: list[str] = field(default_factory=list)


class AdminAssistant:
    """A tool-calling assistant over the approval queue."""

    def __init__(self, agent=None, *, model=None, tools: list[Any] | None = None) -> None:
        self._agent = agent
        self._model = model
        self._tools = tools if tools is not None else ADMIN_TOOLS

    @property
    def agent(self):
        if self._agent is None:
            self._agent = self._build()
        return self._agent

    def _build(self):
        from langchain.agents import create_agent
        from langgraph.checkpoint.memory import MemorySaver

        model = self._model
        if model is None:
            from parking_bot.agent.llm import get_chat_model

            model = get_chat_model()

        return create_agent(
            model=model,
            tools=self._tools,
            system_prompt=ASSISTANT_SYSTEM,
            # Per-thread history, so the manager can say "approve that one" after asking
            # about it, and the agent knows which one "that" is.
            checkpointer=MemorySaver(),
        )

    def ask(self, message: str, thread_id: str | None = None) -> AdminReply:
        thread_id = thread_id or uuid.uuid4().hex

        started = time.perf_counter()
        state = self.agent.invoke(
            {"messages": [HumanMessage(content=message)]},
            config={"configurable": {"thread_id": thread_id}},
        )
        latency_ms = (time.perf_counter() - started) * 1000

        messages = state.get("messages", [])
        guarded = guard_output(_final_text(messages))

        return AdminReply(
            reply=guarded.text,
            thread_id=thread_id,
            latency_ms=latency_ms,
            tools_used=[m.name for m in messages if isinstance(m, ToolMessage) and m.name],
            pii_redactions=sorted({m.entity_type for m in guarded.pii_redacted}),
        )


def _as_text(content: Any) -> str:
    """Flatten a message body, which is a block list whenever tools or thinking are in play."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ).strip()
    return str(content)


def _final_text(messages: list[Any]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = _as_text(message.content)
            if text:
                return text
    return ""


_default_assistant: AdminAssistant | None = None


def get_admin_assistant() -> AdminAssistant:
    global _default_assistant
    if _default_assistant is None:
        _default_assistant = AdminAssistant()
    return _default_assistant


def reset_admin_assistant() -> None:
    global _default_assistant
    _default_assistant = None
