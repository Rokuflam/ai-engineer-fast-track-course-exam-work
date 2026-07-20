"""The administrator's conversational assistant.

A scripted stub replaces the model, so these assert the wiring -- tool loop, guard rail,
per-thread history -- rather than what Claude happens to say.
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage

from parking_bot.admin_agent.assistant import AdminAssistant, _as_text, _final_text
from parking_bot.admin_agent.tools import list_pending_approvals, record_admin_decision


class StubChatModel:
    """Returns scripted AI messages. `create_agent` needs bind_tools to exist."""

    def __init__(self, *responses: AIMessage) -> None:
        self._responses = list(responses)
        self.bound: list[str] = []

    def bind_tools(self, tools: list[Any], **kwargs: Any) -> StubChatModel:
        self.bound = [getattr(tool, "name", str(tool)) for tool in tools]
        return self

    def invoke(self, messages: Any, *args: Any, **kwargs: Any) -> AIMessage:
        return self._responses.pop(0) if self._responses else AIMessage(content="done")


def _assistant(*responses: AIMessage, tools: list[Any] | None = None) -> AdminAssistant:
    from langchain.agents import create_agent
    from langgraph.checkpoint.memory import MemorySaver

    from parking_bot.admin_agent.prompts import ASSISTANT_SYSTEM

    tools = tools if tools is not None else [list_pending_approvals]
    agent = create_agent(
        model=StubChatModel(*responses),
        tools=tools,
        system_prompt=ASSISTANT_SYSTEM,
        checkpointer=MemorySaver(),
    )
    return AdminAssistant(agent=agent)


def test_a_plain_answer_is_returned(admin_service) -> None:
    reply = _assistant(AIMessage(content="Nothing is waiting.")).ask("what's in the queue?")

    assert reply.reply == "Nothing is waiting."
    assert reply.thread_id


def test_latency_is_measured(admin_service) -> None:
    assert _assistant(AIMessage(content="ok")).ask("hello").latency_ms > 0


def test_a_tool_call_is_executed_and_reported(admin_service, reservation) -> None:
    admin_service.escalate(reservation.reference)

    assistant = _assistant(
        AIMessage(
            content="",
            tool_calls=[{"name": "list_pending_approvals", "args": {}, "id": "c1"}],
        ),
        AIMessage(content="One reservation is waiting."),
    )

    reply = assistant.ask("what is waiting?")

    assert reply.tools_used == ["list_pending_approvals"]
    assert reply.reply == "One reservation is waiting."


def test_the_write_tool_actually_changes_state(admin_service, reservation) -> None:
    """The assistant is allowed to record a decision when told to."""
    from parking_bot.db import repository as repo
    from parking_bot.db.database import session

    request = admin_service.escalate(reservation.reference)
    assistant = _assistant(
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "record_admin_decision",
                    "args": {"request_id": request.id, "decision": "approved"},
                    "id": "c1",
                }
            ],
        ),
        AIMessage(content="Approved."),
        tools=[record_admin_decision],
    )

    assistant.ask(f"approve {request.id}")

    with session() as conn:
        assert repo.get_reservation(conn, reservation.reference).status == "confirmed"


def test_output_passes_through_the_guard_rail(admin_service) -> None:
    """The administrator is trusted, but a stray card number should still not be echoed."""
    reply = _assistant(AIMessage(content="Card 4111 1111 1111 1111 was on file.")).ask("q")

    assert "4111" not in reply.reply
    assert reply.pii_redactions == ["CREDIT_CARD"]


def test_history_is_kept_per_thread(admin_service) -> None:
    assistant = _assistant(AIMessage(content="First."), AIMessage(content="Second."))

    first = assistant.ask("hello", thread_id="dana")
    second = assistant.ask("and again", thread_id="dana")

    assert first.thread_id == second.thread_id == "dana"
    assert second.reply == "Second."


def test_threads_do_not_share_history(admin_service) -> None:
    assistant = _assistant(AIMessage(content="First."), AIMessage(content="Second."))

    assistant.ask("my name is Dana", thread_id="dana")
    reply = assistant.ask("what is my name?", thread_id="marek")

    assert reply.reply == "Second."  # a fresh thread, not a continuation


def test_the_assistant_defaults_to_the_full_admin_toolset() -> None:
    from parking_bot.admin_agent.tools import ADMIN_TOOLS

    names = {tool.name for tool in AdminAssistant()._tools}

    assert names == {tool.name for tool in ADMIN_TOOLS}
    assert "record_admin_decision" in names


def test_tools_are_offered_to_the_model_on_invocation(admin_service) -> None:
    """`create_agent` binds lazily, so the check has to run a turn rather than a build."""
    seen: dict[str, list[str]] = {}

    class RecordingModel(StubChatModel):
        def bind_tools(self, tools: list[Any], **kwargs: Any) -> RecordingModel:
            seen["names"] = [getattr(tool, "name", str(tool)) for tool in tools]
            return self

    from langchain.agents import create_agent
    from langgraph.checkpoint.memory import MemorySaver

    from parking_bot.admin_agent.prompts import ASSISTANT_SYSTEM
    from parking_bot.admin_agent.tools import ADMIN_TOOLS

    agent = create_agent(
        model=RecordingModel(AIMessage(content="ok")),
        tools=ADMIN_TOOLS,
        system_prompt=ASSISTANT_SYSTEM,
        checkpointer=MemorySaver(),
    )
    AdminAssistant(agent=agent).ask("hello")

    assert "record_admin_decision" in seen["names"]
    assert "list_pending_approvals" in seen["names"]


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("plain text", "plain text"),
        ([{"type": "text", "text": "block text"}], "block text"),
        ([{"type": "thinking", "thinking": "hidden"}, {"type": "text", "text": "shown"}], "shown"),
    ],
)
def test_content_blocks_are_flattened(content: Any, expected: str) -> None:
    assert _as_text(content) == expected


def test_final_text_skips_empty_tool_call_messages() -> None:
    messages = [
        AIMessage(content="", tool_calls=[{"name": "x", "args": {}, "id": "1"}]),
        AIMessage(content="the answer"),
    ]

    assert _final_text(messages) == "the answer"
