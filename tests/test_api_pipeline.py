from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from api.main import app
from parking_bot.agent.service import ChatReply, get_chat_service


class StubChatService:
    def chat(self, message: str, thread_id: str | None = None) -> ChatReply:
        return ChatReply(reply="ok", thread_id="t", latency_ms=1.0)

    def history(self, thread_id: str) -> list[dict[str, str]]:
        return []


@pytest.fixture
def client(pipeline_service) -> Iterator[TestClient]:
    app.dependency_overrides[get_chat_service] = lambda: StubChatService()
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_a_question_returns_a_reply(client: TestClient) -> None:
    payload = client.post(
        "/pipeline/chat", json={"message": "what time do you open?", "thread_id": "P1"}
    ).json()

    assert payload["stage"] == "conversing"
    assert payload["awaiting_approval"] is False
    assert "24 hours" in payload["reply"]


def test_a_booking_pauses_and_returns_the_briefing(client: TestClient) -> None:
    payload = client.post(
        "/pipeline/chat", json={"message": "book me a space", "thread_id": "P2"}
    ).json()

    assert payload["awaiting_approval"] is True
    assert payload["stage"] == "awaiting_approval"
    assert payload["interrupt_payload"]["reservation_reference"].startswith("PK-")


def test_a_thread_id_is_allocated_when_none_is_given(client: TestClient) -> None:
    payload = client.post("/pipeline/chat", json={"message": "hello"}).json()

    assert payload["thread_id"]


def test_an_empty_message_is_rejected(client: TestClient) -> None:
    assert client.post("/pipeline/chat", json={"message": ""}).status_code == 422


def test_thread_state_reports_the_pause(client: TestClient) -> None:
    client.post("/pipeline/chat", json={"message": "book me a space", "thread_id": "P3"})

    payload = client.get("/pipeline/P3").json()

    assert payload["stage"] == "awaiting_approval"
    assert payload["awaiting_approval"] is True


def test_state_of_an_unknown_thread_404s(client: TestClient) -> None:
    assert client.get("/pipeline/nope").status_code == 404


def test_approving_completes_the_thread_and_writes_the_ledger(
    client: TestClient, ledger_store
) -> None:
    client.post("/pipeline/chat", json={"message": "book me a space", "thread_id": "P4"})

    payload = client.post(
        "/pipeline/P4/decision",
        json={"decision": "approved", "note": "bay 3B", "decided_by": "Dana"},
    ).json()

    assert payload["stage"] == "complete"
    assert payload["state"]["ledger_written"] is True
    assert len(ledger_store.read()) == 1


def test_rejecting_completes_without_a_ledger_entry(
    client: TestClient, ledger_store
) -> None:
    client.post("/pipeline/chat", json={"message": "book me a space", "thread_id": "P5"})

    payload = client.post("/pipeline/P5/decision", json={"decision": "rejected"}).json()

    assert payload["stage"] == "complete"
    assert ledger_store.read() == []


def test_deciding_a_thread_that_is_not_paused_is_a_conflict(client: TestClient) -> None:
    client.post("/pipeline/chat", json={"message": "hello", "thread_id": "P6"})

    response = client.post("/pipeline/P6/decision", json={"decision": "approved"})

    assert response.status_code == 409


def test_deciding_twice_is_a_conflict(client: TestClient) -> None:
    client.post("/pipeline/chat", json={"message": "book me a space", "thread_id": "P7"})
    client.post("/pipeline/P7/decision", json={"decision": "approved"})

    response = client.post("/pipeline/P7/decision", json={"decision": "rejected"})

    assert response.status_code == 409


def test_an_invalid_decision_value_is_rejected(client: TestClient) -> None:
    client.post("/pipeline/chat", json={"message": "book me a space", "thread_id": "P8"})

    response = client.post("/pipeline/P8/decision", json={"decision": "maybe"})

    assert response.status_code == 422


def test_the_graph_is_published_as_mermaid(client: TestClient) -> None:
    """The running topology should be inspectable, not just described in a document."""
    payload = client.get("/pipeline/graph").json()

    assert payload["format"] == "mermaid"
    assert "await_decision" in payload["diagram"]
