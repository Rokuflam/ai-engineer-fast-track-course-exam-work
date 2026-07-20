from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from api.main import app
from parking_bot.agent.service import ChatReply, ToolInvocation, get_chat_service


class StubService:
    """Stands in for the agent so the API tests never need an API key or a model."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []
        self.reply = ChatReply(
            reply="Riverside is open 24 hours a day.",
            thread_id="thread-1",
            latency_ms=42.5,
            tools_used=[
                ToolInvocation(
                    name="get_site_opening_hours",
                    arguments={"site": "Riverside"},
                    result="open 24 hours",
                )
            ],
            pii_redactions=[],
        )

    def chat(self, message: str, thread_id: str | None = None) -> ChatReply:
        self.calls.append((message, thread_id))
        return self.reply

    def history(self, thread_id: str) -> list[dict[str, str]]:
        return [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]


@pytest.fixture
def stub() -> StubService:
    return StubService()


@pytest.fixture
def client(stub: StubService) -> Iterator[TestClient]:
    app.dependency_overrides[get_chat_service] = lambda: stub
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_health_reports_configuration(client: TestClient) -> None:
    payload = client.get("/health").json()

    assert payload["status"] == "ok"
    assert payload["vector_store"] == "memory"
    assert payload["model"]


def test_chat_returns_the_reply_and_trace(client: TestClient) -> None:
    response = client.post("/chat", json={"message": "When are you open?"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["reply"].startswith("Riverside")
    assert payload["thread_id"] == "thread-1"
    assert payload["tools_used"][0]["name"] == "get_site_opening_hours"


def test_chat_forwards_the_thread_id(client: TestClient, stub: StubService) -> None:
    client.post("/chat", json={"message": "again", "thread_id": "abc"})

    assert stub.calls[-1] == ("again", "abc")


def test_chat_rejects_an_empty_message(client: TestClient) -> None:
    assert client.post("/chat", json={"message": ""}).status_code == 422


def test_chat_surfaces_downstream_failure_as_502(client: TestClient, stub: StubService) -> None:
    def explode(message: str, thread_id: str | None = None):
        raise RuntimeError("model unreachable")

    stub.chat = explode  # type: ignore[assignment]

    response = client.post("/chat", json={"message": "hello"})

    assert response.status_code == 502
    assert "model unreachable" in response.json()["detail"]


def test_history_endpoint_returns_turns(client: TestClient) -> None:
    payload = client.get("/chat/thread-1/history").json()

    assert [turn["role"] for turn in payload] == ["user", "assistant"]


def test_sites_endpoint_lists_every_site(client: TestClient) -> None:
    payload = client.get("/sites").json()

    assert {site["code"] for site in payload} == {
        "CENTRAL_PLAZA",
        "RIVERSIDE",
        "STATION_NORTH",
    }


def test_availability_endpoint_resolves_a_fuzzy_name(client: TestClient) -> None:
    payload = client.get("/sites/riverside/availability").json()

    assert payload["lot_code"] == "RIVERSIDE"
    assert payload["available_spaces"] == 118


def test_availability_endpoint_404s_on_unknown_site(client: TestClient) -> None:
    assert client.get("/sites/gatwick/availability").status_code == 404


def test_reservations_endpoint_is_empty_initially(client: TestClient) -> None:
    assert client.get("/reservations").json() == []


def test_reservation_lookup_404s_on_unknown_reference(client: TestClient) -> None:
    assert client.get("/reservations/PK-NOPE00").status_code == 404


def test_created_reservation_appears_in_the_listing(client: TestClient) -> None:
    from datetime import datetime, timedelta

    from parking_bot.db import repository as repo
    from parking_bot.db.database import session
    from parking_bot.db.models import ReservationRequest

    start = datetime(2026, 8, 14, 9, 0)
    with session() as conn:
        created = repo.create_reservation(
            conn,
            ReservationRequest(
                lot_code="RIVERSIDE",
                first_name="Ada",
                last_name="Lovelace",
                plate="AB12 CDE",
                starts_at=start,
                ends_at=start + timedelta(hours=8),
            ),
        )

    listing = client.get("/reservations", params={"status": "pending"}).json()
    single = client.get(f"/reservations/{created.reference}").json()

    assert [item["reference"] for item in listing] == [created.reference]
    assert single["status"] == "pending"
    assert single["plate"] == "AB12 CDE"
