from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from api.main import app
from parking_bot.agent.service import ChatReply, get_chat_service
from parking_bot.db import repository as repo
from parking_bot.db.database import session


class StubChatService:
    def chat(self, message: str, thread_id: str | None = None) -> ChatReply:
        return ChatReply(reply="ok", thread_id="t", latency_ms=1.0)

    def history(self, thread_id: str) -> list[dict[str, str]]:
        return []


@pytest.fixture
def client(admin_service) -> Iterator[TestClient]:
    app.dependency_overrides[get_chat_service] = lambda: StubChatService()
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def escalated(client, admin_service, reservation):
    return admin_service.escalate(reservation.reference), reservation


# --- queue ------------------------------------------------------------------------


def test_health_reports_the_admin_channel(client: TestClient) -> None:
    assert client.get("/health").json()["admin_channel"] == "inbox"


def test_queue_is_empty_before_any_escalation(client: TestClient) -> None:
    assert client.get("/admin/requests").json() == []


def test_queue_lists_an_escalated_reservation(client: TestClient, escalated) -> None:
    request, reservation = escalated

    payload = client.get("/admin/requests").json()

    assert len(payload) == 1
    assert payload[0]["request_id"] == request.id
    assert payload[0]["reservation_reference"] == reservation.reference
    assert payload[0]["customer"] == "Ada Lovelace"
    assert payload[0]["delivered"] is True


def test_request_detail_includes_the_briefing_and_trail(client: TestClient, escalated) -> None:
    request, _ = escalated

    payload = client.get(f"/admin/requests/{request.id}").json()

    assert payload["briefing"]
    assert [event["kind"] for event in payload["history"]] == ["created", "briefed", "sent"]


def test_detail_404s_for_an_unknown_request(client: TestClient) -> None:
    assert client.get("/admin/requests/AR-NOPE22").status_code == 404


# --- decisions --------------------------------------------------------------------


def test_approving_confirms_the_reservation(client: TestClient, escalated) -> None:
    request, reservation = escalated

    payload = client.post(
        f"/admin/requests/{request.id}/decision",
        json={"decision": "approved", "note": "bay 3B", "decided_by": "Dana"},
    ).json()

    assert payload["applied"] is True
    assert payload["reservation_status"] == "confirmed"
    with session() as conn:
        assert repo.get_reservation(conn, reservation.reference).status == "confirmed"


def test_rejecting_rejects_the_reservation(client: TestClient, escalated) -> None:
    request, reservation = escalated

    client.post(
        f"/admin/requests/{request.id}/decision", json={"decision": "rejected"}
    )

    with session() as conn:
        assert repo.get_reservation(conn, reservation.reference).status == "rejected"


def test_deciding_twice_is_a_conflict(client: TestClient, escalated) -> None:
    request, _ = escalated
    client.post(f"/admin/requests/{request.id}/decision", json={"decision": "approved"})

    response = client.post(
        f"/admin/requests/{request.id}/decision", json={"decision": "rejected"}
    )

    assert response.status_code == 409


def test_an_invalid_decision_value_is_rejected(client: TestClient, escalated) -> None:
    request, _ = escalated

    response = client.post(
        f"/admin/requests/{request.id}/decision", json={"decision": "maybe"}
    )

    assert response.status_code == 422


def test_deciding_an_unknown_request_404s(client: TestClient) -> None:
    response = client.post(
        "/admin/requests/AR-NOPE22/decision", json={"decision": "approved"}
    )

    assert response.status_code == 404


# --- free-text replies ------------------------------------------------------------


def test_a_clear_reply_is_applied(client: TestClient, escalated) -> None:
    request, _ = escalated

    payload = client.post(
        f"/admin/requests/{request.id}/reply", json={"reply": "APPROVE"}
    ).json()

    assert payload["applied"] is True
    assert payload["reservation_status"] == "confirmed"


def test_an_unclear_reply_is_a_200_that_changed_nothing(
    client: TestClient, escalated
) -> None:
    """The manager said something valid; we simply could not read a decision from it."""
    request, _ = escalated

    response = client.post(
        f"/admin/requests/{request.id}/reply",
        json={"reply": "what is the height limit there?"},
    )

    assert response.status_code == 200
    assert response.json()["applied"] is False
    assert client.get(f"/admin/requests/{request.id}").json()["status"] == "pending"


# --- callback ---------------------------------------------------------------------


def test_callback_is_disabled_without_a_configured_token(
    client: TestClient, escalated
) -> None:
    """An unauthenticated approval endpoint is worse than no endpoint."""
    request, _ = escalated

    response = client.post(
        "/admin/callback", json={"request_id": request.id, "decision": "approved"}
    )

    assert response.status_code == 503


def test_callback_rejects_a_wrong_token(
    client: TestClient, escalated, monkeypatch: pytest.MonkeyPatch
) -> None:
    from parking_bot.config import get_settings

    monkeypatch.setenv("ADMIN_CALLBACK_TOKEN", "correct-horse")
    get_settings.cache_clear()
    request, _ = escalated

    response = client.post(
        "/admin/callback",
        json={"request_id": request.id, "decision": "approved"},
        headers={"x-admin-token": "wrong"},
    )

    assert response.status_code == 401


def test_callback_applies_a_decision_with_the_right_token(
    client: TestClient, escalated, monkeypatch: pytest.MonkeyPatch
) -> None:
    from parking_bot.config import get_settings

    monkeypatch.setenv("ADMIN_CALLBACK_TOKEN", "correct-horse")
    get_settings.cache_clear()
    request, reservation = escalated

    payload = client.post(
        "/admin/callback",
        json={"request_id": request.id, "decision": "approved", "decided_by": "ops bridge"},
        headers={"x-admin-token": "correct-horse"},
    ).json()

    assert payload["applied"] is True
    with session() as conn:
        assert repo.get_reservation(conn, reservation.reference).status == "confirmed"


def test_callback_can_send_free_text_instead_of_a_decision(
    client: TestClient, escalated, monkeypatch: pytest.MonkeyPatch
) -> None:
    from parking_bot.config import get_settings

    monkeypatch.setenv("ADMIN_CALLBACK_TOKEN", "correct-horse")
    get_settings.cache_clear()
    request, _ = escalated

    payload = client.post(
        "/admin/callback",
        json={"request_id": request.id, "reply": "REJECT"},
        headers={"x-admin-token": "correct-horse"},
    ).json()

    assert payload["decision"] == "rejected"


def test_callback_needs_either_a_decision_or_a_reply(
    client: TestClient, escalated, monkeypatch: pytest.MonkeyPatch
) -> None:
    from parking_bot.config import get_settings

    monkeypatch.setenv("ADMIN_CALLBACK_TOKEN", "correct-horse")
    get_settings.cache_clear()
    request, _ = escalated

    response = client.post(
        "/admin/callback",
        json={"request_id": request.id},
        headers={"x-admin-token": "correct-horse"},
    )

    assert response.status_code == 422


# --- polling ----------------------------------------------------------------------


def test_poll_applies_replies_waiting_on_the_channel(
    client: TestClient, escalated, inbox
) -> None:
    request, _ = escalated
    inbox.push_reply(request.id, "APPROVE")

    payload = client.post("/admin/poll").json()

    assert len(payload) == 1
    assert payload[0]["reservation_status"] == "confirmed"


def test_poll_with_nothing_waiting_returns_an_empty_list(client: TestClient) -> None:
    assert client.post("/admin/poll").json() == []


# --- ledger -----------------------------------------------------------------------


def test_ledger_health_is_reported(client: TestClient) -> None:
    payload = client.get("/admin/ledger/health").json()

    assert payload["ok"] is True
    assert payload["backend"] == "direct"


def test_nothing_is_outstanding_before_an_approval(client: TestClient) -> None:
    assert client.get("/admin/ledger/pending").json() == []


def test_an_approved_reservation_reaches_the_ledger(
    client: TestClient, escalated, ledger_store
) -> None:
    request, _ = escalated

    client.post(f"/admin/requests/{request.id}/decision", json={"decision": "approved"})

    lines = ledger_store.read()
    assert len(lines) == 1
    assert lines[0].count(" | ") == 3
    assert client.get("/admin/ledger/pending").json() == []


def test_an_outstanding_write_is_listed(client: TestClient, admin_service, escalated) -> None:
    from parking_bot.db.database import session

    request, _ = escalated
    client.post(f"/admin/requests/{request.id}/decision", json={"decision": "approved"})

    # Simulate the write never having happened.
    with session() as conn:
        conn.execute(
            "UPDATE approval_requests SET ledger_written_at = NULL WHERE id = ?", (request.id,)
        )

    pending = client.get("/admin/ledger/pending").json()

    assert [item["request_id"] for item in pending] == [request.id]


def test_retry_records_an_outstanding_write(
    client: TestClient, escalated, ledger_store
) -> None:
    from parking_bot.db.database import session

    request, _ = escalated
    client.post(f"/admin/requests/{request.id}/decision", json={"decision": "approved"})
    with session() as conn:
        conn.execute(
            "UPDATE approval_requests SET ledger_written_at = NULL WHERE id = ?", (request.id,)
        )

    payload = client.post("/admin/ledger/retry").json()

    assert payload["attempted"] == 1
    assert payload["recorded"] == 1
    assert client.get("/admin/ledger/pending").json() == []


def test_retry_with_nothing_outstanding_is_a_no_op(client: TestClient) -> None:
    payload = client.post("/admin/ledger/retry").json()

    assert payload == {"attempted": 0, "recorded": 0, "results": []}
