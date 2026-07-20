"""The MCP server's tools and its HTTP security layer.

The tool functions are exercised directly here; the protocol round trip over a real stdio
connection is covered separately in ``test_mcp_integration.py``.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from mcp_server import server as mcp_server
from mcp_server.security import BearerTokenMiddleware, MissingTokenError, RateLimitMiddleware
from parking_bot.ledger.store import LedgerStore

START = datetime(2026, 8, 14, 9, 0)


@pytest.fixture
def store(tmp_path: Path) -> LedgerStore:
    root = tmp_path / "ledger"
    store = LedgerStore(root / "confirmed.txt", root=root)
    mcp_server.set_store(store)
    yield store
    mcp_server.set_store(None)


def _call(**overrides) -> dict:
    payload = {
        "reference": "PK-ABC234",
        "name": "Ada Lovelace",
        "car_number": "AB12 CDE",
        "starts_at": START.isoformat(),
        "ends_at": (START + timedelta(hours=8)).isoformat(),
        "approved_at": datetime(2026, 8, 1, 12, 34, 56).isoformat(),
    }
    payload.update(overrides)
    return mcp_server.record_confirmed_reservation(**payload)


# --- record_confirmed_reservation ---------------------------------------------------


def test_recording_writes_the_specified_line(store: LedgerStore) -> None:
    result = _call()

    assert result["written"] is True
    assert store.path.read_text(encoding="utf-8").strip() == (
        "Ada Lovelace | AB12 CDE | "
        "2026-08-14 09:00 to 2026-08-14 17:00 | 2026-08-01 12:34:56 UTC"
    )


def test_recording_twice_is_idempotent(store: LedgerStore) -> None:
    _call()
    second = _call()

    assert second["written"] is False
    assert second["duplicate"] is True
    assert len(store.read()) == 1


def test_approval_time_defaults_to_now(store: LedgerStore) -> None:
    result = _call(approved_at="")

    assert result["written"] is True
    assert "UTC" in result["line"]


def test_an_injected_name_is_refused_not_written(store: LedgerStore) -> None:
    """The tool is the trust boundary: a caller must not be able to forge a second entry."""
    result = _call(name="Ada | ZZ99 ZZZ | forever")

    assert result["written"] is False
    assert "separator" in result["error"]
    assert store.read() == []


def test_a_backwards_period_is_refused(store: LedgerStore) -> None:
    result = _call(ends_at=(START - timedelta(hours=1)).isoformat())

    assert result["written"] is False
    assert "must end after it starts" in result["error"]


@pytest.mark.parametrize("value", ["not a date", "", "14/08/2026"])
def test_an_unreadable_timestamp_is_reported(store: LedgerStore, value: str) -> None:
    result = _call(starts_at=value)

    assert result["written"] is False
    assert "ISO 8601" in result["error"]


def test_a_bad_reference_is_refused(store: LedgerStore) -> None:
    result = _call(reference="../../etc/passwd")

    assert result["written"] is False
    assert store.read() == []


def test_errors_are_returned_rather_than_raised(store: LedgerStore) -> None:
    """The caller is an agent; a readable reason lets it correct itself."""
    result = _call(name="")

    assert isinstance(result, dict)
    assert result["written"] is False


# --- the read tools ------------------------------------------------------------------


def test_read_ledger_returns_recent_entries(store: LedgerStore) -> None:
    _call(reference="PK-AAA111", name="Ada Lovelace")
    _call(reference="PK-BBB222", name="Grace Hopper")

    entries = mcp_server.read_ledger(limit=10)["entries"]

    assert len(entries) == 2
    assert entries[1].startswith("Grace Hopper")


def test_read_ledger_of_an_empty_file(store: LedgerStore) -> None:
    assert mcp_server.read_ledger(limit=10)["entries"] == []


def test_is_recorded_reports_membership(store: LedgerStore) -> None:
    _call(reference="PK-AAA111")

    assert mcp_server.is_recorded(reference="pk-aaa111")["recorded"] is True
    assert mcp_server.is_recorded(reference="PK-ZZZ999")["recorded"] is False


def test_ledger_stats_report_the_file(store: LedgerStore) -> None:
    _call()

    stats = mcp_server.ledger_stats()

    assert stats["entries"] == 1
    assert stats["size_bytes"] > 0
    assert stats["last_written_at"]


def test_every_tool_is_registered_with_a_description() -> None:
    names = {tool.name for tool in mcp_server.mcp._tool_manager.list_tools()}

    assert {"record_confirmed_reservation", "read_ledger", "is_recorded", "ledger_stats"} == names
    for tool in mcp_server.mcp._tool_manager.list_tools():
        assert tool.description and len(tool.description) > 30, tool.name


# --- HTTP security -------------------------------------------------------------------


def _app(token: str = "s3cret", rate_limit: int = 100):
    inner = Starlette(
        routes=[
            Route("/mcp", lambda request: JSONResponse({"ok": True}), methods=["GET", "POST"]),
            Route("/health", lambda request: JSONResponse({"status": "ok"})),
        ]
    )
    return RateLimitMiddleware(BearerTokenMiddleware(inner, token), rate_limit)


def test_the_http_transport_refuses_to_start_without_a_token() -> None:
    """An unauthenticated endpoint that writes to disk is not something to serve by accident."""
    with pytest.raises(MissingTokenError, match="MCP_AUTH_TOKEN"):
        BearerTokenMiddleware(Starlette(), "")


def test_a_request_without_a_token_is_rejected() -> None:
    with TestClient(_app()) as client:
        assert client.get("/mcp").status_code == 401


def test_a_wrong_token_is_rejected() -> None:
    with TestClient(_app()) as client:
        response = client.get("/mcp", headers={"authorization": "Bearer wrong"})

    assert response.status_code == 401


def test_a_malformed_authorization_header_is_rejected() -> None:
    with TestClient(_app()) as client:
        assert client.get("/mcp", headers={"authorization": "s3cret"}).status_code == 401
        assert client.get("/mcp", headers={"authorization": "Basic s3cret"}).status_code == 401


def test_the_correct_token_is_accepted() -> None:
    with TestClient(_app()) as client:
        response = client.get("/mcp", headers={"authorization": "Bearer s3cret"})

    assert response.status_code == 200


def test_the_rejection_does_not_say_why() -> None:
    """Distinguishing 'no header' from 'wrong token' tells an attacker which half they got."""
    with TestClient(_app()) as client:
        without = client.get("/mcp").json()
        wrong = client.get("/mcp", headers={"authorization": "Bearer wrong"}).json()

    assert without == wrong == {"error": "unauthorized"}


def test_health_is_reachable_without_a_token() -> None:
    with TestClient(_app()) as client:
        assert client.get("/health").status_code == 200


def test_requests_beyond_the_budget_are_rate_limited() -> None:
    with TestClient(_app(rate_limit=3)) as client:
        headers = {"authorization": "Bearer s3cret"}
        codes = [client.get("/mcp", headers=headers).status_code for _ in range(5)]

    assert codes[:3] == [200, 200, 200]
    assert codes[3:] == [429, 429]


def test_a_rate_limited_response_says_when_to_retry() -> None:
    with TestClient(_app(rate_limit=1)) as client:
        headers = {"authorization": "Bearer s3cret"}
        client.get("/mcp", headers=headers)
        response = client.get("/mcp", headers=headers)

    assert response.status_code == 429
    assert response.headers["retry-after"] == "60"


def test_health_is_not_rate_limited() -> None:
    """Liveness checks must keep working when a client is being throttled."""
    with TestClient(_app(rate_limit=1)) as client:
        for _ in range(5):
            assert client.get("/health").status_code == 200
