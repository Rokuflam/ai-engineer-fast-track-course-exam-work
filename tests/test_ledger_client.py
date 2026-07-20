from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pytest

from parking_bot.ledger.client import (
    DirectLedgerClient,
    DisabledLedgerClient,
    LedgerUnavailableError,
    McpLedgerClient,
    _payload,
    build_client,
    get_ledger_client,
    reset_ledger_client,
    set_ledger_client,
)
from parking_bot.ledger.models import LedgerEntry
from parking_bot.ledger.store import LedgerError, LedgerStore

START = datetime(2026, 8, 14, 9, 0)


def _entry(reference: str = "PK-ABC234") -> LedgerEntry:
    return LedgerEntry(
        reference=reference,
        name="Ada Lovelace",
        car_number="AB12 CDE",
        starts_at=START,
        ends_at=START + timedelta(hours=8),
        approved_at=datetime(2026, 8, 1, 12, 34, 56),
    )


@pytest.fixture
def store(tmp_path: Path) -> LedgerStore:
    root = tmp_path / "ledger"
    return LedgerStore(root / "confirmed.txt", root=root)


# --- direct backend -----------------------------------------------------------------


def test_direct_client_writes_through_to_the_store(store: LedgerStore) -> None:
    result = DirectLedgerClient(store).record(_entry())

    assert result.written
    assert len(store.read()) == 1


def test_direct_client_is_idempotent(store: LedgerStore) -> None:
    client = DirectLedgerClient(store)
    client.record(_entry())

    assert client.record(_entry()).duplicate


def test_direct_client_reports_health(store: LedgerStore) -> None:
    health = DirectLedgerClient(store).health()

    assert health["ok"] is True
    assert health["backend"] == "direct"


def test_a_store_failure_becomes_an_unavailable_error(store: LedgerStore, monkeypatch) -> None:
    """The caller needs one exception type to decide whether to queue a retry."""

    def explode(entry):
        raise LedgerError("disk full")

    monkeypatch.setattr(store, "append", explode)

    with pytest.raises(LedgerUnavailableError, match="disk full"):
        DirectLedgerClient(store).record(_entry())


# --- disabled backend ---------------------------------------------------------------


def test_disabled_client_writes_nothing_and_says_so() -> None:
    result = DisabledLedgerClient().record(_entry())

    assert not result.written
    assert "disabled" in result.detail


def test_disabled_client_is_healthy() -> None:
    assert DisabledLedgerClient().health()["ok"] is True


# --- factory ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("backend", "expected"),
    [("direct", "direct"), ("off", "off"), ("stdio", "mcp-stdio"), ("http", "mcp-http")],
)
def test_the_factory_builds_each_backend(backend: str, expected: str) -> None:
    assert build_client(backend).name == expected


def test_an_unknown_backend_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown LEDGER_BACKEND"):
        build_client("carrier-pigeon")


def test_the_default_client_is_cached_and_resettable() -> None:
    first = get_ledger_client()
    assert get_ledger_client() is first

    reset_ledger_client()
    assert get_ledger_client() is not first


def test_set_ledger_client_installs_an_explicit_instance(store: LedgerStore) -> None:
    client = DirectLedgerClient(store)
    set_ledger_client(client)

    assert get_ledger_client() is client


# --- MCP result parsing -------------------------------------------------------------


class _Block:
    def __init__(self, text: str) -> None:
        self.text = text


class _Result:
    def __init__(self, structured=None, content=None) -> None:
        self.structuredContent = structured
        self.content = content or []


def test_structured_content_is_preferred() -> None:
    assert _payload(_Result(structured={"written": True, "reference": "PK-A"}))["written"] is True


def test_a_single_key_wrapper_is_unwrapped() -> None:
    """FastMCP wraps a bare return value under "result"."""
    assert _payload(_Result(structured={"result": {"written": True}})) == {"written": True}


def test_text_content_is_parsed_when_there_is_no_structured_output() -> None:
    payload = _payload(_Result(content=[_Block('{"written": false, "error": "nope"}')]))

    assert payload["error"] == "nope"


def test_unparseable_content_yields_an_error() -> None:
    assert "error" in _payload(_Result(content=[_Block("not json")]))


def test_an_empty_result_yields_an_error() -> None:
    assert "error" in _payload(_Result())


# --- MCP client failure handling ----------------------------------------------------


def test_an_unreachable_stdio_server_raises_unavailable() -> None:
    """A server that cannot start must look like an outage, not a validation failure."""
    client = McpLedgerClient(
        transport="stdio", command=["python", "-c", "raise SystemExit(1)"], timeout=10
    )

    with pytest.raises(LedgerUnavailableError):
        client.record(_entry())

    client.close()


def test_closing_a_client_that_never_started_is_safe() -> None:
    McpLedgerClient(transport="stdio").close()


def test_a_validation_error_from_the_server_is_a_result_not_an_outage(monkeypatch) -> None:
    """A bad entry fails identically on retry, so it must not be queued as retryable."""
    client = McpLedgerClient(transport="stdio")
    monkeypatch.setattr(
        client, "_submit", lambda work: _Result(structured={"error": "name: must not be blank"})
    )

    result = client.record(_entry())

    assert not result.written
    assert "must not be blank" in result.detail


def test_health_never_raises(monkeypatch) -> None:
    client = McpLedgerClient(transport="stdio")

    def explode(work):
        raise RuntimeError("connection reset")

    monkeypatch.setattr(client, "_submit", explode)

    health = client.health()

    assert health["ok"] is False
    assert "connection reset" in health["detail"]
