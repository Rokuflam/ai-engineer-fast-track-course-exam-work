"""A real MCP round trip, over a real stdio connection to a real subprocess.

Everything else stubs the seam somewhere. This test does not: it spawns the server, speaks the
protocol, and reads the file it wrote. It is the test that would have caught the environment
bug where the child process silently used its default ledger path instead of the configured
one, because every unit-level test passed while the file went to the wrong place.

It costs a couple of seconds. That is worth paying on every run for the one test that proves
the MCP integration actually works.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from parking_bot.ledger.client import McpLedgerClient
from parking_bot.ledger.models import LedgerEntry

START = datetime(2026, 8, 14, 9, 0)
TIMEOUT = 60.0


def _entry(reference: str = "PK-ABC234", name: str = "Ada Lovelace") -> LedgerEntry:
    return LedgerEntry(
        reference=reference,
        name=name,
        car_number="AB12 CDE",
        starts_at=START,
        ends_at=START + timedelta(hours=8),
        approved_at=datetime(2026, 8, 1, 12, 34, 56),
    )


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A client wired to a server that writes inside this test's own directory."""
    from parking_bot.config import get_settings

    root = tmp_path / "ledger"
    monkeypatch.setenv("LEDGER_ROOT", str(root))
    monkeypatch.setenv("LEDGER_PATH", str(root / "confirmed.txt"))
    get_settings.cache_clear()

    connection = McpLedgerClient(
        transport="stdio",
        command=[sys.executable, "-m", "mcp_server.server"],
        timeout=TIMEOUT,
    )
    yield connection, root / "confirmed.txt"
    connection.close()


def test_a_reservation_survives_the_full_round_trip(client) -> None:
    connection, ledger_path = client

    result = connection.record(_entry())

    assert result.written is True
    assert ledger_path.exists(), "the server wrote somewhere other than the configured path"
    assert ledger_path.read_text(encoding="utf-8").strip() == (
        "Ada Lovelace | AB12 CDE | "
        "2026-08-14 09:00 to 2026-08-14 17:00 | 2026-08-01 12:34:56 UTC"
    )


def test_the_configured_path_reaches_the_child_process(client) -> None:
    """The MCP SDK scrubs the child's environment, so our settings must be passed explicitly."""
    connection, ledger_path = client

    health = connection.health()

    assert health["ok"] is True
    assert Path(health["path"]) == ledger_path


def test_writing_twice_over_the_wire_is_idempotent(client) -> None:
    connection, ledger_path = client

    first = connection.record(_entry())
    second = connection.record(_entry())

    assert first.written and not first.duplicate
    assert second.duplicate and not second.written
    assert len(ledger_path.read_text(encoding="utf-8").strip().splitlines()) == 1


def test_several_reservations_accumulate(client) -> None:
    connection, ledger_path = client

    connection.record(_entry("PK-AAA111", "Ada Lovelace"))
    connection.record(_entry("PK-BBB222", "Grace Hopper"))

    lines = ledger_path.read_text(encoding="utf-8").strip().splitlines()

    assert len(lines) == 2
    assert lines[1].startswith("Grace Hopper")


def test_an_injected_name_is_refused_across_the_wire(client) -> None:
    """The validation boundary must hold when reached over the protocol, not just in-process."""
    connection, ledger_path = client

    # Sent as a raw tool call rather than through `record`, because LedgerEntry would reject
    # this locally. A hostile client would not be using our model, so the server has to be the
    # one that refuses it.
    async def work(session):
        return await session.call_tool(
            "record_confirmed_reservation",
            {
                "reference": "PK-EVIL01",
                "name": "Ada | ZZ99 ZZZ | forever",
                "car_number": "AB12 CDE",
                "starts_at": START.isoformat(),
                "ends_at": (START + timedelta(hours=8)).isoformat(),
                "approved_at": datetime(2026, 8, 1, 12).isoformat(),
            },
        )

    from parking_bot.ledger.client import _payload

    result = _payload(connection._submit(work))

    assert result.get("written") is False
    assert "separator" in result.get("error", "")
    assert not ledger_path.exists() or ledger_path.read_text(encoding="utf-8").strip() == ""


def test_the_client_reconnects_after_the_server_goes_away(client) -> None:
    """A dropped session must not leave the client permanently broken."""
    connection, ledger_path = client

    connection.record(_entry("PK-AAA111"))
    connection.close()  # simulate the server exiting

    connection.record(_entry("PK-BBB222"))  # must transparently start a new one

    assert len(ledger_path.read_text(encoding="utf-8").strip().splitlines()) == 2
