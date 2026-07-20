"""Approval to ledger: the third leg of the loop.

Once the administrator approves, the reservation must reach the ledger file -- and a failure
on that leg must never undo an approval the customer has already been told about.
"""

from __future__ import annotations

import pytest

from parking_bot.admin_agent.service import AdminService
from parking_bot.db.database import session
from parking_bot.escalation import store
from parking_bot.escalation.models import AdminDecision
from parking_bot.ledger.client import LedgerUnavailableError
from parking_bot.ledger.models import LedgerResult
from parking_bot.ledger.store import LedgerStore


class BrokenLedgerClient:
    """A ledger that is always down."""

    name = "broken"

    def record(self, entry):
        raise LedgerUnavailableError("ledger server unreachable")

    def health(self):
        return {"backend": self.name, "ok": False}

    def close(self):
        return None


class RefusingLedgerClient:
    """A ledger that rejects the entry. Not retryable: it will fail the same way next time."""

    name = "refusing"

    def record(self, entry):
        return LedgerResult(
            written=False, reference=entry.reference, line="", detail="name: must not be blank"
        )

    def health(self):
        return {"backend": self.name, "ok": True}

    def close(self):
        return None


def _approve(service: AdminService, reservation, note: str = ""):
    request = service.escalate(reservation.reference)
    return service.resolve(
        request.id, AdminDecision(decision="approved", note=note), decided_by="Dana"
    ), request


# --- the happy path ------------------------------------------------------------------


def test_approval_writes_the_reservation_to_the_ledger(
    admin_service, reservation, ledger_store: LedgerStore
) -> None:
    resolution, _ = _approve(admin_service, reservation)

    assert resolution.recorded_in_ledger
    lines = ledger_store.read()
    assert len(lines) == 1
    assert lines[0].startswith("Ada Lovelace | AB12 CDE | ")
    assert lines[0].count(" | ") == 3


def test_the_ledger_line_carries_the_approval_time(
    admin_service, reservation, ledger_store: LedgerStore
) -> None:
    _approve(admin_service, reservation)

    assert ledger_store.read()[0].endswith(" UTC")


def test_a_successful_write_is_recorded_against_the_request(
    admin_service, reservation
) -> None:
    _, request = _approve(admin_service, reservation)

    with session() as conn:
        stored = store.get_request(conn, request.id)

    assert stored.ledger_written_at is not None
    assert stored.ledger_error is None
    assert not stored.needs_ledger_write


def test_the_write_is_in_the_audit_trail(admin_service, reservation) -> None:
    _, request = _approve(admin_service, reservation)

    kinds = [event.kind for event in admin_service.history(request.id)]

    assert "ledger_written" in kinds


def test_a_rejection_writes_nothing(admin_service, reservation, ledger_store) -> None:
    """Only confirmed reservations belong in the ledger."""
    request = admin_service.escalate(reservation.reference)

    resolution = admin_service.resolve(
        request.id, AdminDecision(decision="rejected"), decided_by="Dana"
    )

    assert resolution.ledger is None
    assert ledger_store.read() == []


# --- failure must not undo the approval ----------------------------------------------


def test_a_ledger_outage_does_not_undo_the_approval(
    seeded_file_db, inbox, reservation
) -> None:
    """The manager approved it and the customer was told. That stays true."""
    from tests.conftest import TemplateOnlyAgent

    service = AdminService(
        agent=TemplateOnlyAgent(), channel=inbox, ledger=BrokenLedgerClient()
    )
    resolution, request = _approve(service, reservation)

    assert resolution.applied
    assert resolution.reservation_status == "confirmed"
    assert not resolution.recorded_in_ledger

    from parking_bot.db import repository as repo

    with session() as conn:
        assert repo.get_reservation(conn, reservation.reference).status == "confirmed"
        assert store.get_request(conn, request.id).needs_ledger_write


def test_an_outage_is_recorded_for_retry(seeded_file_db, inbox, reservation) -> None:
    from tests.conftest import TemplateOnlyAgent

    service = AdminService(
        agent=TemplateOnlyAgent(), channel=inbox, ledger=BrokenLedgerClient()
    )
    _, request = _approve(service, reservation)

    with session() as conn:
        stored = store.get_request(conn, request.id)

    assert "unreachable" in stored.ledger_error
    assert "ledger_failed" in [e.kind for e in service.history(request.id)]


def test_a_refused_entry_is_recorded_as_failed(seeded_file_db, inbox, reservation) -> None:
    from tests.conftest import TemplateOnlyAgent

    service = AdminService(
        agent=TemplateOnlyAgent(), channel=inbox, ledger=RefusingLedgerClient()
    )
    _, request = _approve(service, reservation)

    with session() as conn:
        assert store.get_request(conn, request.id).needs_ledger_write


# --- retry ---------------------------------------------------------------------------


def test_retry_picks_up_an_outstanding_write(
    seeded_file_db, inbox, reservation, ledger_store: LedgerStore
) -> None:
    from parking_bot.ledger.client import DirectLedgerClient
    from tests.conftest import TemplateOnlyAgent

    service = AdminService(
        agent=TemplateOnlyAgent(), channel=inbox, ledger=BrokenLedgerClient()
    )
    _, request = _approve(service, reservation)
    assert ledger_store.read() == []

    # The ledger comes back.
    service._ledger = DirectLedgerClient(ledger_store)
    results = service.retry_pending_ledger_writes()

    assert len(results) == 1
    assert results[0].written
    assert len(ledger_store.read()) == 1
    with session() as conn:
        assert not store.get_request(conn, request.id).needs_ledger_write


def test_retry_is_idempotent(admin_service, reservation, ledger_store: LedgerStore) -> None:
    """Retrying a reservation already written must not add a second line."""
    _approve(admin_service, reservation)

    admin_service.retry_pending_ledger_writes()
    admin_service.retry_pending_ledger_writes()

    assert len(ledger_store.read()) == 1


def test_retry_with_nothing_outstanding_does_nothing(admin_service, reservation) -> None:
    _approve(admin_service, reservation)

    assert admin_service.retry_pending_ledger_writes() == []


def test_only_approved_requests_are_retried(admin_service, reservation) -> None:
    request = admin_service.escalate(reservation.reference)
    admin_service.resolve(request.id, AdminDecision(decision="rejected"), decided_by="Dana")

    with session() as conn:
        assert store.list_pending_ledger_writes(conn) == []


# --- health ---------------------------------------------------------------------------


def test_ledger_health_reports_the_backend(admin_service) -> None:
    health = admin_service.ledger_health()

    assert health["ok"] is True
    assert health["backend"] == "direct"


def test_ledger_health_never_raises(seeded_file_db, inbox) -> None:
    class Exploding:
        name = "exploding"

        def health(self):
            raise RuntimeError("boom")

    from tests.conftest import TemplateOnlyAgent

    service = AdminService(agent=TemplateOnlyAgent(), channel=inbox, ledger=Exploding())

    assert service.ledger_health()["ok"] is False


# --- migration ------------------------------------------------------------------------


def test_the_ledger_columns_are_added_to_an_existing_database(tmp_path) -> None:
    """A database created before this feature must gain the columns, not blow up."""
    import sqlite3

    from parking_bot.db.database import _apply_additive_migrations, create_schema

    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    create_schema(connection)

    connection.execute("ALTER TABLE approval_requests DROP COLUMN ledger_written_at")
    applied = _apply_additive_migrations(connection)

    assert "approval_requests.ledger_written_at" in applied
    columns = {
        row["name"] for row in connection.execute("PRAGMA table_info(approval_requests)")
    }
    assert "ledger_written_at" in columns
    connection.close()


def test_migrations_are_idempotent(conn) -> None:
    from parking_bot.db.database import _apply_additive_migrations

    assert _apply_additive_migrations(conn) == []


@pytest.mark.parametrize("backend", ["direct", "off"])
def test_the_service_works_with_each_lightweight_backend(
    seeded_file_db, inbox, reservation, backend: str, ledger_store
) -> None:
    from parking_bot.ledger.client import build_client
    from tests.conftest import TemplateOnlyAgent

    client = (
        build_client("off")
        if backend == "off"
        else __import__(
            "parking_bot.ledger.client", fromlist=["DirectLedgerClient"]
        ).DirectLedgerClient(ledger_store)
    )
    service = AdminService(agent=TemplateOnlyAgent(), channel=inbox, ledger=client)

    resolution, _ = _approve(service, reservation)

    assert resolution.applied  # the approval succeeds either way
    assert len(ledger_store.read()) == (1 if backend == "direct" else 0)
