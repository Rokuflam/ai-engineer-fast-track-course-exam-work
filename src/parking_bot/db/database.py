"""SQLite connection handling, schema creation and seeding."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from parking_bot.config import get_settings

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"
SEED_PATH = PACKAGE_ROOT / "data" / "dynamic_seed.json"


def connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Open a connection with row access by name and foreign keys enforced.

    Pass ``":memory:"`` for a throwaway database (used by the test suite).
    """
    if db_path is None:
        db_path = get_settings().sqlite_path
    if db_path != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def session(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    """Connection context manager that commits on success and rolls back on error."""
    conn = connect(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


#: Columns added after the first release. ``CREATE TABLE IF NOT EXISTS`` will not add a column
#: to a table that already exists, so a database created by an earlier version needs them
#: applied explicitly. Additive and nullable only -- anything destructive should be a real
#: migration tool, not this.
_ADDED_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("approval_requests", "ledger_written_at", "TEXT"),
    ("approval_requests", "ledger_error", "TEXT"),
)


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    _apply_additive_migrations(conn)


def _apply_additive_migrations(conn: sqlite3.Connection) -> list[str]:
    """Add any columns missing from an existing database. Returns what was added."""
    applied: list[str] = []
    for table, column, column_type in _ADDED_COLUMNS:
        existing = {
            row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if not existing:
            continue  # table not created yet; the schema script will make it
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {column_type}")
            applied.append(f"{table}.{column}")
    if applied:
        conn.commit()
    return applied


def seed(conn: sqlite3.Connection, seed_path: Path | None = None) -> dict[str, int]:
    """Load reference data. Idempotent: re-seeding replaces rows rather than duplicating.

    Reservations are never touched -- seeding a live database must not destroy bookings.
    """
    data = json.loads((seed_path or SEED_PATH).read_text(encoding="utf-8"))
    now = datetime.now(UTC).isoformat()
    counts: dict[str, int] = {}

    lots = data["parking_lots"]
    conn.executemany(
        """
        INSERT INTO parking_lots
            (code, name, address, latitude, longitude, total_spaces, height_limit_m, is_covered)
        VALUES
            (:code, :name, :address, :latitude, :longitude, :total_spaces, :height_limit_m,
             :is_covered)
        ON CONFLICT(code) DO UPDATE SET
            name           = excluded.name,
            address        = excluded.address,
            latitude       = excluded.latitude,
            longitude      = excluded.longitude,
            total_spaces   = excluded.total_spaces,
            height_limit_m = excluded.height_limit_m,
            is_covered     = excluded.is_covered
        """,
        lots,
    )
    counts["parking_lots"] = len(lots)

    rows = [{**row, "updated_at": row.get("updated_at", now)} for row in data["availability"]]
    conn.executemany(
        """
        INSERT INTO availability
            (lot_code, available_spaces, accessible_available, ev_available, updated_at)
        VALUES
            (:lot_code, :available_spaces, :accessible_available, :ev_available, :updated_at)
        ON CONFLICT(lot_code) DO UPDATE SET
            available_spaces     = excluded.available_spaces,
            accessible_available = excluded.accessible_available,
            ev_available         = excluded.ev_available,
            updated_at           = excluded.updated_at
        """,
        rows,
    )
    counts["availability"] = len(rows)

    hours = [
        {
            "lot_code": row["lot_code"],
            "day_of_week": row["day_of_week"],
            "opens": row.get("opens"),
            "closes": row.get("closes"),
            "is_24h": row.get("is_24h", 0),
            "is_closed": row.get("is_closed", 0),
        }
        for row in data["opening_hours"]
    ]
    conn.executemany(
        """
        INSERT INTO opening_hours (lot_code, day_of_week, opens, closes, is_24h, is_closed)
        VALUES (:lot_code, :day_of_week, :opens, :closes, :is_24h, :is_closed)
        ON CONFLICT(lot_code, day_of_week) DO UPDATE SET
            opens     = excluded.opens,
            closes    = excluded.closes,
            is_24h    = excluded.is_24h,
            is_closed = excluded.is_closed
        """,
        hours,
    )
    counts["opening_hours"] = len(hours)

    tariffs = [
        {
            "lot_code": row["lot_code"],
            "tariff_type": row["tariff_type"],
            "amount": row["amount"],
            "currency": row.get("currency", "GBP"),
            "notes": row.get("notes"),
        }
        for row in data["tariffs"]
    ]
    conn.executemany(
        """
        INSERT INTO tariffs (lot_code, tariff_type, amount, currency, notes)
        VALUES (:lot_code, :tariff_type, :amount, :currency, :notes)
        ON CONFLICT(lot_code, tariff_type) DO UPDATE SET
            amount   = excluded.amount,
            currency = excluded.currency,
            notes    = excluded.notes
        """,
        tariffs,
    )
    counts["tariffs"] = len(tariffs)

    return counts


def init_db(db_path: Path | str | None = None, *, with_seed: bool = True) -> dict[str, int]:
    """Create the schema and (by default) load reference data. Safe to run repeatedly."""
    with session(db_path) as conn:
        create_schema(conn)
        return seed(conn) if with_seed else {}
