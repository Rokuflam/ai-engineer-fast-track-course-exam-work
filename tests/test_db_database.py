from __future__ import annotations

import sqlite3

import pytest

from parking_bot.db.database import create_schema, init_db, seed, session


def test_seed_loads_every_table(conn: sqlite3.Connection) -> None:
    counts = {
        table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        for table in ("parking_lots", "availability", "opening_hours", "tariffs")
    }

    assert counts["parking_lots"] == 3
    assert counts["availability"] == 3
    assert counts["opening_hours"] == 21  # three sites x seven days
    assert counts["tariffs"] > 0


def test_seeding_twice_does_not_duplicate(conn: sqlite3.Connection) -> None:
    before = conn.execute("SELECT COUNT(*) FROM parking_lots").fetchone()[0]

    seed(conn)

    assert conn.execute("SELECT COUNT(*) FROM parking_lots").fetchone()[0] == before


def test_reseeding_preserves_reservations(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        INSERT INTO reservations
            (reference, lot_code, first_name, last_name, plate, starts_at, ends_at,
             status, created_at, updated_at)
        VALUES ('PK-TEST01', 'RIVERSIDE', 'Ada', 'Lovelace', 'AB12 CDE',
                '2026-08-14T09:00', '2026-08-14T17:00', 'pending',
                '2026-08-01T00:00', '2026-08-01T00:00')
        """
    )

    seed(conn)

    assert conn.execute("SELECT COUNT(*) FROM reservations").fetchone()[0] == 1


def test_foreign_keys_are_enforced(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO reservations
                (reference, lot_code, first_name, last_name, plate, starts_at, ends_at,
                 status, created_at, updated_at)
            VALUES ('PK-BAD001', 'NO_SUCH_LOT', 'Ada', 'Lovelace', 'AB12 CDE',
                    '2026-08-14T09:00', '2026-08-14T17:00', 'pending',
                    '2026-08-01T00:00', '2026-08-01T00:00')
            """
        )


def test_status_check_constraint_rejects_unknown_status(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO reservations
                (reference, lot_code, first_name, last_name, plate, starts_at, ends_at,
                 status, created_at, updated_at)
            VALUES ('PK-BAD002', 'RIVERSIDE', 'Ada', 'Lovelace', 'AB12 CDE',
                    '2026-08-14T09:00', '2026-08-14T17:00', 'maybe',
                    '2026-08-01T00:00', '2026-08-01T00:00')
            """
        )


def test_create_schema_is_idempotent(empty_conn: sqlite3.Connection) -> None:
    create_schema(empty_conn)  # a second time must not raise
    create_schema(empty_conn)


def test_init_db_creates_a_usable_file_database() -> None:
    counts = init_db()

    assert counts["parking_lots"] == 3
    with session() as conn:
        assert conn.execute("SELECT COUNT(*) FROM tariffs").fetchone()[0] > 0


def test_session_rolls_back_on_error() -> None:
    init_db()

    with pytest.raises(RuntimeError), session() as conn:
        conn.execute("DELETE FROM parking_lots")
        raise RuntimeError("boom")

    with session() as conn:
        assert conn.execute("SELECT COUNT(*) FROM parking_lots").fetchone()[0] == 3
