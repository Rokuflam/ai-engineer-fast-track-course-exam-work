"""Queries over the dynamic data. The agent's tools call these, never raw SQL."""

from __future__ import annotations

import secrets
import sqlite3
from datetime import UTC, datetime

from parking_bot.db.models import (
    Availability,
    OpeningHours,
    ParkingLot,
    Reservation,
    ReservationRequest,
    ReservationStatus,
    Tariff,
)

_REFERENCE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no I/O/0/1


class LotNotFoundError(LookupError):
    """Raised when a lot cannot be resolved from user-supplied text."""


def _row_to_lot(row: sqlite3.Row) -> ParkingLot:
    return ParkingLot(
        code=row["code"],
        name=row["name"],
        address=row["address"],
        latitude=row["latitude"],
        longitude=row["longitude"],
        total_spaces=row["total_spaces"],
        height_limit_m=row["height_limit_m"],
        is_covered=bool(row["is_covered"]),
    )


def list_lots(conn: sqlite3.Connection) -> list[ParkingLot]:
    rows = conn.execute("SELECT * FROM parking_lots ORDER BY name").fetchall()
    return [_row_to_lot(row) for row in rows]


def get_lot(conn: sqlite3.Connection, code: str) -> ParkingLot | None:
    row = conn.execute("SELECT * FROM parking_lots WHERE code = ?", (code,)).fetchone()
    return _row_to_lot(row) if row else None


def resolve_lot(conn: sqlite3.Connection, query: str) -> ParkingLot:
    """Map free text ("riverside", "station north", "STATION_NORTH") onto a lot.

    The model picks the site from a customer's phrasing, so this has to tolerate partial and
    differently-punctuated names. An ambiguous match is an error rather than a coin flip.
    """
    needle = query.strip().lower().replace("_", " ").replace("-", " ")
    needle = " ".join(needle.split())
    if not needle:
        raise LotNotFoundError("no site name given")

    lots = list_lots(conn)

    def normalise(text: str) -> str:
        return " ".join(text.lower().replace("_", " ").replace("-", " ").split())

    for lot in lots:
        if needle in (normalise(lot.code), normalise(lot.name)):
            return lot

    partial = [lot for lot in lots if needle in normalise(lot.name)]
    if len(partial) == 1:
        return partial[0]
    if len(partial) > 1:
        names = ", ".join(lot.name for lot in partial)
        raise LotNotFoundError(f"{query!r} matches more than one site: {names}")

    # Last resort: any shared significant word ("plaza", "station").
    words = {word for word in needle.split() if len(word) > 3}
    scored = [
        (len(words & set(normalise(lot.name).split())), lot)
        for lot in lots
    ]
    best_score, best_lot = max(scored, key=lambda pair: pair[0])
    if best_score > 0 and sum(1 for score, _ in scored if score == best_score) == 1:
        return best_lot

    known = ", ".join(lot.name for lot in lots)
    raise LotNotFoundError(f"no site matches {query!r}. Known sites: {known}")


def get_availability(conn: sqlite3.Connection, lot_code: str) -> Availability | None:
    row = conn.execute("SELECT * FROM availability WHERE lot_code = ?", (lot_code,)).fetchone()
    if row is None:
        return None
    return Availability(
        lot_code=row["lot_code"],
        available_spaces=row["available_spaces"],
        accessible_available=row["accessible_available"],
        ev_available=row["ev_available"],
        updated_at=datetime.fromisoformat(row["updated_at"]),
    )


def set_availability(
    conn: sqlite3.Connection,
    lot_code: str,
    available_spaces: int,
    *,
    accessible_available: int = 0,
    ev_available: int = 0,
) -> Availability:
    """Overwrite the live count for a lot. Stands in for the real occupancy feed."""
    now = datetime.now(UTC)
    conn.execute(
        """
        INSERT INTO availability
            (lot_code, available_spaces, accessible_available, ev_available, updated_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(lot_code) DO UPDATE SET
            available_spaces     = excluded.available_spaces,
            accessible_available = excluded.accessible_available,
            ev_available         = excluded.ev_available,
            updated_at           = excluded.updated_at
        """,
        (lot_code, available_spaces, accessible_available, ev_available, now.isoformat()),
    )
    conn.commit()
    availability = get_availability(conn, lot_code)
    assert availability is not None  # just written
    return availability


def get_opening_hours(conn: sqlite3.Connection, lot_code: str) -> list[OpeningHours]:
    rows = conn.execute(
        "SELECT * FROM opening_hours WHERE lot_code = ? ORDER BY day_of_week",
        (lot_code,),
    ).fetchall()
    return [
        OpeningHours(
            lot_code=row["lot_code"],
            day_of_week=row["day_of_week"],
            opens=row["opens"],
            closes=row["closes"],
            is_24h=bool(row["is_24h"]),
            is_closed=bool(row["is_closed"]),
        )
        for row in rows
    ]


def get_tariffs(conn: sqlite3.Connection, lot_code: str) -> list[Tariff]:
    rows = conn.execute(
        "SELECT * FROM tariffs WHERE lot_code = ? ORDER BY tariff_type",
        (lot_code,),
    ).fetchall()
    return [
        Tariff(
            lot_code=row["lot_code"],
            tariff_type=row["tariff_type"],
            amount=row["amount"],
            currency=row["currency"],
            notes=row["notes"],
        )
        for row in rows
    ]


# --- reservations ------------------------------------------------------------------


def generate_reference() -> str:
    return "PK-" + "".join(secrets.choice(_REFERENCE_ALPHABET) for _ in range(6))


def _row_to_reservation(row: sqlite3.Row) -> Reservation:
    return Reservation(
        reference=row["reference"],
        lot_code=row["lot_code"],
        first_name=row["first_name"],
        last_name=row["last_name"],
        plate=row["plate"],
        starts_at=datetime.fromisoformat(row["starts_at"]),
        ends_at=datetime.fromisoformat(row["ends_at"]),
        status=row["status"],
        decision_note=row["decision_note"],
        created_at=datetime.fromisoformat(row["created_at"]),
        updated_at=datetime.fromisoformat(row["updated_at"]),
    )


def count_overlapping(
    conn: sqlite3.Connection,
    lot_code: str,
    starts_at: datetime,
    ends_at: datetime,
) -> int:
    """Live reservations at a lot whose period overlaps the requested one."""
    row = conn.execute(
        """
        SELECT COUNT(*) AS n FROM reservations
        WHERE lot_code = ?
          AND status IN ('pending', 'confirmed')
          AND starts_at < ?
          AND ends_at   > ?
        """,
        (lot_code, ends_at.isoformat(), starts_at.isoformat()),
    ).fetchone()
    return int(row["n"])


def create_reservation(conn: sqlite3.Connection, request: ReservationRequest) -> Reservation:
    """Persist a reservation with status ``pending``.

    Pending, not confirmed: a human approves it in a later stage of the project. Booking
    against an unknown lot is a programming error, so it raises rather than silently inserting.
    """
    if get_lot(conn, request.lot_code) is None:
        raise LotNotFoundError(f"unknown lot code {request.lot_code!r}")

    now = datetime.now(UTC)
    for _ in range(5):  # collision on a 6-character reference is vanishingly unlikely
        reference = generate_reference()
        try:
            conn.execute(
                """
                INSERT INTO reservations
                    (reference, lot_code, first_name, last_name, plate,
                     starts_at, ends_at, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
                """,
                (
                    reference,
                    request.lot_code,
                    request.first_name,
                    request.last_name,
                    request.plate,
                    request.starts_at.isoformat(),
                    request.ends_at.isoformat(),
                    now.isoformat(),
                    now.isoformat(),
                ),
            )
            break
        except sqlite3.IntegrityError:
            continue
    else:  # pragma: no cover - defensive
        raise RuntimeError("could not allocate a unique reservation reference")

    conn.commit()
    return get_reservation(conn, reference)  # type: ignore[return-value]


def get_reservation(conn: sqlite3.Connection, reference: str) -> Reservation | None:
    row = conn.execute(
        "SELECT * FROM reservations WHERE reference = ?", (reference,)
    ).fetchone()
    return _row_to_reservation(row) if row else None


def list_reservations(
    conn: sqlite3.Connection,
    *,
    status: ReservationStatus | None = None,
    limit: int = 100,
) -> list[Reservation]:
    if status:
        rows = conn.execute(
            "SELECT * FROM reservations WHERE status = ? ORDER BY created_at DESC LIMIT ?",
            (status, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM reservations ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [_row_to_reservation(row) for row in rows]


def set_reservation_status(
    conn: sqlite3.Connection,
    reference: str,
    status: ReservationStatus,
    *,
    note: str | None = None,
) -> Reservation:
    """Move a reservation to a new status. Used by the admin approval flow."""
    cursor = conn.execute(
        "UPDATE reservations SET status = ?, decision_note = ?, updated_at = ? WHERE reference = ?",
        (status, note, datetime.now(UTC).isoformat(), reference),
    )
    if cursor.rowcount == 0:
        raise LookupError(f"no reservation with reference {reference!r}")
    conn.commit()
    return get_reservation(conn, reference)  # type: ignore[return-value]
