"""Persistence for the escalation hand-off.

Deliberately dumb: it stores and retrieves, and never decides anything or talks to a channel.
The orchestration lives in :mod:`parking_bot.admin_agent.service`, which is what makes both
sides testable in isolation.
"""

from __future__ import annotations

import json
import secrets
import sqlite3
from datetime import UTC, datetime, timedelta

from parking_bot.escalation.models import (
    Actor,
    AdminDecision,
    ApprovalRequest,
    ApprovalStatus,
    CustomerNotification,
    EscalationEvent,
    Recommendation,
)

_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no I/O/0/1

#: How long an administrator has before a request is treated as stale.
DEFAULT_TTL_HOURS = 24


class DuplicateEscalationError(RuntimeError):
    """Raised when a reservation already has an open approval request."""


def generate_request_id() -> str:
    return "AR-" + "".join(secrets.choice(_ALPHABET) for _ in range(6))


def _now() -> datetime:
    return datetime.now(UTC)


def _dt(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def _row_to_request(row: sqlite3.Row) -> ApprovalRequest:
    return ApprovalRequest(
        id=row["id"],
        reservation_reference=row["reservation_reference"],
        status=row["status"],
        channel=row["channel"],
        briefing=row["briefing"],
        recommendation=row["recommendation"],
        risk_notes=json.loads(row["risk_notes"]) if row["risk_notes"] else [],
        delivered_at=_dt(row["delivered_at"]),
        delivery_error=row["delivery_error"],
        decided_by=row["decided_by"],
        decision_note=row["decision_note"],
        raw_reply=row["raw_reply"],
        decided_at=_dt(row["decided_at"]),
        expires_at=_dt(row["expires_at"]),
        ledger_written_at=_dt(row["ledger_written_at"]),
        ledger_error=row["ledger_error"],
        created_at=_dt(row["created_at"]),  # type: ignore[arg-type]
        updated_at=_dt(row["updated_at"]),  # type: ignore[arg-type]
    )


# --- approval requests -------------------------------------------------------------


def create_request(
    conn: sqlite3.Connection,
    *,
    reservation_reference: str,
    channel: str,
    briefing: str,
    recommendation: Recommendation,
    risk_notes: list[str] | None = None,
    ttl_hours: int = DEFAULT_TTL_HOURS,
) -> ApprovalRequest:
    """Open an approval request.

    A partial unique index in the schema allows only one open request per reservation, so a
    retried submission raises rather than quietly notifying the administrator twice.
    """
    now = _now()
    request_id = generate_request_id()

    try:
        conn.execute(
            """
            INSERT INTO approval_requests
                (id, reservation_reference, status, channel, briefing, recommendation,
                 risk_notes, expires_at, created_at, updated_at)
            VALUES (?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                request_id,
                reservation_reference,
                channel,
                briefing,
                recommendation,
                json.dumps(risk_notes or []),
                (now + timedelta(hours=ttl_hours)).isoformat(),
                now.isoformat(),
                now.isoformat(),
            ),
        )
    except sqlite3.IntegrityError as exc:
        existing = get_open_request_for(conn, reservation_reference)
        if existing is not None:
            raise DuplicateEscalationError(
                f"{reservation_reference} already has an open approval request ({existing.id})"
            ) from exc
        raise

    conn.commit()
    return get_request(conn, request_id)  # type: ignore[return-value]


def get_request(conn: sqlite3.Connection, request_id: str) -> ApprovalRequest | None:
    row = conn.execute(
        "SELECT * FROM approval_requests WHERE id = ?", (request_id,)
    ).fetchone()
    return _row_to_request(row) if row else None


def get_open_request_for(
    conn: sqlite3.Connection, reservation_reference: str
) -> ApprovalRequest | None:
    row = conn.execute(
        """
        SELECT * FROM approval_requests
        WHERE reservation_reference = ? AND status = 'pending'
        """,
        (reservation_reference,),
    ).fetchone()
    return _row_to_request(row) if row else None


def get_request_for_reservation(
    conn: sqlite3.Connection, reservation_reference: str
) -> ApprovalRequest | None:
    """Most recent request for a reservation, open or not."""
    row = conn.execute(
        """
        SELECT * FROM approval_requests
        WHERE reservation_reference = ?
        ORDER BY created_at DESC LIMIT 1
        """,
        (reservation_reference,),
    ).fetchone()
    return _row_to_request(row) if row else None


def list_requests(
    conn: sqlite3.Connection,
    *,
    status: ApprovalStatus | None = None,
    limit: int = 100,
) -> list[ApprovalRequest]:
    if status:
        rows = conn.execute(
            "SELECT * FROM approval_requests WHERE status = ? ORDER BY created_at DESC LIMIT ?",
            (status, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM approval_requests ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [_row_to_request(row) for row in rows]


def mark_delivered(conn: sqlite3.Connection, request_id: str) -> None:
    now = _now().isoformat()
    conn.execute(
        """
        UPDATE approval_requests
        SET delivered_at = ?, delivery_error = NULL, updated_at = ?
        WHERE id = ?
        """,
        (now, now, request_id),
    )
    conn.commit()


def mark_delivery_failed(conn: sqlite3.Connection, request_id: str, error: str) -> None:
    """Record a failed send without closing the request.

    The reservation stays pending and the request stays open: a mail server being down is not
    a decision, and the administrator can still act through the admin panel.

    ``delivered_at`` is cleared as well as the error being set, so the two fields can never
    disagree. ``delivered_at`` means "the administrator has this", and after a failed attempt
    that is no longer something we can claim.
    """
    now = _now().isoformat()
    conn.execute(
        """
        UPDATE approval_requests
        SET delivery_error = ?, delivered_at = NULL, updated_at = ?
        WHERE id = ?
        """,
        (error[:1000], now, request_id),
    )
    conn.commit()


def record_decision(
    conn: sqlite3.Connection,
    request_id: str,
    decision: AdminDecision,
    *,
    decided_by: str,
    raw_reply: str | None = None,
) -> ApprovalRequest:
    """Close a request. Only an open request may be decided.

    The guard is not ceremony: an approval arriving twice -- a resent email, a double-clicked
    button -- must not overwrite the first decision or re-confirm a cancelled reservation.
    """
    if not decision.is_actionable:
        raise ValueError(f"cannot record an unclear decision for {request_id}")

    current = get_request(conn, request_id)
    if current is None:
        raise LookupError(f"no approval request {request_id!r}")
    if not current.is_open:
        raise ValueError(
            f"{request_id} is already {current.status}; it cannot be decided again"
        )

    now = _now().isoformat()
    conn.execute(
        """
        UPDATE approval_requests
        SET status = ?, decided_by = ?, decision_note = ?, raw_reply = ?,
            decided_at = ?, updated_at = ?
        WHERE id = ? AND status = 'pending'
        """,
        (decision.decision, decided_by, decision.note or None, raw_reply, now, now, request_id),
    )
    conn.commit()
    return get_request(conn, request_id)  # type: ignore[return-value]


def mark_ledger_written(conn: sqlite3.Connection, request_id: str) -> None:
    now = _now().isoformat()
    conn.execute(
        """
        UPDATE approval_requests
        SET ledger_written_at = ?, ledger_error = NULL, updated_at = ?
        WHERE id = ?
        """,
        (now, now, request_id),
    )
    conn.commit()


def mark_ledger_failed(conn: sqlite3.Connection, request_id: str, error: str) -> None:
    """Record that the ledger write did not happen, leaving the request eligible for retry."""
    conn.execute(
        "UPDATE approval_requests SET ledger_error = ?, updated_at = ? WHERE id = ?",
        (error[:1000], _now().isoformat(), request_id),
    )
    conn.commit()


def list_pending_ledger_writes(
    conn: sqlite3.Connection, *, limit: int = 100
) -> list[ApprovalRequest]:
    """Approved requests whose ledger entry is still outstanding.

    Driven off ``ledger_written_at`` rather than off ``ledger_error`` so that a write which
    never got as far as reporting an error -- a crash between the decision and the call -- is
    still picked up.
    """
    rows = conn.execute(
        """
        SELECT * FROM approval_requests
        WHERE status = 'approved' AND ledger_written_at IS NULL
        ORDER BY decided_at LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [_row_to_request(row) for row in rows]


def expire_stale(conn: sqlite3.Connection, *, now: datetime | None = None) -> list[str]:
    """Close requests whose deadline has passed. Returns the ids that were expired."""
    moment = (now or _now()).isoformat()
    rows = conn.execute(
        "SELECT id FROM approval_requests WHERE status = 'pending' AND expires_at < ?",
        (moment,),
    ).fetchall()
    ids = [row["id"] for row in rows]
    if ids:
        conn.executemany(
            "UPDATE approval_requests SET status = 'expired', updated_at = ? WHERE id = ?",
            [(moment, request_id) for request_id in ids],
        )
        conn.commit()
    return ids


# --- audit trail -------------------------------------------------------------------


def log_event(
    conn: sqlite3.Connection,
    request_id: str,
    *,
    actor: Actor,
    kind: str,
    detail: str | None = None,
) -> None:
    conn.execute(
        """
        INSERT INTO escalation_events (request_id, actor, kind, detail, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (request_id, actor, kind, detail, _now().isoformat()),
    )
    conn.commit()


def list_events(conn: sqlite3.Connection, request_id: str) -> list[EscalationEvent]:
    rows = conn.execute(
        "SELECT * FROM escalation_events WHERE request_id = ? ORDER BY id",
        (request_id,),
    ).fetchall()
    return [
        EscalationEvent(
            id=row["id"],
            request_id=row["request_id"],
            actor=row["actor"],
            kind=row["kind"],
            detail=row["detail"],
            created_at=_dt(row["created_at"]),  # type: ignore[arg-type]
        )
        for row in rows
    ]


# --- customer notifications --------------------------------------------------------


def queue_customer_notification(
    conn: sqlite3.Connection, reservation_reference: str, message: str
) -> CustomerNotification:
    cursor = conn.execute(
        """
        INSERT INTO customer_notifications (reservation_reference, message, created_at)
        VALUES (?, ?, ?)
        """,
        (reservation_reference, message, _now().isoformat()),
    )
    conn.commit()
    row = conn.execute(
        "SELECT * FROM customer_notifications WHERE id = ?", (cursor.lastrowid,)
    ).fetchone()
    return _row_to_notification(row)


def list_customer_notifications(
    conn: sqlite3.Connection,
    reservation_reference: str,
    *,
    undelivered_only: bool = False,
) -> list[CustomerNotification]:
    query = "SELECT * FROM customer_notifications WHERE reservation_reference = ?"
    if undelivered_only:
        query += " AND delivered_at IS NULL"
    rows = conn.execute(query + " ORDER BY id", (reservation_reference,)).fetchall()
    return [_row_to_notification(row) for row in rows]


def mark_notification_delivered(conn: sqlite3.Connection, notification_id: int) -> None:
    conn.execute(
        "UPDATE customer_notifications SET delivered_at = ? WHERE id = ?",
        (_now().isoformat(), notification_id),
    )
    conn.commit()


def _row_to_notification(row: sqlite3.Row) -> CustomerNotification:
    return CustomerNotification(
        id=row["id"],
        reservation_reference=row["reservation_reference"],
        message=row["message"],
        created_at=_dt(row["created_at"]),  # type: ignore[arg-type]
        delivered_at=_dt(row["delivered_at"]),
    )
