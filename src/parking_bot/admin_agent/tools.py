"""Tools for the administrator's assistant.

Read-only apart from one: ``record_admin_decision`` is the single tool that changes anything,
and its description makes clear it must not be called without an explicit instruction. Keeping
the write surface to exactly one tool is what makes the assistant safe to hand a queue of live
bookings.
"""

from __future__ import annotations

from datetime import UTC, datetime

from langchain_core.tools import tool

from parking_bot.admin_agent.service import get_admin_service
from parking_bot.db import repository as repo
from parking_bot.db.database import session
from parking_bot.db.repository import LotNotFoundError
from parking_bot.escalation import store
from parking_bot.escalation.models import AdminDecision


@tool
def list_pending_approvals() -> str:
    """List the reservations currently waiting for a decision.

    Use this to answer "what is in the queue" or when the manager does not name a request.
    """
    pending = get_admin_service().pending()
    if not pending:
        return "Nothing is waiting for a decision."

    lines = []
    for item in pending:
        age = datetime.now(UTC) - item.request.created_at
        hours = age.total_seconds() / 3600
        lines.append(
            f"- {item.request.id} ({item.reservation.reference}): {item.customer}, "
            f"vehicle {item.reservation.plate}, {item.site_name}, "
            f"{item.reservation.starts_at:%d %b %H:%M} to "
            f"{item.reservation.ends_at:%d %b %H:%M}. "
            f"Recommendation: {item.request.recommendation}. Waiting {hours:.0f}h."
        )
    return f"{len(pending)} waiting:\n" + "\n".join(lines)


@tool
def explain_approval(request_id: str) -> str:
    """Explain why a reservation was flagged, and what the automated checks found.

    Args:
        request_id: The approval request id, e.g. AR-4H7KQ2.
    """
    item = get_admin_service().get(request_id.strip().upper())
    if item is None:
        return f"No approval request {request_id!r}. Use list_pending_approvals to see the queue."

    findings = (
        "\n".join(f"- {note}" for note in item.request.risk_notes) or "- No issues found."
    )
    delivery = (
        f"delivered {item.request.delivered_at:%Y-%m-%d %H:%M} UTC"
        if item.request.was_delivered
        else f"not delivered ({item.request.delivery_error or 'unknown reason'})"
    )
    return (
        f"{item.request.id} — status {item.request.status}, "
        f"recommendation {item.request.recommendation}, {delivery}.\n\n"
        f"Reservation {item.reservation.reference}: {item.customer}, "
        f"vehicle {item.reservation.plate}, {item.site_name}, "
        f"{item.reservation.starts_at:%Y-%m-%d %H:%M} to "
        f"{item.reservation.ends_at:%Y-%m-%d %H:%M}.\n\n"
        f"Findings:\n{findings}\n\n"
        f"Briefing sent to the manager:\n{item.request.briefing}"
    )


@tool
def show_request_history(request_id: str) -> str:
    """Show the audit trail for an approval request: who did what, and when.

    Args:
        request_id: The approval request id, e.g. AR-4H7KQ2.
    """
    events = get_admin_service().history(request_id.strip().upper())
    if not events:
        return f"No history for {request_id!r}."

    lines = [
        f"- {event.created_at:%Y-%m-%d %H:%M:%S} [{event.actor}] {event.kind}"
        + (f": {event.detail}" if event.detail else "")
        for event in events
    ]
    return f"History for {request_id.strip().upper()}:\n" + "\n".join(lines)


@tool
def check_site_load(site: str, starts_at: str, ends_at: str) -> str:
    """Count live reservations overlapping a period at a site.

    Use to sanity-check a capacity warning before approving.

    Args:
        site: Site name or code, e.g. "Central Plaza".
        starts_at: Start of the period, ISO 8601.
        ends_at: End of the period, ISO 8601.
    """
    from parking_bot.agent.tools import parse_datetime

    try:
        starts, ends = parse_datetime(starts_at), parse_datetime(ends_at)
    except ValueError as exc:
        return f"Could not read the period: {exc}"

    with session() as conn:
        try:
            lot = repo.resolve_lot(conn, site)
        except LotNotFoundError as exc:
            return f"Could not identify that site: {exc}"
        overlapping = repo.count_overlapping(conn, lot.code, starts, ends)

    ratio = overlapping / lot.total_spaces if lot.total_spaces else 0
    return (
        f"{lot.name}: {overlapping} live reservations overlap "
        f"{starts:%Y-%m-%d %H:%M}–{ends:%Y-%m-%d %H:%M}, "
        f"against {lot.total_spaces} spaces ({ratio:.0%} committed)."
    )


@tool
def find_reservations_for_vehicle(plate: str) -> str:
    """List every reservation held by one vehicle.

    Use to check whether a booking is a duplicate or whether a customer is over the limit.

    Args:
        plate: The vehicle registration, e.g. "AB12 CDE".
    """
    normalised = " ".join(plate.upper().split())
    with session() as conn:
        rows = conn.execute(
            """
            SELECT reference, lot_code, starts_at, ends_at, status
            FROM reservations WHERE plate = ? ORDER BY starts_at
            """,
            (normalised,),
        ).fetchall()

    if not rows:
        return f"No reservations for vehicle {normalised}."

    lines = [
        f"- {row['reference']} at {row['lot_code']}: "
        f"{row['starts_at'][:16].replace('T', ' ')} to "
        f"{row['ends_at'][:16].replace('T', ' ')} ({row['status']})"
        for row in rows
    ]
    return f"Reservations for {normalised}:\n" + "\n".join(lines)


@tool
def record_admin_decision(request_id: str, decision: str, note: str = "") -> str:
    """Record the manager's decision on an approval request.

    Only call this when the manager has clearly told you to approve or reject a specific
    request in this conversation. Never call it on your own judgement, and never to "tidy up"
    the queue. Read the decision back to the manager before calling it.

    Args:
        request_id: The approval request id, e.g. AR-4H7KQ2.
        decision: Either "approved" or "rejected".
        note: The manager's reason, in their words, if they gave one.
    """
    normalised = decision.strip().lower()
    if normalised in ("approve", "approved", "yes"):
        normalised = "approved"
    elif normalised in ("reject", "rejected", "refuse", "no"):
        normalised = "rejected"
    else:
        return (
            f"{decision!r} is not a decision I can record. "
            "Use 'approved' or 'rejected', or ask the manager to be explicit."
        )

    service = get_admin_service()
    item = service.get(request_id.strip().upper())
    if item is None:
        return f"No approval request {request_id!r}."
    if not item.request.is_open:
        return (
            f"{item.request.id} is already {item.request.status} and cannot be decided again."
        )

    resolution = service.resolve(
        item.request.id,
        AdminDecision(decision=normalised, note=note),  # type: ignore[arg-type]
        decided_by="administrator (via assistant)",
    )
    return (
        f"Recorded: {item.request.id} {resolution.decision.decision}. "
        f"Reservation {item.reservation.reference} is now "
        f"{resolution.reservation_status}. The customer has been notified."
    )


@tool
def summarise_queue_health() -> str:
    """Report how the approval queue is doing: volume, age, and any delivery failures.

    Use when the manager asks a general question about the queue rather than about one booking.
    """
    with session() as conn:
        pending = store.list_requests(conn, status="pending", limit=500)
        approved = store.list_requests(conn, status="approved", limit=500)
        rejected = store.list_requests(conn, status="rejected", limit=500)
        expired = store.list_requests(conn, status="expired", limit=500)

    undelivered = [request for request in pending if not request.was_delivered]
    now = datetime.now(UTC)
    oldest = min((request.created_at for request in pending), default=None)
    oldest_hours = (now - oldest).total_seconds() / 3600 if oldest else 0

    lines = [
        f"Pending: {len(pending)}",
        f"Approved: {len(approved)}, rejected: {len(rejected)}, expired: {len(expired)}",
    ]
    if pending:
        lines.append(f"Oldest waiting: {oldest_hours:.0f}h")
    if undelivered:
        ids = ", ".join(request.id for request in undelivered[:5])
        lines.append(
            f"Delivery failed for {len(undelivered)}: {ids}. "
            "These are still actionable in the admin panel."
        )
    return "\n".join(lines)


ADMIN_TOOLS = [
    list_pending_approvals,
    explain_approval,
    show_request_history,
    check_site_load,
    find_reservations_for_vehicle,
    summarise_queue_health,
    record_admin_decision,
]
