"""Deterministic checks the admin agent runs before drafting a briefing.

None of this is a job for a language model. Whether a reservation ends before it starts, falls
outside opening hours, or would take a site past capacity are comparisons the database can
answer exactly. Handing them to a model would add latency and cost in exchange for the chance
of a wrong answer, and an administrator who is told "the site is full" needs that to be true.

What the model *is* good at -- turning these findings into a readable briefing, and reading an
administrator's prose reply -- lives in :mod:`parking_bot.admin_agent.agent`.

The thresholds here come from the published policy documents in ``data/static``, so the rules
the assistant quotes to customers and the rules it enforces are the same rules.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, time, timedelta

from parking_bot.db import repository as repo
from parking_bot.db.models import OpeningHours, Reservation
from parking_bot.escalation.models import RiskAssessment, RiskFinding

#: From data/static/03-booking-process.md.
MAX_RESERVATION_DAYS = 30
MAX_BOOKING_HORIZON_DAYS = 90
MAX_FUTURE_RESERVATIONS_PER_VEHICLE = 3

#: Above this share of a site's capacity for the requested period, ask a human to look.
CAPACITY_WARNING_RATIO = 0.85


def _as_utc(value: datetime) -> datetime:
    """Compare naive and aware datetimes safely.

    Reservation times arrive naive from the model; ``datetime.now(UTC)`` is aware. Comparing
    the two raises, so everything is normalised to UTC here rather than at a dozen call sites.
    """
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _parse_time(value: str | None) -> time | None:
    if not value:
        return None
    try:
        hour, minute = (int(part) for part in value.split(":")[:2])
        return time(hour, minute)
    except (ValueError, TypeError):
        return None


def _is_open_at(hours: OpeningHours, moment: time) -> bool:
    """Whether a site is open at a wall-clock time on that day."""
    if hours.is_closed:
        return False
    if hours.is_24h:
        return True

    opens, closes = _parse_time(hours.opens), _parse_time(hours.closes)
    if opens is None or closes is None:
        return True  # nothing published; do not invent a restriction

    if closes <= opens:
        # Closing time is after midnight, e.g. 07:00-01:00.
        return moment >= opens or moment <= closes
    return opens <= moment <= closes


def assess(
    conn: sqlite3.Connection, reservation: Reservation, *, now: datetime | None = None
) -> RiskAssessment:
    """Check one reservation against capacity, opening hours and booking policy."""
    moment = _as_utc(now or datetime.now(UTC))
    starts, ends = _as_utc(reservation.starts_at), _as_utc(reservation.ends_at)
    findings: list[RiskFinding] = []

    lot = repo.get_lot(conn, reservation.lot_code)
    if lot is None:  # pragma: no cover - the schema's foreign key prevents this
        return RiskAssessment(
            findings=[
                RiskFinding(
                    code="unknown_site",
                    severity="blocker",
                    message=f"Site {reservation.lot_code} no longer exists.",
                )
            ]
        )

    # --- timing ---------------------------------------------------------------------

    if starts < moment:
        findings.append(
            RiskFinding(
                code="starts_in_past",
                severity="blocker",
                message=(
                    f"The period starts at {starts:%Y-%m-%d %H:%M}, which is already past."
                ),
            )
        )
    elif starts - moment < timedelta(hours=2):
        findings.append(
            RiskFinding(
                code="short_notice",
                severity="info",
                message="Starts within two hours, so there is little time to arrange a bay.",
            )
        )

    if starts - moment > timedelta(days=MAX_BOOKING_HORIZON_DAYS):
        findings.append(
            RiskFinding(
                code="beyond_horizon",
                severity="blocker",
                message=(
                    f"Starts more than {MAX_BOOKING_HORIZON_DAYS} days ahead, which our "
                    "booking policy does not allow."
                ),
            )
        )

    duration = ends - starts
    if duration > timedelta(days=MAX_RESERVATION_DAYS):
        findings.append(
            RiskFinding(
                code="too_long",
                severity="blocker",
                message=(
                    f"Runs for {duration.days} days; the limit is {MAX_RESERVATION_DAYS}."
                ),
            )
        )
    elif duration > timedelta(days=7):
        findings.append(
            RiskFinding(
                code="long_stay",
                severity="warning",
                message=(
                    f"Runs for {duration.days} days — long enough to be worth confirming the "
                    "customer means it."
                ),
            )
        )

    # --- opening hours ---------------------------------------------------------------

    hours_by_day = {entry.day_of_week: entry for entry in repo.get_opening_hours(conn, lot.code)}

    for label, boundary in (("arrival", starts), ("departure", ends)):
        entry = hours_by_day.get(boundary.weekday())
        if entry is None:
            continue
        if entry.is_closed:
            findings.append(
                RiskFinding(
                    code=f"closed_on_{label}",
                    severity="blocker",
                    message=f"{lot.name} is closed on {entry.day_name}, the {label} day.",
                )
            )
        elif not _is_open_at(entry, boundary.time()):
            findings.append(
                RiskFinding(
                    code=f"outside_hours_on_{label}",
                    severity="warning",
                    message=(
                        f"{label.capitalize()} at {boundary:%H:%M} on {entry.day_name} falls "
                        f"outside opening hours ({entry.describe().split(': ', 1)[-1]})."
                    ),
                )
            )

    # --- capacity ---------------------------------------------------------------------

    # Excludes this reservation itself, which is already stored as pending.
    overlapping = max(0, repo.count_overlapping(conn, lot.code, starts, ends) - 1)
    ratio = overlapping / lot.total_spaces if lot.total_spaces else 0.0

    if overlapping >= lot.total_spaces:
        findings.append(
            RiskFinding(
                code="over_capacity",
                severity="blocker",
                message=(
                    f"{overlapping} live reservations already cover this period at "
                    f"{lot.name}, which has {lot.total_spaces} spaces."
                ),
            )
        )
    elif ratio >= CAPACITY_WARNING_RATIO:
        findings.append(
            RiskFinding(
                code="near_capacity",
                severity="warning",
                message=(
                    f"{lot.name} is {ratio:.0%} booked for this period "
                    f"({overlapping} of {lot.total_spaces})."
                ),
            )
        )

    # --- per-vehicle policy ------------------------------------------------------------

    future = _count_future_reservations(conn, reservation.plate, moment)
    if future > MAX_FUTURE_RESERVATIONS_PER_VEHICLE:
        findings.append(
            RiskFinding(
                code="too_many_reservations",
                severity="warning",
                message=(
                    f"Vehicle {reservation.plate} now has {future} live future reservations; "
                    f"the policy limit is {MAX_FUTURE_RESERVATIONS_PER_VEHICLE}."
                ),
            )
        )

    duplicate = _has_duplicate_period(conn, reservation)
    if duplicate:
        findings.append(
            RiskFinding(
                code="duplicate_booking",
                severity="warning",
                message=(
                    f"Vehicle {reservation.plate} already has an overlapping reservation "
                    f"({duplicate}). This may be an accidental resubmission."
                ),
            )
        )

    return RiskAssessment(findings=findings)


def _count_future_reservations(conn: sqlite3.Connection, plate: str, moment: datetime) -> int:
    row = conn.execute(
        """
        SELECT COUNT(*) AS n FROM reservations
        WHERE plate = ? AND status IN ('pending', 'confirmed') AND ends_at > ?
        """,
        (plate, moment.isoformat()),
    ).fetchone()
    return int(row["n"])


def _has_duplicate_period(conn: sqlite3.Connection, reservation: Reservation) -> str | None:
    """Another live reservation for the same vehicle whose period overlaps this one."""
    row = conn.execute(
        """
        SELECT reference FROM reservations
        WHERE plate = ?
          AND reference != ?
          AND status IN ('pending', 'confirmed')
          AND starts_at < ?
          AND ends_at   > ?
        LIMIT 1
        """,
        (
            reservation.plate,
            reservation.reference,
            reservation.ends_at.isoformat(),
            reservation.starts_at.isoformat(),
        ),
    ).fetchone()
    return row["reference"] if row else None
