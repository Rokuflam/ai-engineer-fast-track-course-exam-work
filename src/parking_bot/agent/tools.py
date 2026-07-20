"""Tools the assistant can call.

The split between them mirrors the split in the data itself. Anything that must be quoted
exactly and changes over time -- prices, opening hours, how many bays are free right now --
comes from SQL, so the number in the answer is the number in the database. Everything
descriptive and slow-moving -- how booking works, where the entrances are, what the rules are
-- comes from the vector store, where a paraphrase is fine and semantic matching is the point.

Tools return prose rather than JSON because the model reads them: a sentence it can quote
beats a structure it has to re-describe. Failures return an explanatory string instead of
raising, so the model can apologise or ask a better question rather than the turn crashing.
"""

from __future__ import annotations

import logging
from datetime import datetime

from langchain_core.tools import tool
from pydantic import ValidationError

from parking_bot.db import repository as repo
from parking_bot.db.database import session
from parking_bot.db.models import ReservationRequest
from parking_bot.db.repository import LotNotFoundError
from parking_bot.retrieval.retriever import get_retriever

logger = logging.getLogger(__name__)

_ACCEPTED_DATETIME_FORMATS = (
    "%Y-%m-%d %H:%M",
    "%Y-%m-%dT%H:%M",
    "%Y-%m-%d %H:%M:%S",
    "%d/%m/%Y %H:%M",
    "%d-%m-%Y %H:%M",
)


def parse_datetime(value: str) -> datetime:
    """Parse a date-time the model produced.

    ISO 8601 first, then a few shapes a model reasonably emits when a customer types
    "3pm on the 14th". Anything else is an error the model can recover from by asking.
    """
    text = value.strip()
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        pass
    for fmt in _ACCEPTED_DATETIME_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise ValueError(
        f"{value!r} is not a date and time I can read. Use ISO 8601, e.g. 2026-08-14T15:00."
    )


def _money(amount: float, currency: str) -> str:
    symbol = {"GBP": "£", "EUR": "€", "USD": "$"}.get(currency, f"{currency} ")
    return f"{symbol}{amount:.2f}"


@tool
def search_parking_information(query: str) -> str:
    """Search CityPark Central's documentation for descriptive information.

    Use for questions about general information, directions and access, how the booking
    process works, site rules and policies, payment methods, accessibility, EV charging, and
    lost property. Do NOT use it for current prices, opening hours, or how many spaces are
    free -- those have dedicated tools with live data.

    Args:
        query: The customer's question, or the topic to look up.
    """
    result = get_retriever().search(query)
    if result.is_empty:
        return (
            "Nothing in the documentation covers that. Say so plainly and offer the topics we "
            "do cover: opening hours, prices, availability, directions, site rules, and "
            "reservations."
        )
    return result.as_context()


@tool
def list_parking_sites() -> str:
    """List every CityPark Central site with its address and size.

    Use when the customer asks what sites exist, or has not said which site they mean.
    """
    with session() as conn:
        lots = repo.list_lots(conn)

    lines = []
    for lot in lots:
        covered = "covered garage" if lot.is_covered else "open surface lot"
        height = (
            f", height limit {lot.height_limit_m} m"
            if lot.height_limit_m
            else ", no height limit"
        )
        lines.append(
            f"- {lot.name} ({lot.code}): {lot.address}. "
            f"{lot.total_spaces} spaces, {covered}{height}."
        )
    return "CityPark Central sites:\n" + "\n".join(lines)


@tool
def get_site_availability(site: str) -> str:
    """Get the number of spaces free right now at one site.

    Use whenever the customer asks whether there is space, how busy a site is, or whether
    they can turn up without booking.

    Args:
        site: The site name or code, e.g. "Riverside" or "STATION_NORTH".
    """
    with session() as conn:
        try:
            lot = repo.resolve_lot(conn, site)
        except LotNotFoundError as exc:
            return f"Could not identify that site: {exc}"
        availability = repo.get_availability(conn, lot.code)

    if availability is None:
        return f"No live occupancy feed is available for {lot.name} at the moment."

    occupancy = 1 - (availability.available_spaces / lot.total_spaces)
    state = "full" if availability.is_full else f"{occupancy:.0%} occupied"
    return (
        f"{lot.name}: {availability.available_spaces} of {lot.total_spaces} spaces free "
        f"({state}). Accessible bays free: {availability.accessible_available}. "
        f"EV charging bays free: {availability.ev_available}. "
        f"Last updated {availability.updated_at:%Y-%m-%d %H:%M} UTC."
    )


@tool
def get_site_prices(site: str) -> str:
    """Get the current tariffs for one site.

    Use for any question about cost, rates, daily caps, evening rates, or weekly rates.

    Args:
        site: The site name or code, e.g. "Central Plaza".
    """
    with session() as conn:
        try:
            lot = repo.resolve_lot(conn, site)
        except LotNotFoundError as exc:
            return f"Could not identify that site: {exc}"
        tariffs = repo.get_tariffs(conn, lot.code)

    if not tariffs:
        return f"No tariffs are published for {lot.name}."

    labels = {
        "hourly": "Hourly",
        "daily_max": "Daily maximum",
        "evening": "Evening flat rate",
        "weekly": "Weekly",
    }
    lines = [
        f"- {labels.get(t.tariff_type, t.tariff_type)}: {_money(t.amount, t.currency)}"
        + (f" — {t.notes}" if t.notes else "")
        for t in tariffs
    ]
    return f"Current prices at {lot.name}:\n" + "\n".join(lines)


@tool
def get_site_opening_hours(site: str) -> str:
    """Get the opening hours for one site, for every day of the week.

    Args:
        site: The site name or code, e.g. "Station North".
    """
    with session() as conn:
        try:
            lot = repo.resolve_lot(conn, site)
        except LotNotFoundError as exc:
            return f"Could not identify that site: {exc}"
        hours = repo.get_opening_hours(conn, lot.code)

    if not hours:
        return f"No opening hours are published for {lot.name}."
    if all(entry.is_24h for entry in hours):
        return f"{lot.name} is open 24 hours a day, every day."

    lines = [f"- {entry.describe()}" for entry in hours]
    return f"Opening hours at {lot.name}:\n" + "\n".join(lines)


@tool
def submit_reservation(
    site: str,
    first_name: str,
    last_name: str,
    plate: str,
    starts_at: str,
    ends_at: str,
) -> str:
    """Submit a reservation once you have collected every detail.

    Do not call this until you have all six values and have read them back to the customer.
    The reservation is created with status "pending": a member of the parking team reviews it
    before it becomes confirmed. Tell the customer that.

    Args:
        site: The site name or code.
        first_name: The customer's first name.
        last_name: The customer's last name.
        plate: The vehicle registration, as it appears on the plate.
        starts_at: Start of the period, ISO 8601, e.g. 2026-08-14T09:00.
        ends_at: End of the period, ISO 8601, e.g. 2026-08-14T17:30.
    """
    try:
        starts = parse_datetime(starts_at)
        ends = parse_datetime(ends_at)
    except ValueError as exc:
        return f"I could not read the reservation period: {exc}"

    with session() as conn:
        try:
            lot = repo.resolve_lot(conn, site)
        except LotNotFoundError as exc:
            return f"Could not identify that site: {exc}"

        try:
            request = ReservationRequest(
                lot_code=lot.code,
                first_name=first_name,
                last_name=last_name,
                plate=plate,
                starts_at=starts,
                ends_at=ends,
            )
        except ValidationError as exc:
            problems = "; ".join(error["msg"] for error in exc.errors())
            return f"The reservation details are not valid: {problems}. Ask for a correction."

        overlapping = repo.count_overlapping(conn, lot.code, starts, ends)
        reservation = repo.create_reservation(conn, request)

    # Hand off to the administrator. This is the seam between the two agents: the customer
    # agent knows only that an escalation was raised, never what the risk assessment said --
    # a capacity warning or a duplicate-booking flag is for the duty manager, not the customer.
    escalation_note = _escalate(reservation.reference)

    pressure = ""
    if overlapping >= lot.total_spaces:
        pressure = (
            " Note that the site is heavily booked for that period, so review may take longer."
        )

    return (
        f"Reservation {reservation.reference} submitted for {reservation.first_name} "
        f"{reservation.last_name}, vehicle {reservation.plate}, at {lot.name}, from "
        f"{reservation.starts_at:%Y-%m-%d %H:%M} to {reservation.ends_at:%Y-%m-%d %H:%M}. "
        f"Status: pending review by our parking team.{pressure} {escalation_note} "
        f"Give the customer the reference {reservation.reference}."
    )


def _escalate(reference: str) -> str:
    """Raise the approval request, and never let a failure here lose the booking.

    The reservation is already stored as pending. If the administrator cannot be reached the
    right outcome is a booking that waits slightly longer, not an apology to a customer whose
    details were just discarded.
    """
    from parking_bot.admin_agent.service import get_admin_service

    try:
        get_admin_service().escalate(reference)
    except Exception as exc:  # noqa: BLE001 - deliberately broad; see docstring
        logger.warning("escalation of %s failed: %s", reference, exc)
        return (
            "It has been recorded for review, though the notification to the parking team did "
            "not go through on the first attempt; they will still see it in their queue."
        )
    return "It has been sent to the parking team for review."


@tool
def check_reservation(reference: str) -> str:
    """Look up an existing reservation by its reference.

    Args:
        reference: The reservation reference, e.g. PK-4H7KQ2.
    """
    with session() as conn:
        reservation = repo.get_reservation(conn, reference.strip().upper())
        lot = repo.get_lot(conn, reservation.lot_code) if reservation else None

    if reservation is None:
        return (
            f"No reservation found with reference {reference!r}. Ask the customer to check it "
            "— references look like PK-4H7KQ2."
        )

    site_name = lot.name if lot else reservation.lot_code

    # Anything the administrator decided since the customer last asked. Draining the queue
    # here is what closes the loop back to the person who made the booking.
    updates = _collect_updates(reservation.reference)

    if updates:
        # The update already quotes the administrator's note, so repeating the stored note
        # would say the same thing twice in one breath.
        tail = " Update: " + " ".join(updates)
    else:
        tail = (
            f" Note from the team: {reservation.decision_note}"
            if reservation.decision_note
            else ""
        )

    waiting = ""
    if reservation.status == "pending":
        waiting = " It is still with our parking team; they normally review within a few minutes."

    return (
        f"Reservation {reservation.reference} at {site_name} for {reservation.first_name} "
        f"{reservation.last_name} (vehicle {reservation.plate}), "
        f"{reservation.starts_at:%Y-%m-%d %H:%M} to {reservation.ends_at:%Y-%m-%d %H:%M}. "
        f"Status: {reservation.status}.{waiting}{tail}"
    )


def _collect_updates(reference: str) -> list[str]:
    """Fetch undelivered decision messages. A failure here must not hide the reservation."""
    from parking_bot.admin_agent.service import get_admin_service

    try:
        return get_admin_service().customer_updates(reference)
    except Exception as exc:  # noqa: BLE001 - status lookup must survive a broken queue
        logger.warning("could not read customer updates for %s: %s", reference, exc)
        return []


ALL_TOOLS = [
    search_parking_information,
    list_parking_sites,
    get_site_availability,
    get_site_prices,
    get_site_opening_hours,
    submit_reservation,
    check_reservation,
]
