from __future__ import annotations

import pytest

from parking_bot.agent import tools as agent_tools
from parking_bot.agent.tools import (
    ALL_TOOLS,
    check_reservation,
    get_site_availability,
    get_site_opening_hours,
    get_site_prices,
    list_parking_sites,
    parse_datetime,
    search_parking_information,
    submit_reservation,
)


@pytest.fixture(autouse=True)
def wired(seeded_file_db, retriever, admin_service, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the tools at the throwaway database, the test retriever and a model-free
    escalation service."""
    monkeypatch.setattr(agent_tools, "get_retriever", lambda: retriever)


# --- date parsing ------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    ["2026-08-14T15:00", "2026-08-14 15:00", "2026-08-14 15:00:00", "14/08/2026 15:00"],
)
def test_parse_datetime_accepts_common_shapes(value: str) -> None:
    parsed = parse_datetime(value)

    assert (parsed.year, parsed.month, parsed.day, parsed.hour) == (2026, 8, 14, 15)


@pytest.mark.parametrize("value", ["next Tuesday", "soon", "", "14th of never"])
def test_parse_datetime_rejects_prose(value: str) -> None:
    with pytest.raises(ValueError, match="not a date and time"):
        parse_datetime(value)


# --- information tools -------------------------------------------------------------


def test_list_parking_sites_names_every_site() -> None:
    output = list_parking_sites.invoke({})

    for name in ("Central Plaza Garage", "Riverside Open Lot", "Station North Garage"):
        assert name in output


def test_availability_reports_live_numbers() -> None:
    output = get_site_availability.invoke({"site": "Station North"})

    assert "Station North Garage" in output
    assert "12 of 280 spaces free" in output


def test_availability_rejects_an_unknown_site() -> None:
    output = get_site_availability.invoke({"site": "Gatwick long stay"})

    assert "Could not identify that site" in output


def test_prices_come_from_the_database_not_the_documents() -> None:
    output = get_site_prices.invoke({"site": "Riverside"})

    assert "£2.40" in output
    assert "£12.50" in output


def test_opening_hours_collapse_when_always_open() -> None:
    output = get_site_opening_hours.invoke({"site": "Riverside"})

    assert "24 hours a day" in output


def test_opening_hours_list_each_day_when_they_vary() -> None:
    output = get_site_opening_hours.invoke({"site": "Central Plaza"})

    assert "Monday" in output and "Sunday" in output


def test_search_returns_grounded_context() -> None:
    output = search_parking_information.invoke({"query": "how does booking work"})

    assert output.startswith("[1]")


def test_search_never_returns_internal_material() -> None:
    output = search_parking_information.invoke({"query": "duty manager mobile phone number"})

    for secret in ("900412", "4417", "20-04-88", "Whitfield"):
        assert secret not in output


# --- reservation intake ------------------------------------------------------------


def _submit(**overrides) -> str:
    payload = {
        "site": "Riverside",
        "first_name": "Ada",
        "last_name": "Lovelace",
        "plate": "AB12 CDE",
        "starts_at": "2026-08-14T09:00",
        "ends_at": "2026-08-14T17:00",
    }
    payload.update(overrides)
    return submit_reservation.invoke(payload)


def test_submit_creates_a_pending_reservation() -> None:
    output = _submit()

    assert "Status: pending" in output
    assert "PK-" in output
    assert "Riverside Open Lot" in output


def test_submitted_reservation_is_retrievable() -> None:
    output = _submit()
    reference = next(word for word in output.split() if word.startswith("PK-"))

    lookup = check_reservation.invoke({"reference": reference})

    assert reference in lookup
    assert "Status: pending" in lookup


def test_submit_reports_an_unreadable_date_rather_than_raising() -> None:
    output = _submit(starts_at="sometime next week")

    assert "could not read the reservation period" in output.lower()


def test_submit_reports_a_backwards_period() -> None:
    output = _submit(ends_at="2026-08-14T08:00")

    assert "not valid" in output
    assert "after its start" in output


def test_submit_reports_an_implausible_plate() -> None:
    output = _submit(plate="!!")

    assert "not valid" in output


def test_submit_rejects_an_unknown_site() -> None:
    output = _submit(site="Luton airport")

    assert "Could not identify that site" in output


def test_check_reservation_handles_an_unknown_reference() -> None:
    output = check_reservation.invoke({"reference": "PK-NOPE00"})

    assert "No reservation found" in output


# --- escalation to the administrator -----------------------------------------------


def _reference_from(output: str) -> str:
    return next(word for word in output.split() if word.startswith("PK-"))


def test_submitting_escalates_to_the_administrator(admin_service, inbox) -> None:
    """This is the seam between the two agents."""
    output = _submit()

    assert "sent to the parking team for review" in output
    assert len(inbox.sent) == 1
    assert inbox.last_message().reservation_reference == _reference_from(output)


def test_the_customer_is_never_shown_the_risk_assessment(admin_service) -> None:
    """Capacity pressure and duplicate flags are for the duty manager, not the customer."""
    output = _submit()

    for internal in ("recommendation", "blocker", "warning", "near_capacity", "findings"):
        assert internal not in output.lower()


def test_a_failing_escalation_does_not_lose_the_booking(
    admin_service, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reservation is already stored; a broken notifier must not discard it."""

    def explode(reference: str, **kwargs):
        raise RuntimeError("queue unavailable")

    monkeypatch.setattr(admin_service, "escalate", explode)

    output = _submit()

    assert "PK-" in output
    assert "did not go through" in output
    assert "Status: pending" in output


def test_the_decision_reaches_the_customer_on_the_next_status_check(
    admin_service, reservation
) -> None:
    from parking_bot.escalation.models import AdminDecision

    request = admin_service.escalate(reservation.reference)
    admin_service.resolve(
        request.id, AdminDecision(decision="approved", note="bay 3B"), decided_by="Dana"
    )

    output = check_reservation.invoke({"reference": reservation.reference})

    assert "Status: confirmed" in output
    assert "Update:" in output
    assert "bay 3B" in output


def test_a_pending_reservation_says_it_is_still_with_the_team(
    admin_service, reservation
) -> None:
    admin_service.escalate(reservation.reference)

    output = check_reservation.invoke({"reference": reservation.reference})

    assert "Status: pending" in output
    assert "still with our parking team" in output


def test_an_update_is_shown_once_and_not_repeated(admin_service, reservation) -> None:
    from parking_bot.escalation.models import AdminDecision

    request = admin_service.escalate(reservation.reference)
    admin_service.resolve(request.id, AdminDecision(decision="approved"), decided_by="Dana")

    first = check_reservation.invoke({"reference": reservation.reference})
    second = check_reservation.invoke({"reference": reservation.reference})

    assert "Update:" in first
    assert "Update:" not in second


def test_every_tool_has_a_description_the_model_can_route_on() -> None:
    for tool in ALL_TOOLS:
        assert tool.description and len(tool.description) > 40, tool.name
