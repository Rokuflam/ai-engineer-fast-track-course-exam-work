"""The second agent's two model-facing jobs, plus the fallbacks behind them."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable

from parking_bot.admin_agent.agent import (
    MIN_DECISION_CONFIDENCE,
    AdminAgent,
    BriefingContext,
    format_customer_notification,
)
from parking_bot.db.models import ParkingLot, Reservation
from parking_bot.escalation.models import AdminDecision, RiskAssessment, RiskFinding

START = datetime(2026, 8, 14, 9, 0)

LOT = ParkingLot(
    code="RIVERSIDE",
    name="Riverside Open Lot",
    address="Riverside Walk",
    latitude=51.5,
    longitude=-0.1,
    total_spaces=240,
    height_limit_m=None,
    is_covered=False,
)

RESERVATION = Reservation(
    reference="PK-ABC234",
    lot_code="RIVERSIDE",
    first_name="Ada",
    last_name="Lovelace",
    plate="AB12 CDE",
    starts_at=START,
    ends_at=START + timedelta(hours=8),
    status="pending",
    created_at=START - timedelta(days=1),
    updated_at=START - timedelta(days=1),
)


def _context(*findings: RiskFinding) -> BriefingContext:
    return BriefingContext(
        reservation=RESERVATION,
        lot=LOT,
        assessment=RiskAssessment(findings=list(findings)),
        overlapping=12,
    )


class _StructuredStub(Runnable):
    """What ``with_structured_output`` returns. Must be a Runnable to sit in an LCEL chain."""

    def __init__(self, parent: StubModel) -> None:
        self._parent = parent

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:  # noqa: A002
        self._parent.prompts.append(input)
        if self._parent.fail:
            raise RuntimeError("model unavailable")
        return self._parent.structured


class StubModel(Runnable):
    """Minimal stand-in for a chat model. Records prompts, returns what it was told to.

    Subclasses ``Runnable`` because the agent composes it with ``prompt | model | parser``,
    and LCEL rejects anything it cannot coerce.
    """

    def __init__(self, text: str = "", structured: Any = None, fail: bool = False) -> None:
        self._text = text
        self.structured = structured
        self.fail = fail
        self.prompts: list[Any] = []

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:  # noqa: A002
        self.prompts.append(input)
        if self.fail:
            raise RuntimeError("model unavailable")
        return AIMessage(content=self._text)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> _StructuredStub:
        return _StructuredStub(self)


def _agent_without_model() -> AdminAgent:
    agent = AdminAgent(model=None)
    agent._model_failed = True
    return agent


# --- briefing ----------------------------------------------------------------------


def test_briefing_uses_the_model_when_one_is_available() -> None:
    model = StubModel(text="Recommend approving. Riverside, eight hours, no issues found.")

    briefing = AdminAgent(model=model).draft_briefing(_context())

    assert briefing.startswith("Recommend approving")
    assert model.prompts, "the model should have been called"


def test_briefing_falls_back_to_the_template_without_a_model() -> None:
    briefing = _agent_without_model().draft_briefing(_context())

    assert "PK-ABC234" in briefing
    assert "Ada Lovelace" in briefing
    assert "Riverside Open Lot" in briefing


def test_briefing_falls_back_when_the_model_errors() -> None:
    briefing = AdminAgent(model=StubModel(fail=True)).draft_briefing(_context())

    assert "PK-ABC234" in briefing


def test_a_truncated_draft_is_discarded_for_the_template() -> None:
    """An empty or stunted draft is worse than the template, which always carries the facts."""
    briefing = AdminAgent(model=StubModel(text="ok")).draft_briefing(_context())

    assert "PK-ABC234" in briefing


def test_the_template_reports_the_findings() -> None:
    briefing = _agent_without_model().draft_briefing(
        _context(RiskFinding(code="near_capacity", severity="warning", message="85% booked"))
    )

    assert "85% booked" in briefing
    assert "Needs a look" in briefing


def test_the_template_reflects_a_blocker() -> None:
    briefing = _agent_without_model().draft_briefing(
        _context(RiskFinding(code="over_capacity", severity="blocker", message="site full"))
    )

    assert "Recommend rejecting" in briefing


def test_prompt_values_never_include_raw_objects() -> None:
    values = _context().as_prompt_values()

    assert all(isinstance(value, str) for value in values.values())
    assert values["duration"] == "8 hours"


# --- reply interpretation ----------------------------------------------------------


@pytest.mark.parametrize(
    "reply",
    ["APPROVE AR-ABC234", "approve", "Approve please", "APPROVE"],
)
def test_an_explicit_approve_token_needs_no_model(reply: str) -> None:
    model = StubModel(structured=AdminDecision(decision="rejected"))

    decision = AdminAgent(model=model).interpret_reply(reply)

    assert decision.decision == "approved"
    assert model.prompts == [], "the token is unambiguous; no model call should be made"


@pytest.mark.parametrize("reply", ["REJECT AR-ABC234", "reject", "refuse", "decline this"])
def test_an_explicit_reject_token_needs_no_model(reply: str) -> None:
    decision = _agent_without_model().interpret_reply(reply)

    assert decision.decision == "rejected"


def test_a_note_around_the_token_is_kept() -> None:
    decision = _agent_without_model().interpret_reply("APPROVE AR-ABC234 but put them level 3")

    assert decision.decision == "approved"
    assert "level 3" in decision.note


def test_both_tokens_present_falls_through_to_the_model() -> None:
    """'Not APPROVE, REJECT' must be read as a sentence, not matched twice."""
    model = StubModel(structured=AdminDecision(decision="rejected", note="site closed"))

    decision = AdminAgent(model=model).interpret_reply("do not APPROVE this, REJECT it")

    assert decision.decision == "rejected"
    assert model.prompts, "the model should have been consulted"


def test_prose_is_read_by_the_model() -> None:
    model = StubModel(
        structured=AdminDecision(decision="approved", note="fine, bay 3B", confidence=0.9)
    )

    decision = AdminAgent(model=model).interpret_reply("yeah go on then, stick them on bay 3B")

    assert decision.decision == "approved"
    assert decision.note == "fine, bay 3B"


def test_a_low_confidence_reading_is_downgraded_to_unclear() -> None:
    """Confirming a booking the manager refused is far worse than asking again."""
    model = StubModel(
        structured=AdminDecision(
            decision="approved", note="maybe", confidence=MIN_DECISION_CONFIDENCE - 0.1
        )
    )

    decision = AdminAgent(model=model).interpret_reply("hmm, I suppose so, if the van fits")

    assert decision.decision == "unclear"
    assert not decision.is_actionable


def test_an_empty_reply_is_unclear() -> None:
    assert _agent_without_model().interpret_reply("   ").decision == "unclear"


def test_keyword_fallback_reads_an_obvious_yes() -> None:
    decision = _agent_without_model().interpret_reply("yes that's fine")

    assert decision.decision == "approved"
    assert decision.confidence < 1.0


def test_keyword_fallback_reads_an_obvious_no() -> None:
    assert _agent_without_model().interpret_reply("no, not this time").decision == "rejected"


def test_keyword_fallback_refuses_to_guess_at_ambiguity() -> None:
    decision = _agent_without_model().interpret_reply("what is the height limit there?")

    assert decision.decision == "unclear"
    assert decision.confidence == 0.0


def test_mixed_signals_in_the_fallback_are_unclear() -> None:
    assert _agent_without_model().interpret_reply("yes but no").decision == "unclear"


def test_a_failing_model_falls_back_to_keywords() -> None:
    decision = AdminAgent(model=StubModel(fail=True)).interpret_reply("yes that's fine")

    assert decision.decision == "approved"


def test_uses_model_reports_the_active_path() -> None:
    assert AdminAgent(model=StubModel()).uses_model is True
    assert _agent_without_model().uses_model is False


# --- customer notification ---------------------------------------------------------


def test_approval_notification_mentions_confirmation() -> None:
    message = format_customer_notification(
        RESERVATION, AdminDecision(decision="approved", note="bay 3B"), decided_at=START
    )

    assert "PK-ABC234" in message
    assert "confirmed" in message
    assert "bay 3B" in message


def test_rejection_notification_does_not_claim_confirmation() -> None:
    message = format_customer_notification(
        RESERVATION, AdminDecision(decision="rejected", note="site closed"), decided_at=START
    )

    assert "not approved" in message
    assert "confirmed" not in message
