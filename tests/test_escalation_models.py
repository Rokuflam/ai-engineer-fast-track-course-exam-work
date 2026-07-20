from __future__ import annotations

import pytest
from pydantic import ValidationError

from parking_bot.escalation.models import (
    DECISION_TO_RESERVATION_STATUS,
    AdminDecision,
    ChannelMessage,
    RiskAssessment,
    RiskFinding,
)


def _finding(severity: str, code: str = "c") -> RiskFinding:
    return RiskFinding(code=code, severity=severity, message=f"a {severity}")


def test_no_findings_recommends_approval() -> None:
    assert RiskAssessment().recommendation == "approve"


def test_a_warning_recommends_review() -> None:
    assert RiskAssessment(findings=[_finding("warning")]).recommendation == "review"


def test_a_blocker_recommends_rejection() -> None:
    assert RiskAssessment(findings=[_finding("blocker")]).recommendation == "reject"


def test_a_blocker_outranks_a_warning() -> None:
    assessment = RiskAssessment(findings=[_finding("warning"), _finding("blocker", "d")])

    assert assessment.recommendation == "reject"
    assert len(assessment.blockers) == 1
    assert len(assessment.warnings) == 1


def test_info_findings_alone_still_recommend_approval() -> None:
    assert RiskAssessment(findings=[_finding("info")]).recommendation == "approve"


def test_describe_lists_findings_with_severity() -> None:
    described = RiskAssessment(findings=[_finding("warning")]).describe()

    assert "[warning]" in described


def test_describe_of_empty_assessment_says_so() -> None:
    assert RiskAssessment().describe() == "No issues found."


@pytest.mark.parametrize(
    ("decision", "actionable"),
    [("approved", True), ("rejected", True), ("unclear", False)],
)
def test_only_a_definite_decision_is_actionable(decision: str, actionable: bool) -> None:
    assert AdminDecision(decision=decision).is_actionable is actionable  # type: ignore[arg-type]


def test_decision_note_is_collapsed_and_truncated() -> None:
    decision = AdminDecision(decision="approved", note="  too   much \n\n whitespace  ")

    assert decision.note == "too much whitespace"
    assert len(AdminDecision(decision="approved", note="x" * 900).note) == 500


def test_confidence_is_bounded() -> None:
    with pytest.raises(ValidationError):
        AdminDecision(decision="approved", confidence=1.5)


def test_decisions_map_onto_reservation_statuses() -> None:
    assert DECISION_TO_RESERVATION_STATUS == {"approved": "confirmed", "rejected": "rejected"}


def test_channel_message_renders_action_tokens() -> None:
    message = ChannelMessage(
        request_id="AR-ABC234",
        reservation_reference="PK-XYZ789",
        subject="s",
        body="b",
        recommendation="review",
    )

    assert message.approve_token() == "APPROVE AR-ABC234"
    assert message.reject_token() == "REJECT AR-ABC234"
