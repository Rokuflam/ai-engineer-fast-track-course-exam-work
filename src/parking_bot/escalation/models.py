"""Types exchanged between the two agents and the administrator."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

ApprovalStatus = Literal["pending", "approved", "rejected", "expired", "failed"]
Recommendation = Literal["approve", "reject", "review"]
Actor = Literal["customer_agent", "admin_agent", "administrator", "system"]

#: Maps a decision onto the reservation status it produces.
DECISION_TO_RESERVATION_STATUS: dict[str, str] = {
    "approved": "confirmed",
    "rejected": "rejected",
}


class RiskFinding(BaseModel):
    """One thing the admin agent noticed while checking a reservation.

    Severity drives the recommendation: any ``blocker`` means "reject", any ``warning`` means
    "review", nothing means "approve".
    """

    code: str
    severity: Literal["info", "warning", "blocker"]
    message: str


class RiskAssessment(BaseModel):
    """The deterministic part of the admin agent's work.

    Computed from the database, not from the model. Whether a van exceeds a height limit is a
    comparison, and asking a language model to perform it would add latency, cost and the
    possibility of a wrong answer to something SQL already knows.
    """

    findings: list[RiskFinding] = Field(default_factory=list)

    @property
    def blockers(self) -> list[RiskFinding]:
        return [f for f in self.findings if f.severity == "blocker"]

    @property
    def warnings(self) -> list[RiskFinding]:
        return [f for f in self.findings if f.severity == "warning"]

    @property
    def recommendation(self) -> Recommendation:
        if self.blockers:
            return "reject"
        if self.warnings:
            return "review"
        return "approve"

    def describe(self) -> str:
        if not self.findings:
            return "No issues found."
        return "\n".join(
            f"- [{finding.severity}] {finding.message}" for finding in self.findings
        )


class AdminDecision(BaseModel):
    """A structured decision, whether typed by a human or parsed out of their prose."""

    decision: Literal["approved", "rejected", "unclear"]
    note: str = Field(
        default="",
        description="Short reason, in the administrator's own words where they gave one.",
    )
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("note")
    @classmethod
    def _tidy(cls, value: str) -> str:
        return " ".join(value.split())[:500]

    @property
    def is_actionable(self) -> bool:
        return self.decision in ("approved", "rejected")


class ApprovalRequest(BaseModel):
    """A reservation waiting on a human."""

    id: str
    reservation_reference: str
    status: ApprovalStatus
    channel: str
    briefing: str
    recommendation: Recommendation
    risk_notes: list[str] = Field(default_factory=list)
    delivered_at: datetime | None = None
    delivery_error: str | None = None
    decided_by: str | None = None
    decision_note: str | None = None
    raw_reply: str | None = None
    decided_at: datetime | None = None
    expires_at: datetime | None = None
    ledger_written_at: datetime | None = None
    ledger_error: str | None = None
    created_at: datetime
    updated_at: datetime

    @property
    def is_open(self) -> bool:
        return self.status == "pending"

    @property
    def needs_ledger_write(self) -> bool:
        """Approved, but not yet recorded in the ledger file."""
        return self.status == "approved" and self.ledger_written_at is None

    @property
    def was_delivered(self) -> bool:
        return self.delivered_at is not None


class EscalationEvent(BaseModel):
    """One line of the audit trail."""

    id: int
    request_id: str
    actor: Actor
    kind: str
    detail: str | None = None
    created_at: datetime


class CustomerNotification(BaseModel):
    """A message queued for the customer once their reservation is decided."""

    id: int
    reservation_reference: str
    message: str
    created_at: datetime
    delivered_at: datetime | None = None


class ChannelMessage(BaseModel):
    """What a channel is asked to deliver. Channels render this however they need to."""

    request_id: str
    reservation_reference: str
    subject: str
    body: str
    recommendation: Recommendation

    def approve_token(self) -> str:
        return f"APPROVE {self.request_id}"

    def reject_token(self) -> str:
        return f"REJECT {self.request_id}"
