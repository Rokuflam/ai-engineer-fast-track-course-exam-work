"""Orchestration between the customer agent, the admin agent and the human.

This is the only module that touches all three. The customer agent calls :meth:`escalate` and
knows nothing about channels; the admin agent drafts and reads text and knows nothing about
the database; the channel carries bytes and knows nothing about reservations. Keeping the
seams there is what makes each of them testable on its own.

The sequence:

    customer agent ──submit_reservation──> escalate()
                                              │ risk.assess()          (arithmetic)
                                              │ AdminAgent.draft()     (model)
                                              │ store.create_request() (durable)
                                              └ channel.send()         (email / REST / panel)

    administrator ──reply or button──> resolve()
                                          │ AdminAgent.interpret()  (model, if prose)
                                          │ store.record_decision()
                                          │ repo.set_reservation_status()
                                          └ store.queue_customer_notification()

Every step writes to ``escalation_events``, so "what happened to AR-4H7KQ2" has one answer.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime

from pydantic import ValidationError

from parking_bot.admin_agent.agent import (
    AdminAgent,
    BriefingContext,
    format_customer_notification,
    get_admin_agent,
)
from parking_bot.admin_agent.risk import assess
from parking_bot.config import get_settings
from parking_bot.db import repository as repo
from parking_bot.db.database import session
from parking_bot.db.models import ParkingLot, Reservation
from parking_bot.escalation import store
from parking_bot.escalation.channels import NotificationChannel, get_channel
from parking_bot.escalation.models import (
    DECISION_TO_RESERVATION_STATUS,
    AdminDecision,
    ApprovalRequest,
    ChannelMessage,
    RiskAssessment,
)
from parking_bot.ledger.client import LedgerClient, LedgerUnavailableError, get_ledger_client
from parking_bot.ledger.models import LedgerEntry, LedgerResult

logger = logging.getLogger(__name__)


class EscalationError(RuntimeError):
    """Raised when a reservation cannot be escalated."""


@dataclass
class PendingApproval:
    """An open request, with everything the admin panel needs to render it."""

    request: ApprovalRequest
    reservation: Reservation
    lot: ParkingLot | None

    @property
    def site_name(self) -> str:
        return self.lot.name if self.lot else self.reservation.lot_code

    @property
    def customer(self) -> str:
        return f"{self.reservation.first_name} {self.reservation.last_name}"


@dataclass
class Resolution:
    """The outcome of handing a decision back into the system."""

    request: ApprovalRequest | None
    decision: AdminDecision
    reservation_status: str | None = None
    customer_message: str | None = None
    ledger: LedgerResult | None = None

    @property
    def applied(self) -> bool:
        return self.reservation_status is not None

    @property
    def recorded_in_ledger(self) -> bool:
        return self.ledger is not None and (self.ledger.written or self.ledger.duplicate)


class AdminService:
    """Connects the two agents. Construct once; it holds no per-request state."""

    def __init__(
        self,
        *,
        agent: AdminAgent | None = None,
        channel: NotificationChannel | None = None,
        ledger: LedgerClient | None = None,
    ) -> None:
        self._agent = agent
        self._channel = channel
        self._ledger = ledger

    @property
    def agent(self) -> AdminAgent:
        if self._agent is None:
            self._agent = get_admin_agent()
        return self._agent

    @property
    def channel(self) -> NotificationChannel:
        if self._channel is None:
            self._channel = get_channel()
        return self._channel

    @property
    def ledger(self) -> LedgerClient:
        if self._ledger is None:
            self._ledger = get_ledger_client()
        return self._ledger

    # --- escalation ------------------------------------------------------------------

    def escalate(
        self, reservation_reference: str, *, now: datetime | None = None
    ) -> ApprovalRequest:
        """Send a reservation to the administrator.

        Delivery failure does not fail the escalation. The request is stored first and sent
        second, so a mail server being down leaves a request the admin panel can still resolve
        rather than losing the customer's booking.
        """
        settings = get_settings()

        with session() as conn:
            reservation = repo.get_reservation(conn, reservation_reference)
            if reservation is None:
                raise EscalationError(f"no reservation {reservation_reference!r}")
            if reservation.status != "pending":
                raise EscalationError(
                    f"{reservation_reference} is {reservation.status}, not pending"
                )

            existing = store.get_open_request_for(conn, reservation_reference)
            if existing is not None:
                logger.info("%s is already escalated as %s", reservation_reference, existing.id)
                return existing

            lot = repo.get_lot(conn, reservation.lot_code)
            if lot is None:  # pragma: no cover - foreign key prevents this
                raise EscalationError(f"unknown site {reservation.lot_code!r}")

            assessment: RiskAssessment = assess(conn, reservation, now=now)
            overlapping = max(
                0,
                repo.count_overlapping(
                    conn, lot.code, reservation.starts_at, reservation.ends_at
                )
                - 1,
            )

            briefing = self.agent.draft_briefing(
                BriefingContext(
                    reservation=reservation,
                    lot=lot,
                    assessment=assessment,
                    overlapping=overlapping,
                )
            )

            request = store.create_request(
                conn,
                reservation_reference=reservation_reference,
                channel=self.channel.name,
                briefing=briefing,
                recommendation=assessment.recommendation,
                risk_notes=[finding.message for finding in assessment.findings],
                ttl_hours=settings.approval_ttl_hours,
            )
            store.log_event(
                conn,
                request.id,
                actor="customer_agent",
                kind="created",
                detail=f"escalated {reservation_reference}",
            )
            store.log_event(
                conn,
                request.id,
                actor="admin_agent",
                kind="briefed",
                detail=(
                    f"recommendation={assessment.recommendation}, "
                    f"findings={len(assessment.findings)}, "
                    f"model={'yes' if self.agent.uses_model else 'template'}"
                ),
            )

        message = ChannelMessage(
            request_id=request.id,
            reservation_reference=reservation_reference,
            subject=f"Parking reservation {reservation_reference} needs a decision",
            body=briefing,
            recommendation=assessment.recommendation,
        )
        result = self.channel.send(message)

        with session() as conn:
            if result.delivered:
                store.mark_delivered(conn, request.id)
                store.log_event(
                    conn, request.id, actor="system", kind="sent", detail=result.detail
                )
            else:
                store.mark_delivery_failed(conn, request.id, result.detail)
                store.log_event(
                    conn,
                    request.id,
                    actor="system",
                    kind="delivery_failed",
                    detail=result.detail,
                )
                logger.warning(
                    "%s could not be delivered over %s (%s); it remains open in the admin panel",
                    request.id,
                    self.channel.name,
                    result.detail,
                )
            refreshed = store.get_request(conn, request.id)

        return refreshed or request

    # --- reading the queue -------------------------------------------------------------

    def pending(self, limit: int = 50) -> list[PendingApproval]:
        with session() as conn:
            store.expire_stale(conn)
            requests = store.list_requests(conn, status="pending", limit=limit)
            return [self._hydrate(conn, request) for request in requests]

    def get(self, request_id: str) -> PendingApproval | None:
        with session() as conn:
            request = store.get_request(conn, request_id)
            return self._hydrate(conn, request) if request else None

    def history(self, request_id: str):
        with session() as conn:
            return store.list_events(conn, request_id)

    def _hydrate(self, conn: sqlite3.Connection, request: ApprovalRequest) -> PendingApproval:
        reservation = repo.get_reservation(conn, request.reservation_reference)
        if reservation is None:  # pragma: no cover - cascade delete prevents this
            raise EscalationError(f"{request.id} points at a missing reservation")
        return PendingApproval(
            request=request,
            reservation=reservation,
            lot=repo.get_lot(conn, reservation.lot_code),
        )

    # --- decisions ---------------------------------------------------------------------

    def resolve(
        self,
        request_id: str,
        decision: AdminDecision,
        *,
        decided_by: str = "administrator",
        raw_reply: str | None = None,
    ) -> Resolution:
        """Apply a decision: close the request, move the reservation, tell the customer."""
        if not decision.is_actionable:
            with session() as conn:
                store.log_event(
                    conn,
                    request_id,
                    actor="admin_agent",
                    kind="reply_unclear",
                    detail=decision.note or raw_reply,
                )
            return Resolution(request=None, decision=decision)

        with session() as conn:
            request = store.record_decision(
                conn, request_id, decision, decided_by=decided_by, raw_reply=raw_reply
            )
            store.log_event(
                conn,
                request_id,
                actor="administrator",
                kind="decided",
                detail=f"{decision.decision} by {decided_by}",
            )

            reservation_status = DECISION_TO_RESERVATION_STATUS[decision.decision]
            reservation = repo.set_reservation_status(
                conn,
                request.reservation_reference,
                reservation_status,  # type: ignore[arg-type]
                note=decision.note or None,
            )

            message = format_customer_notification(
                reservation, decision, decided_at=request.decided_at
            )
            store.queue_customer_notification(conn, reservation.reference, message)
            store.log_event(
                conn,
                request_id,
                actor="system",
                kind="customer_notified",
                detail=reservation.reference,
            )

        ledger = None
        if decision.decision == "approved":
            ledger = self._write_to_ledger(request_id, reservation, request.decided_at)

        return Resolution(
            request=request,
            decision=decision,
            reservation_status=reservation_status,
            customer_message=message,
            ledger=ledger,
        )

    # --- ledger ------------------------------------------------------------------------

    def _write_to_ledger(
        self, request_id: str, reservation: Reservation, decided_at: datetime | None
    ) -> LedgerResult | None:
        """Record a confirmed reservation via the MCP server.

        A failure here never undoes the approval. The manager approved it, the customer has
        been told, and the reservation is confirmed -- all of which is true whether or not a
        line reached a text file. The failure is recorded instead, and
        :meth:`retry_pending_ledger_writes` picks it up.
        """
        try:
            entry = LedgerEntry(
                reference=reservation.reference,
                name=f"{reservation.first_name} {reservation.last_name}",
                car_number=reservation.plate,
                starts_at=reservation.starts_at,
                ends_at=reservation.ends_at,
                approved_at=decided_at or datetime.now(UTC),
            )
        except ValidationError as exc:
            # Not retryable: the same data will fail the same way next time.
            detail = "; ".join(error["msg"] for error in exc.errors())
            logger.error("reservation %s cannot be written to the ledger: %s",
                         reservation.reference, detail)
            with session() as conn:
                store.mark_ledger_failed(conn, request_id, f"invalid entry: {detail}")
                store.log_event(
                    conn, request_id, actor="system", kind="ledger_rejected", detail=detail
                )
            return None

        try:
            result = self.ledger.record(entry)
        except LedgerUnavailableError as exc:
            logger.warning("ledger unavailable for %s: %s", reservation.reference, exc)
            with session() as conn:
                store.mark_ledger_failed(conn, request_id, str(exc))
                store.log_event(
                    conn, request_id, actor="system", kind="ledger_failed", detail=str(exc)
                )
            return None

        with session() as conn:
            if result.written or result.duplicate:
                store.mark_ledger_written(conn, request_id)
                store.log_event(
                    conn,
                    request_id,
                    actor="system",
                    kind="ledger_written",
                    detail=("already present" if result.duplicate else result.line),
                )
            else:
                store.mark_ledger_failed(conn, request_id, result.detail)
                store.log_event(
                    conn,
                    request_id,
                    actor="system",
                    kind="ledger_failed",
                    detail=result.detail,
                )
        return result

    def retry_pending_ledger_writes(self, limit: int = 50) -> list[LedgerResult]:
        """Re-attempt every approved reservation not yet in the ledger.

        Safe to run on a timer or a button: the MCP server is idempotent on the reference, so
        a reservation written by an attempt that then lost its connection is reported as a
        duplicate rather than being written twice.
        """
        with session() as conn:
            outstanding = store.list_pending_ledger_writes(conn, limit=limit)

        results: list[LedgerResult] = []
        for request in outstanding:
            with session() as conn:
                reservation = repo.get_reservation(conn, request.reservation_reference)
            if reservation is None:  # pragma: no cover - cascade delete prevents this
                continue
            result = self._write_to_ledger(request.id, reservation, request.decided_at)
            if result is not None:
                results.append(result)
        return results

    def ledger_health(self) -> dict:
        try:
            return self.ledger.health()
        except Exception as exc:  # noqa: BLE001 - health must never raise
            return {"backend": getattr(self.ledger, "name", "unknown"), "ok": False,
                    "detail": str(exc)}

    def handle_reply(
        self, request_id: str, reply: str, *, sender: str = "administrator"
    ) -> Resolution:
        """Interpret free text from the administrator and act on it if it is clear enough."""
        context = self.get(request_id)
        if context is None:
            raise EscalationError(f"no approval request {request_id!r}")

        with session() as conn:
            store.log_event(
                conn,
                request_id,
                actor="administrator",
                kind="reply_received",
                detail=reply[:500],
            )

        if not context.request.is_open:
            return Resolution(
                request=context.request,
                decision=AdminDecision(
                    decision="unclear",
                    note=f"Request is already {context.request.status}.",
                ),
            )

        decision = self.agent.interpret_reply(
            reply,
            reference=context.reservation.reference,
            site=context.site_name,
        )
        return self.resolve(request_id, decision, decided_by=sender, raw_reply=reply)

    def poll_channel(self) -> list[Resolution]:
        """Drain any replies the channel has collected and act on each.

        Called on a timer for the email channel. Push-based channels return nothing here and
        arrive through the API callback instead.
        """
        resolutions: list[Resolution] = []
        for inbound in self.channel.poll():
            if not inbound.request_id:
                logger.info("ignoring a reply that names no request")
                continue
            try:
                resolutions.append(
                    self.handle_reply(
                        inbound.request_id, inbound.body, sender=inbound.sender or "administrator"
                    )
                )
            except EscalationError as exc:
                logger.warning("could not handle reply: %s", exc)
        return resolutions

    # --- customer side -----------------------------------------------------------------

    def customer_updates(
        self, reservation_reference: str, *, mark_delivered: bool = True
    ) -> list[str]:
        """Messages waiting for the customer, marked as delivered once handed over."""
        with session() as conn:
            notifications = store.list_customer_notifications(
                conn, reservation_reference, undelivered_only=True
            )
            if mark_delivered:
                for notification in notifications:
                    store.mark_notification_delivered(conn, notification.id)
        return [notification.message for notification in notifications]


_default_service: AdminService | None = None


def get_admin_service() -> AdminService:
    global _default_service
    if _default_service is None:
        _default_service = AdminService()
    return _default_service


def set_admin_service(service: AdminService) -> None:
    """Install a service explicitly. Used by tests and by the API at start-up."""
    global _default_service
    _default_service = service


def reset_admin_service() -> None:
    global _default_service
    _default_service = None
