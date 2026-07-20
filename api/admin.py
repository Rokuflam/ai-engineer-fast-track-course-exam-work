"""Administrator-facing API.

Split from :mod:`api.main` because these routes have a different audience and a different
security posture: the customer routes are open, and everything here either mutates a booking or
exposes the internal risk assessment behind one.
"""

from __future__ import annotations

import secrets
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, status
from pydantic import BaseModel, Field

from parking_bot.admin_agent.service import AdminService, EscalationError, get_admin_service
from parking_bot.config import get_settings
from parking_bot.escalation.models import AdminDecision

router = APIRouter(prefix="/admin", tags=["admin"])

ServiceDep = Annotated[AdminService, Depends(get_admin_service)]


# --- schemas -----------------------------------------------------------------------


class ApprovalSummary(BaseModel):
    request_id: str
    reservation_reference: str
    status: str
    recommendation: str
    channel: str
    delivered: bool
    delivery_error: str | None
    customer: str
    plate: str
    site: str
    starts_at: str
    ends_at: str
    risk_notes: list[str]
    created_at: str

    @classmethod
    def from_pending(cls, item: Any) -> ApprovalSummary:
        return cls(
            request_id=item.request.id,
            reservation_reference=item.reservation.reference,
            status=item.request.status,
            recommendation=item.request.recommendation,
            channel=item.request.channel,
            delivered=item.request.was_delivered,
            delivery_error=item.request.delivery_error,
            customer=item.customer,
            plate=item.reservation.plate,
            site=item.site_name,
            starts_at=item.reservation.starts_at.isoformat(),
            ends_at=item.reservation.ends_at.isoformat(),
            risk_notes=item.request.risk_notes,
            created_at=item.request.created_at.isoformat(),
        )


class ApprovalDetail(ApprovalSummary):
    briefing: str
    decided_by: str | None
    decision_note: str | None
    history: list[dict[str, str]]


class DecisionRequest(BaseModel):
    decision: Literal["approved", "rejected"]
    note: str = Field(default="", max_length=500)
    decided_by: str = Field(default="administrator", max_length=120)


class ReplyRequest(BaseModel):
    """Free text from the administrator, interpreted by the admin agent."""

    reply: str = Field(min_length=1, max_length=4000)
    sender: str = Field(default="administrator", max_length=120)


class CallbackRequest(BaseModel):
    request_id: str
    decision: Literal["approved", "rejected"] | None = None
    reply: str | None = None
    decided_by: str = "external system"


class DecisionResponse(BaseModel):
    request_id: str | None
    decision: str
    applied: bool
    reservation_status: str | None
    customer_message: str | None
    note: str


class AssistantRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = None


class AssistantResponse(BaseModel):
    reply: str
    thread_id: str
    latency_ms: float
    tools_used: list[str]


def _decision_response(resolution: Any) -> DecisionResponse:
    return DecisionResponse(
        request_id=resolution.request.id if resolution.request else None,
        decision=resolution.decision.decision,
        applied=resolution.applied,
        reservation_status=resolution.reservation_status,
        customer_message=resolution.customer_message,
        note=resolution.decision.note,
    )


# --- queue ------------------------------------------------------------------------


@router.get("/requests", response_model=list[ApprovalSummary])
def list_requests(service: ServiceDep, limit: int = 50) -> list[ApprovalSummary]:
    """Everything waiting for a decision."""
    return [ApprovalSummary.from_pending(item) for item in service.pending(limit=limit)]


@router.get("/requests/{request_id}", response_model=ApprovalDetail)
def get_request(request_id: str, service: ServiceDep) -> ApprovalDetail:
    item = service.get(request_id.strip().upper())
    if item is None:
        raise HTTPException(status_code=404, detail=f"no approval request {request_id!r}")

    summary = ApprovalSummary.from_pending(item)
    return ApprovalDetail(
        **summary.model_dump(),
        briefing=item.request.briefing,
        decided_by=item.request.decided_by,
        decision_note=item.request.decision_note,
        history=[
            {
                "at": event.created_at.isoformat(),
                "actor": event.actor,
                "kind": event.kind,
                "detail": event.detail or "",
            }
            for event in service.history(item.request.id)
        ],
    )


# --- decisions --------------------------------------------------------------------


@router.post("/requests/{request_id}/decision", response_model=DecisionResponse)
def decide(request_id: str, body: DecisionRequest, service: ServiceDep) -> DecisionResponse:
    """Record an explicit decision. This is what the admin panel's buttons call."""
    try:
        resolution = service.resolve(
            request_id.strip().upper(),
            AdminDecision(decision=body.decision, note=body.note),
            decided_by=body.decided_by,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        # Already decided, or expired. A conflict, not a bad request.
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    return _decision_response(resolution)


@router.post("/requests/{request_id}/reply", response_model=DecisionResponse)
def reply(request_id: str, body: ReplyRequest, service: ServiceDep) -> DecisionResponse:
    """Hand free text to the admin agent and act on it if it is clear enough.

    An unclear reply is a 200 with ``applied: false`` rather than an error: the administrator
    said something valid, we simply could not read a decision out of it.
    """
    try:
        resolution = service.handle_reply(
            request_id.strip().upper(), body.reply, sender=body.sender
        )
    except EscalationError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    return _decision_response(resolution)


@router.post("/callback", response_model=DecisionResponse)
def callback(
    body: CallbackRequest,
    service: ServiceDep,
    x_admin_token: Annotated[str | None, Header()] = None,
) -> DecisionResponse:
    """Inbound half of the REST channel: an external system posts a decision here.

    Guarded by a shared secret compared in constant time. If no token is configured the route
    is disabled outright — an unauthenticated endpoint that confirms parking reservations is
    worse than having no callback at all.
    """
    expected = get_settings().admin_callback_token
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="the decision callback is disabled; set ADMIN_CALLBACK_TOKEN to enable it",
        )
    if not x_admin_token or not secrets.compare_digest(x_admin_token, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid token")

    if body.decision is None and not body.reply:
        raise HTTPException(status_code=422, detail="send either a decision or a reply")

    request_id = body.request_id.strip().upper()
    try:
        if body.decision is not None:
            resolution = service.resolve(
                request_id,
                AdminDecision(decision=body.decision, note=body.reply or ""),
                decided_by=body.decided_by,
                raw_reply=body.reply,
            )
        else:
            resolution = service.handle_reply(
                request_id, body.reply or "", sender=body.decided_by
            )
    except (LookupError, EscalationError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    return _decision_response(resolution)


@router.post("/poll", response_model=list[DecisionResponse])
def poll(service: ServiceDep) -> list[DecisionResponse]:
    """Drain replies from a polling channel (email). No-op for push channels."""
    return [_decision_response(resolution) for resolution in service.poll_channel()]


# --- ledger -----------------------------------------------------------------------


class LedgerEntryView(BaseModel):
    written: bool
    reference: str
    line: str
    duplicate: bool
    detail: str


class LedgerRetryResponse(BaseModel):
    attempted: int
    recorded: int
    results: list[LedgerEntryView]


@router.get("/ledger/health", tags=["admin"])
def ledger_health(service: ServiceDep) -> dict[str, Any]:
    """Whether the MCP ledger server is reachable, and how many entries it holds."""
    return service.ledger_health()


@router.get("/ledger/pending", response_model=list[ApprovalSummary])
def ledger_pending(service: ServiceDep) -> list[ApprovalSummary]:
    """Approved reservations whose ledger entry has not been written yet."""
    from parking_bot.db.database import session
    from parking_bot.escalation import store

    with session() as conn:
        outstanding = store.list_pending_ledger_writes(conn)
        return [
            ApprovalSummary.from_pending(service._hydrate(conn, request))
            for request in outstanding
        ]


@router.post("/ledger/retry", response_model=LedgerRetryResponse)
def ledger_retry(service: ServiceDep, limit: int = 50) -> LedgerRetryResponse:
    """Re-attempt outstanding ledger writes.

    Idempotent on the reservation reference, so this is safe to call repeatedly and safe to
    put on a timer.
    """
    results = service.retry_pending_ledger_writes(limit=limit)
    return LedgerRetryResponse(
        attempted=len(results),
        recorded=sum(1 for result in results if result.written or result.duplicate),
        results=[
            LedgerEntryView(
                written=result.written,
                reference=result.reference,
                line=result.line,
                duplicate=result.duplicate,
                detail=result.detail,
            )
            for result in results
        ],
    )


# --- assistant --------------------------------------------------------------------


@router.post("/assistant", response_model=AssistantResponse)
def assistant(body: AssistantRequest) -> AssistantResponse:
    """Ask the administrator's assistant about the queue."""
    from parking_bot.admin_agent.assistant import get_admin_assistant

    try:
        result = get_admin_assistant().ask(body.message, thread_id=body.thread_id)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"assistant unavailable: {exc}") from exc

    return AssistantResponse(
        reply=result.reply,
        thread_id=result.thread_id,
        latency_ms=round(result.latency_ms, 1),
        tools_used=result.tools_used,
    )
