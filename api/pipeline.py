"""The orchestrated pipeline, exposed over HTTP.

The customer-facing ``/chat`` route drives the agent alone; these routes drive the whole
workflow -- conversation, approval, recording -- as one thread that can pause in the middle.
Both entry points are kept because they suit different callers: a chat widget wants a reply
per turn, while an operations console wants to see where a booking has got to.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from parking_bot.orchestration.service import (
    PipelineError,
    PipelineService,
    get_pipeline_service,
)

router = APIRouter(prefix="/pipeline", tags=["pipeline"])

ServiceDep = Annotated[PipelineService, Depends(get_pipeline_service)]


class TurnRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = Field(
        default=None, description="Omit to start a thread; pass it back to continue."
    )


class DecisionRequest(BaseModel):
    decision: Literal["approved", "rejected"]
    note: str = Field(default="", max_length=500)
    decided_by: str = Field(default="administrator", max_length=120)


class TurnResponse(BaseModel):
    thread_id: str
    stage: str
    reply: str
    latency_ms: float
    awaiting_approval: bool
    interrupt_payload: dict[str, Any] | None
    state: dict[str, Any]

    @classmethod
    def from_result(cls, result: Any) -> TurnResponse:
        return cls(
            thread_id=result.thread_id,
            stage=result.stage,
            reply=result.reply,
            latency_ms=round(result.latency_ms, 1),
            awaiting_approval=result.awaiting_approval,
            interrupt_payload=result.interrupt_payload,
            state=result.state,
        )


@router.post("/chat", response_model=TurnResponse)
def run_turn(body: TurnRequest, service: ServiceDep) -> TurnResponse:
    """Run one turn of the full pipeline.

    Ends either with a reply, or paused at the approval stage with ``awaiting_approval`` set
    and the briefing in ``interrupt_payload``.
    """
    try:
        result = service.chat(body.message, thread_id=body.thread_id)
    except PipelineError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return TurnResponse.from_result(result)


@router.get("/graph")
def graph() -> dict[str, str]:
    """The pipeline as Mermaid, so the running topology can be seen rather than described."""
    from parking_bot.orchestration.graph import render_mermaid

    return {"format": "mermaid", "diagram": render_mermaid()}


@router.get("/{thread_id}")
def thread_state(thread_id: str, service: ServiceDep) -> dict[str, Any]:
    """Where a thread has got to."""
    state = service.state(thread_id)
    if state.get("stage") == "unknown":
        raise HTTPException(status_code=404, detail=f"no pipeline thread {thread_id!r}")
    return state


@router.post("/{thread_id}/decision", response_model=TurnResponse)
def decide(thread_id: str, body: DecisionRequest, service: ServiceDep) -> TurnResponse:
    """Resume a paused thread with the administrator's decision."""
    try:
        result = service.decide(
            thread_id, body.decision, note=body.note, decided_by=body.decided_by
        )
    except PipelineError as exc:
        # Not paused, or already decided. A conflict rather than a bad request: the caller's
        # payload was fine, the thread just is not in a state that accepts it.
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return TurnResponse.from_result(result)
