"""FastAPI application.

The graph lives here rather than in the Streamlit process so that conversation state has one
owner. Streamlit re-executes its script top to bottom on every interaction, which makes it a
poor place to hold a stateful agent.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from api.admin import router as admin_router
from api.pipeline import router as pipeline_router
from parking_bot.agent.service import ChatReply, ChatService, get_chat_service
from parking_bot.config import get_settings
from parking_bot.db import repository as repo
from parking_bot.db.database import init_db, session
from parking_bot.db.repository import LotNotFoundError


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Idempotent, so a cold container comes up with a usable database without a manual step.
    init_db()
    yield


app = FastAPI(
    title="CityPark Central assistant",
    description=(
        "RAG chatbot for parking information and reservations, with human-in-the-loop "
        "approval routed to a duty manager."
    ),
    version="0.3.0",
    lifespan=lifespan,
)

app.include_router(admin_router)
app.include_router(pipeline_router)


#: Injected rather than imported so tests can substitute a stub for the whole agent.
ServiceDep = Annotated[ChatService, Depends(get_chat_service)]


# --- schemas -----------------------------------------------------------------------


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = Field(
        default=None, description="Omit to start a new conversation; pass it back to continue."
    )


class ToolCallView(BaseModel):
    name: str
    arguments: dict[str, Any]


class ChatResponse(BaseModel):
    reply: str
    thread_id: str
    latency_ms: float
    tools_used: list[ToolCallView]
    pii_redactions: list[str]
    injection_flagged: bool

    @classmethod
    def from_reply(cls, reply: ChatReply) -> ChatResponse:
        return cls(
            reply=reply.reply,
            thread_id=reply.thread_id,
            latency_ms=round(reply.latency_ms, 1),
            tools_used=[
                ToolCallView(name=call.name, arguments=call.arguments)
                for call in reply.tools_used
            ],
            pii_redactions=reply.pii_redactions,
            injection_flagged=reply.injection_flagged,
        )


class SiteView(BaseModel):
    code: str
    name: str
    address: str
    latitude: float
    longitude: float
    total_spaces: int
    height_limit_m: float | None
    is_covered: bool


class AvailabilityView(BaseModel):
    lot_code: str
    available_spaces: int
    accessible_available: int
    ev_available: int
    updated_at: str


class ReservationView(BaseModel):
    reference: str
    lot_code: str
    first_name: str
    last_name: str
    plate: str
    starts_at: str
    ends_at: str
    status: str
    decision_note: str | None


# --- routes ------------------------------------------------------------------------


@app.get("/health", tags=["ops"])
def health() -> dict[str, str]:
    settings = get_settings()
    return {
        "status": "ok",
        "model": settings.llm_model,
        "vector_store": settings.vector_store,
        "admin_channel": settings.admin_channel,
    }


@app.post("/chat", response_model=ChatResponse, tags=["chat"])
def chat(request: ChatRequest, service: ServiceDep) -> ChatResponse:
    try:
        reply = service.chat(request.message, thread_id=request.thread_id)
    except Exception as exc:  # surfaced as 502: the failure is downstream, not the caller's
        raise HTTPException(status_code=502, detail=f"assistant unavailable: {exc}") from exc
    return ChatResponse.from_reply(reply)


@app.get("/chat/{thread_id}/history", tags=["chat"])
def history(thread_id: str, service: ServiceDep) -> list[dict[str, str]]:
    return service.history(thread_id)


@app.get("/sites", response_model=list[SiteView], tags=["sites"])
def list_sites() -> list[SiteView]:
    with session() as conn:
        return [SiteView(**lot.model_dump()) for lot in repo.list_lots(conn)]


@app.get("/sites/{site}/availability", response_model=AvailabilityView, tags=["sites"])
def site_availability(site: str) -> AvailabilityView:
    with session() as conn:
        try:
            lot = repo.resolve_lot(conn, site)
        except LotNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        availability = repo.get_availability(conn, lot.code)

    if availability is None:
        raise HTTPException(status_code=404, detail=f"no occupancy feed for {lot.name}")

    return AvailabilityView(
        lot_code=availability.lot_code,
        available_spaces=availability.available_spaces,
        accessible_available=availability.accessible_available,
        ev_available=availability.ev_available,
        updated_at=availability.updated_at.isoformat(),
    )


@app.get("/reservations", response_model=list[ReservationView], tags=["reservations"])
def list_reservations(status: str | None = None, limit: int = 50) -> list[ReservationView]:
    with session() as conn:
        reservations = repo.list_reservations(conn, status=status, limit=limit)  # type: ignore[arg-type]
    return [_reservation_view(reservation) for reservation in reservations]


@app.get("/reservations/{reference}", response_model=ReservationView, tags=["reservations"])
def get_reservation(reference: str) -> ReservationView:
    with session() as conn:
        reservation = repo.get_reservation(conn, reference.strip().upper())
    if reservation is None:
        raise HTTPException(status_code=404, detail=f"no reservation {reference!r}")
    return _reservation_view(reservation)


def _reservation_view(reservation: Any) -> ReservationView:
    return ReservationView(
        reference=reservation.reference,
        lot_code=reservation.lot_code,
        first_name=reservation.first_name,
        last_name=reservation.last_name,
        plate=reservation.plate,
        starts_at=reservation.starts_at.isoformat(),
        ends_at=reservation.ends_at.isoformat(),
        status=reservation.status,
        decision_note=reservation.decision_note,
    )


def run() -> None:  # pragma: no cover - entry point
    import uvicorn

    settings = get_settings()
    uvicorn.run("api.main:app", host=settings.api_host, port=settings.api_port, reload=True)


if __name__ == "__main__":  # pragma: no cover
    run()
