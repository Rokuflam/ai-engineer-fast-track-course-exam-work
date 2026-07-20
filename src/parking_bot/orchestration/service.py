"""Facade over the unified pipeline.

Three operations, which is the whole external surface of the system:

``chat``     run a turn; it either answers, or pauses awaiting approval
``state``    ask where a thread has got to
``decide``   resume a paused thread with a decision

The API, the Streamlit panels and the load harness all go through this, so there is one
definition of what "run the pipeline" means.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from parking_bot.lazy import Lazy
from parking_bot.orchestration.state import TERMINAL_STAGES, summarise

logger = logging.getLogger(__name__)


class PipelineError(RuntimeError):
    """Raised when a thread cannot be advanced."""


@dataclass
class PipelineResult:
    """The outcome of running or resuming one turn."""

    thread_id: str
    stage: str
    reply: str = ""
    latency_ms: float = 0.0
    awaiting_approval: bool = False
    interrupt_payload: dict[str, Any] | None = None
    state: dict[str, Any] = field(default_factory=dict)

    @property
    def is_terminal(self) -> bool:
        return self.stage in TERMINAL_STAGES


class PipelineService:
    """Drives the end-to-end graph."""

    def __init__(self, pipeline=None, **build_kwargs: Any) -> None:
        self._build_kwargs = build_kwargs
        # Built under a lock: the graph owns the checkpointer, so two threads racing to build
        # one would end up with separate state stores and a thread that paused on one graph
        # would look un-paused to the other.
        self._lazy: Lazy = Lazy(lambda: self._build())
        if pipeline is not None:
            self._lazy.set(pipeline)

    def _build(self):
        from parking_bot.orchestration.graph import build_pipeline

        return build_pipeline(**self._build_kwargs)

    @property
    def pipeline(self):
        return self._lazy.get()

    # --- running ---------------------------------------------------------------------

    def chat(self, message: str, thread_id: str | None = None) -> PipelineResult:
        """Run one turn. May end paused at the approval stage."""
        thread_id = thread_id or uuid.uuid4().hex
        return self._advance(
            {"messages": [HumanMessage(content=message)], "stage": "conversing"},
            thread_id,
        )

    def decide(
        self,
        thread_id: str,
        decision: str,
        *,
        note: str = "",
        decided_by: str = "administrator",
    ) -> PipelineResult:
        """Resume a paused thread with an approve/reject decision."""
        if not self.is_awaiting_approval(thread_id):
            raise PipelineError(f"thread {thread_id!r} is not waiting for a decision")

        return self._advance(
            Command(
                resume={"decision": decision, "note": note, "decided_by": decided_by}
            ),
            thread_id,
        )

    def _advance(self, payload: Any, thread_id: str) -> PipelineResult:
        config = {"configurable": {"thread_id": thread_id}}

        started = time.perf_counter()
        try:
            raw = self.pipeline.invoke(payload, config=config)
        except Exception as exc:  # noqa: BLE001 - surfaced to the caller as a pipeline error
            logger.error("pipeline thread %s failed: %s", thread_id, exc)
            raise PipelineError(str(exc)) from exc
        latency_ms = (time.perf_counter() - started) * 1000

        interrupts = raw.get("__interrupt__") or []
        payload_out = _interrupt_payload(interrupts)
        snapshot = summarise(raw)

        return PipelineResult(
            thread_id=thread_id,
            # An interrupt reports the stage it is paused *at*, which the state itself cannot
            # know: the node never returned.
            stage="awaiting_approval" if payload_out else snapshot["stage"],
            reply=snapshot["reply"],
            latency_ms=latency_ms,
            awaiting_approval=bool(payload_out),
            interrupt_payload=payload_out,
            state=snapshot,
        )

    # --- inspection -------------------------------------------------------------------

    def state(self, thread_id: str) -> dict[str, Any]:
        """Where a thread has got to, plus whatever the pause is asking for."""
        snapshot = self.pipeline.get_state({"configurable": {"thread_id": thread_id}})
        if snapshot is None or not snapshot.values:
            return {"stage": "unknown", "thread_id": thread_id}

        summary = summarise(snapshot.values)
        summary["thread_id"] = thread_id

        pending = _interrupt_payload(getattr(snapshot, "interrupts", ()) or ())
        summary["awaiting_approval"] = bool(pending)
        if pending:
            summary["stage"] = "awaiting_approval"
            summary["interrupt_payload"] = pending
        summary["next_nodes"] = list(snapshot.next or ())
        return summary

    def is_awaiting_approval(self, thread_id: str) -> bool:
        return bool(self.state(thread_id).get("awaiting_approval"))

    def pending_threads(self, thread_ids: list[str]) -> list[dict[str, Any]]:
        """Filter a set of threads down to those waiting on a human.

        Takes the ids rather than discovering them: enumerating every thread is a checkpointer
        concern and not all backends support it, so the caller supplies the set it cares about.
        """
        return [
            state
            for state in (self.state(thread_id) for thread_id in thread_ids)
            if state.get("awaiting_approval")
        ]


def _interrupt_payload(interrupts) -> dict[str, Any] | None:
    """Pull the payload out of whatever shape the interrupt arrives in.

    Tolerant on purpose: this is the one place that depends on LangGraph's interrupt
    representation, and it is cheaper to accept several shapes here than to pin a version.
    """
    for item in interrupts or ():
        value = getattr(item, "value", item)
        if isinstance(value, dict):
            return value
        if isinstance(value, (list, tuple)) and value and isinstance(value[0], dict):
            return value[0]
    return None


_default_service: Lazy[PipelineService] = Lazy(lambda: PipelineService())


def get_pipeline_service() -> PipelineService:
    return _default_service.get()


def set_pipeline_service(service: PipelineService) -> None:
    _default_service.set(service)


def reset_pipeline_service() -> None:
    _default_service.reset()
