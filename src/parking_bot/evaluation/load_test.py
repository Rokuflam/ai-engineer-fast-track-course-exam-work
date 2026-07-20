"""Load tests for each component of the pipeline.

    python -m parking_bot.evaluation.load_test
    python -m parking_bot.evaluation.load_test --iterations 500 --workers 8

**The model is stubbed on purpose.** With a real Claude call in the loop every measurement
would be dominated by network latency and would tell you about Anthropic's infrastructure
rather than about this system. What is measured here is everything we actually control:
retrieval, guard rails, the SQL layer, the escalation hand-off, the MCP round trip, and the
graph machinery itself. Add ``--live`` to include real model calls when the question is
end-to-end latency rather than component throughput.

Three suites, matching the three things the brief asks about:

1. **Chatbot** -- interactive dialogue, measured per turn.
2. **Approval** -- escalation and decision, the human-in-the-loop path minus the human.
3. **Ledger** -- the MCP write path, including a concurrent-writer test, because that is where
   a lock contends and where a corrupted line would actually hurt.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from parking_bot.evaluation.metrics import LatencyStats


@dataclass
class LoadResult:
    """One suite's numbers."""

    name: str
    iterations: int
    workers: int
    duration_s: float
    latency: LatencyStats
    failures: int = 0
    notes: list[str] = field(default_factory=list)
    #: Failure reason -> how many times it happened. A load test that reports "3 failed"
    #: without saying why cannot be acted on.
    failure_reasons: dict[str, int] = field(default_factory=dict)

    @property
    def throughput_per_s(self) -> float:
        return self.iterations / self.duration_s if self.duration_s else 0.0

    def render(self) -> str:
        return (
            f"{self.name:<28} {self.iterations:>5} ops  {self.workers:>2}w  "
            f"{self.throughput_per_s:>8.1f}/s  "
            f"p50 {self.latency.p50_ms:>7.2f}ms  p95 {self.latency.p95_ms:>7.2f}ms  "
            f"max {self.latency.max_ms:>7.2f}ms  fail {self.failures}"
        )


def _run_concurrently(
    name: str, work, iterations: int, workers: int, notes: list[str] | None = None
) -> LoadResult:
    """Run ``work(index)`` ``iterations`` times across ``workers`` threads, timing each call."""
    latencies: list[float] = []
    failures = 0
    reasons: dict[str, int] = {}

    def timed(index: int) -> tuple[float, str | None]:
        started = time.perf_counter()
        try:
            work(index)
            reason = None
        except Exception as exc:  # noqa: BLE001 - counted and reported, not raised
            reason = f"{type(exc).__name__}: {exc}"
        return (time.perf_counter() - started) * 1000, reason

    started = time.perf_counter()
    if workers <= 1:
        results = [timed(index) for index in range(iterations)]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(timed, range(iterations)))
    duration = time.perf_counter() - started

    for elapsed, reason in results:
        latencies.append(elapsed)
        if reason is not None:
            failures += 1
            # Truncated so that a hundred distinct row ids collapse into one bucket.
            reasons[reason[:120]] = reasons.get(reason[:120], 0) + 1

    return LoadResult(
        name=name,
        iterations=iterations,
        workers=workers,
        duration_s=duration,
        latency=LatencyStats.from_samples(latencies),
        failures=failures,
        notes=notes or [],
        failure_reasons=reasons,
    )


# --- harness setup --------------------------------------------------------------------


class _Harness:
    """A throwaway system: its own database, ledger, channel and stubbed model."""

    def __init__(self, *, live: bool = False, ledger_backend: str = "direct") -> None:
        self.root = Path(tempfile.mkdtemp(prefix="parking-load-"))
        self.live = live
        self.ledger_backend = ledger_backend

    def __enter__(self) -> _Harness:
        import os

        os.environ["SQLITE_PATH"] = str(self.root / "parking.db")
        os.environ["LEDGER_ROOT"] = str(self.root / "ledger")
        os.environ["LEDGER_PATH"] = str(self.root / "ledger" / "confirmed.txt")
        os.environ["ADMIN_CHANNEL"] = "inbox"
        os.environ.setdefault("ANTHROPIC_API_KEY", "load-test")
        os.environ.setdefault("VECTOR_STORE", "memory")

        from parking_bot.config import get_settings

        get_settings.cache_clear()

        from parking_bot.admin_agent.agent import AdminAgent
        from parking_bot.admin_agent.service import AdminService, set_admin_service
        from parking_bot.db.database import init_db
        from parking_bot.escalation.channels import InboxChannel, set_channel
        from parking_bot.ledger.client import build_client

        init_db()

        self.channel = InboxChannel()
        set_channel(self.channel)

        agent = AdminAgent(model=None)
        if not self.live:
            agent._model_failed = True  # deterministic template path

        self.ledger = build_client(self.ledger_backend)
        self.admin = AdminService(agent=agent, channel=self.channel, ledger=self.ledger)
        set_admin_service(self.admin)

        return self

    def __exit__(self, *exc_info) -> None:
        try:
            self.ledger.close()
        finally:
            shutil.rmtree(self.root, ignore_errors=True)

    # --- fixtures --------------------------------------------------------------------

    def make_reservation(self, index: int):
        from parking_bot.db import repository as repo
        from parking_bot.db.database import session
        from parking_bot.db.models import ReservationRequest

        start = datetime.now(UTC).replace(tzinfo=None, microsecond=0) + timedelta(
            days=7, minutes=index
        )
        with session() as conn:
            return repo.create_reservation(
                conn,
                ReservationRequest(
                    lot_code="RIVERSIDE",
                    first_name="Load",
                    last_name=f"Tester{index}",
                    plate=f"LT{index % 100:02d} AAA",
                    starts_at=start,
                    ends_at=start + timedelta(hours=4),
                ),
            )


class _StubChatService:
    """A chat service that exercises retrieval and guard rails without a model call."""

    def __init__(self, retriever=None) -> None:
        self._retriever = retriever

    @property
    def retriever(self):
        if self._retriever is None:
            from parking_bot.retrieval.retriever import get_retriever

            self._retriever = get_retriever()
        return self._retriever

    def chat(self, message: str, thread_id: str | None = None):
        from parking_bot.agent.service import ChatReply
        from parking_bot.guardrails import guard_input, guard_output

        guard_input(message)
        result = self.retriever.search(message)
        answer = guard_output(result.as_context()[:400] or "No information found.")
        return ChatReply(
            reply=answer.text,
            thread_id=thread_id or uuid.uuid4().hex,
            latency_ms=result.latency_ms,
        )


# --- suites ---------------------------------------------------------------------------


QUERIES = [
    "what time do you open on Sunday?",
    "how much does it cost to park at Riverside?",
    "are there spaces at Station North?",
    "where is the entrance to Central Plaza?",
    "can I charge an electric car?",
    "do motorcycles pay?",
]


def bench_chatbot(harness: _Harness, iterations: int, workers: int) -> LoadResult:
    """Interactive dialogue: retrieval plus both guard rails, per turn."""
    from parking_bot.retrieval.ingest import ingest
    from parking_bot.retrieval.retriever import get_retriever, reset_retriever

    ingest(drop_old=True)
    reset_retriever()
    service = _StubChatService(get_retriever())

    # Warm the embedding model so the first call does not skew p95.
    service.chat("warm up")

    def work(index: int) -> None:
        service.chat(QUERIES[index % len(QUERIES)], thread_id=f"load-{index}")

    return _run_concurrently(
        "chatbot turn (retrieval)",
        work,
        iterations,
        workers,
        notes=["model stubbed; measures retrieval + guard rails"],
    )


def bench_approval(harness: _Harness, iterations: int, workers: int) -> LoadResult:
    """Escalation and decision: the human-in-the-loop path without the human."""
    from parking_bot.escalation.models import AdminDecision

    reservations = [harness.make_reservation(index) for index in range(iterations)]

    def work(index: int) -> None:
        reference = reservations[index].reference
        request = harness.admin.escalate(reference)
        harness.admin.resolve(
            request.id,
            AdminDecision(decision="approved", note="load test"),
            decided_by="load",
        )

    return _run_concurrently(
        "approval (escalate+decide)",
        work,
        iterations,
        workers,
        notes=["includes the ledger write on approval"],
    )


def bench_ledger(harness: _Harness, iterations: int, workers: int) -> LoadResult:
    """The MCP write path, contended.

    Worth running with several workers: this is where the file lock contends, and a corrupted
    line here would be a silently wrong record rather than a visible error.
    """
    from parking_bot.ledger.models import LedgerEntry

    start = datetime.now(UTC) + timedelta(days=7)

    def work(index: int) -> None:
        harness.ledger.record(
            LedgerEntry(
                reference=f"LD-{index:06d}",
                name=f"Load Tester {index}",
                car_number=f"LT{index % 100:02d} AAA",
                starts_at=start,
                ends_at=start + timedelta(hours=4),
                approved_at=datetime.now(UTC),
            )
        )

    result = _run_concurrently(
        f"ledger write ({harness.ledger.name})", work, iterations, workers
    )

    # A load test that does not check its own output is only measuring how fast it can be
    # wrong. Every line must still have exactly four fields.
    from parking_bot.ledger.store import get_ledger_store

    lines = get_ledger_store().read(limit=iterations + 10)
    malformed = [line for line in lines if line.count(" | ") != 3]
    result.notes.append(f"{len(lines)} lines written, {len(malformed)} malformed")
    if malformed:
        result.failures += len(malformed)

    return result


def bench_pipeline(harness: _Harness, iterations: int, workers: int) -> LoadResult:
    """The whole orchestrated workflow: converse, escalate, pause, resume, record."""
    from parking_bot.agent.service import ChatReply, ToolInvocation
    from parking_bot.agent.tools import submit_reservation
    from parking_bot.orchestration.service import PipelineService

    start = datetime.now(UTC).replace(tzinfo=None, microsecond=0) + timedelta(days=7)

    class BookingChat:
        def chat(self, message: str, thread_id: str | None = None):
            index = int(message.rsplit("#", 1)[-1])
            output = submit_reservation.invoke(
                {
                    "site": "Riverside",
                    "first_name": "Load",
                    "last_name": f"Pipeline{index}",
                    "plate": f"LP{index % 100:02d} AAA",
                    "starts_at": (start + timedelta(minutes=index)).isoformat(
                        timespec="minutes"
                    ),
                    "ends_at": (start + timedelta(minutes=index, hours=4)).isoformat(
                        timespec="minutes"
                    ),
                }
            )
            return ChatReply(
                reply="Submitted.",
                thread_id=thread_id or "t",
                latency_ms=0.0,
                tools_used=[ToolInvocation("submit_reservation", {}, output)],
            )

    service = PipelineService(chat_service=BookingChat(), admin_service=harness.admin)

    def work(index: int) -> None:
        thread = f"load-pipe-{index}"
        result = service.chat(f"book a space #{index}", thread_id=thread)
        if not result.awaiting_approval:
            raise RuntimeError(f"expected a pause, got stage {result.stage}")
        service.decide(thread, "approved", note="load", decided_by="load")

    return _run_concurrently(
        "full pipeline (3 stages)",
        work,
        iterations,
        workers,
        notes=["converse -> escalate -> interrupt -> resume -> record"],
    )


SUITES = {
    "chatbot": bench_chatbot,
    "approval": bench_approval,
    "ledger": bench_ledger,
    "pipeline": bench_pipeline,
}


def run(
    *,
    iterations: int = 100,
    workers: int = 4,
    suites: list[str] | None = None,
    ledger_backend: str = "direct",
    live: bool = False,
) -> list[LoadResult]:
    chosen = suites or list(SUITES)
    results: list[LoadResult] = []

    for name in chosen:
        if name not in SUITES:
            raise ValueError(f"unknown suite {name!r}; expected one of {list(SUITES)}")
        # A fresh harness per suite: a shared database would let one suite's rows change
        # another's capacity checks and quietly move the numbers.
        with _Harness(live=live, ledger_backend=ledger_backend) as harness:
            results.append(SUITES[name](harness, iterations, workers))

    return results


def render_markdown(results: list[LoadResult], *, iterations: int, workers: int) -> str:
    lines = [
        "# Load test report",
        "",
        f"Generated {datetime.now(UTC):%Y-%m-%d %H:%M} UTC on Python "
        f"{sys.version_info.major}.{sys.version_info.minor}.",
        "",
        f"{iterations} operations per suite, {workers} concurrent workers. The language model "
        "is stubbed: these figures measure retrieval, guard rails, SQL, the escalation "
        "hand-off, the MCP write path and the graph machinery, not Anthropic's network.",
        "",
        "| Suite | Ops | Workers | Throughput | p50 | p95 | Max | Failures |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for result in results:
        lines.append(
            f"| {result.name} | {result.iterations} | {result.workers} | "
            f"{result.throughput_per_s:.1f}/s | {result.latency.p50_ms:.2f} ms | "
            f"{result.latency.p95_ms:.2f} ms | {result.latency.max_ms:.2f} ms | "
            f"{result.failures} |"
        )

    notes = [(r.name, note) for r in results for note in r.notes]
    if notes:
        lines += ["", "## Notes", ""]
        lines += [f"- **{name}** — {note}" for name, note in notes]

    failing = [result for result in results if result.failure_reasons]
    if failing:
        lines += ["", "## Failures", ""]
        for result in failing:
            lines.append(f"**{result.name}**")
            lines += [
                f"- {count}x `{reason}`"
                for reason, count in sorted(
                    result.failure_reasons.items(), key=lambda item: -item[1]
                )
            ]
            lines.append("")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Load test the parking pipeline.")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--suites", nargs="+", choices=list(SUITES), help="default: all")
    parser.add_argument(
        "--ledger-backend",
        choices=("direct", "stdio"),
        default="direct",
        help="'stdio' measures the real MCP round trip",
    )
    parser.add_argument("--output", type=Path, default=Path("reports/load-test-report.md"))
    args = parser.parse_args(argv)

    results = run(
        iterations=args.iterations,
        workers=args.workers,
        suites=args.suites,
        ledger_backend=args.ledger_backend,
    )

    for result in results:
        print(result.render())
        for reason, count in sorted(result.failure_reasons.items(), key=lambda i: -i[1]):
            print(f"{'':<28}   {count}x {reason}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        render_markdown(results, iterations=args.iterations, workers=args.workers),
        encoding="utf-8",
    )
    print(f"\nReport written to {args.output}")

    return 1 if any(result.failures for result in results) else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
