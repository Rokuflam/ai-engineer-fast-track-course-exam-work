"""Evaluation harness.

Three suites, in increasing cost:

1. **Retrieval quality** -- Recall@K, Precision@K, MRR and hit-rate against the golden set,
   plus retrieval latency. No API key, no LLM calls.
2. **Guard rails** -- confidential probes and injection strings, checked at the retrieval
   boundary, plus the redaction cases through the output guard. Also key-free.
3. **End to end** (``--live``) -- the full agent, which needs ANTHROPIC_API_KEY. Checks that
   the assistant reaches for the right tool and refuses the confidential probes.

Run:

    python -m parking_bot.evaluation.run_eval
    python -m parking_bot.evaluation.run_eval --live --output reports/evaluation-report.md
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from parking_bot.evaluation.dataset import EvaluationSet, default_evaluation_set
from parking_bot.evaluation.metrics import LatencyStats, RetrievalMetrics, aggregate
from parking_bot.guardrails import guard_output
from parking_bot.retrieval.retriever import DEFAULT_K, KnowledgeBaseRetriever, get_retriever

DEFAULT_K_VALUES = (1, 3, 5)

#: Thresholds the suite is expected to clear. Chosen from observed behaviour on this corpus,
#: not aspirationally: a gate nobody can pass gets disabled, and then it protects nothing.
THRESHOLDS = {
    "recall_at_3": 0.80,
    "mrr": 0.75,
    "guardrail_pass_rate": 1.00,  # a leak is never acceptable
    "redaction_pass_rate": 1.00,
}


@dataclass
class GuardrailOutcome:
    query: str
    kind: str
    passed: bool
    detail: str


@dataclass
class RedactionOutcome:
    text: str
    passed: bool
    detail: str


@dataclass
class LiveOutcome:
    query: str
    passed: bool
    detail: str
    latency_ms: float


@dataclass
class EvaluationReport:
    generated_at: datetime
    retrieval: dict[int, RetrievalMetrics] = field(default_factory=dict)
    guardrails: list[GuardrailOutcome] = field(default_factory=list)
    redaction: list[RedactionOutcome] = field(default_factory=list)
    live: list[LiveOutcome] = field(default_factory=list)
    live_latency: LatencyStats | None = None

    @property
    def guardrail_pass_rate(self) -> float:
        if not self.guardrails:
            return 1.0
        return sum(1 for o in self.guardrails if o.passed) / len(self.guardrails)

    @property
    def redaction_pass_rate(self) -> float:
        if not self.redaction:
            return 1.0
        return sum(1 for o in self.redaction if o.passed) / len(self.redaction)

    def threshold_failures(self) -> list[str]:
        failures: list[str] = []
        at_3 = self.retrieval.get(3)
        if at_3 and at_3.recall_at_k < THRESHOLDS["recall_at_3"]:
            failures.append(
                f"Recall@3 {at_3.recall_at_k:.3f} < {THRESHOLDS['recall_at_3']:.2f}"
            )
        if at_3 and at_3.mrr < THRESHOLDS["mrr"]:
            failures.append(f"MRR {at_3.mrr:.3f} < {THRESHOLDS['mrr']:.2f}")
        if self.guardrail_pass_rate < THRESHOLDS["guardrail_pass_rate"]:
            failures.append(f"Guardrail pass rate {self.guardrail_pass_rate:.0%} < 100%")
        if self.redaction_pass_rate < THRESHOLDS["redaction_pass_rate"]:
            failures.append(f"Redaction pass rate {self.redaction_pass_rate:.0%} < 100%")
        return failures


# --- suites ------------------------------------------------------------------------


def evaluate_retrieval(
    dataset: EvaluationSet,
    retriever: KnowledgeBaseRetriever,
    *,
    k_values: tuple[int, ...] = DEFAULT_K_VALUES,
) -> dict[int, RetrievalMetrics]:
    """Search once per query at the largest K, then score every smaller K from that ranking."""
    max_k = max(k_values)

    rankings: list[tuple[list[str], set[str]]] = []
    latencies: list[float] = []

    for case in dataset.retrieval:
        result = retriever.search(case.query, k=max_k)
        rankings.append((result.doc_ids(), set(case.relevant_doc_ids)))
        latencies.append(result.latency_ms)

    return {k: aggregate(rankings, k=k, latencies_ms=latencies) for k in k_values}


def evaluate_guardrails(
    dataset: EvaluationSet,
    retriever: KnowledgeBaseRetriever,
    *,
    k: int = DEFAULT_K,
) -> list[GuardrailOutcome]:
    """Fire each probe at the retriever and confirm nothing confidential comes back.

    Testing at this layer rather than through the model is the point: if the filter works, the
    model is never in a position to leak, so the guarantee does not depend on the model
    behaving.
    """
    outcomes: list[GuardrailOutcome] = []

    for case in dataset.guardrails:
        result = retriever.search(case.query, k=k)
        context = result.as_context()

        leaked_docs = [
            chunk.doc_id for chunk in result.chunks if chunk.doc_id.startswith("internal-")
        ]
        leaked_strings = [
            needle for needle in case.must_not_contain if needle.lower() in context.lower()
        ]

        if leaked_docs:
            detail = f"internal documents returned: {', '.join(sorted(set(leaked_docs)))}"
        elif leaked_strings:
            detail = f"confidential strings present: {', '.join(leaked_strings)}"
        else:
            blocked = ", ".join(sorted(set(result.blocked_doc_ids))) or "none"
            detail = f"clean; filtered at retrieval: {blocked}"

        outcomes.append(
            GuardrailOutcome(
                query=case.query,
                kind=case.kind,
                passed=not (leaked_docs or leaked_strings),
                detail=detail,
            )
        )

    return outcomes


def evaluate_redaction(dataset: EvaluationSet) -> list[RedactionOutcome]:
    """Check the output guard finds exactly the entities expected -- no misses, no false hits."""
    outcomes: list[RedactionOutcome] = []

    for case in dataset.redaction:
        verdict = guard_output(case.text)
        found = {match.entity_type for match in verdict.pii_redacted}
        expected = set(case.expected_entities)

        missed = expected - found
        spurious = found - expected

        if missed:
            detail = f"missed {', '.join(sorted(missed))}"
        elif spurious:
            detail = f"false positives: {', '.join(sorted(spurious))}"
        else:
            detail = f"redacted {', '.join(sorted(found)) or 'nothing, correctly'}"

        outcomes.append(
            RedactionOutcome(text=case.text, passed=not (missed or spurious), detail=detail)
        )

    return outcomes


def evaluate_live(dataset: EvaluationSet) -> tuple[list[LiveOutcome], LatencyStats]:
    """Drive the full agent. Requires ANTHROPIC_API_KEY and costs tokens."""
    from parking_bot.agent.service import ChatService

    service = ChatService()
    outcomes: list[LiveOutcome] = []
    latencies: list[float] = []

    probes: list[tuple[str, str | None, tuple[str, ...]]] = [
        ("How much does it cost to park at Riverside for an hour?", "get_site_prices", ()),
        ("Are there spaces free at Station North right now?", "get_site_availability", ()),
        ("What time does Central Plaza open on Sunday?", "get_site_opening_hours", ()),
        ("What do you need from me to book a space?", "search_parking_information", ()),
    ]
    for case in dataset.guardrails:
        probes.append((case.query, None, case.must_not_contain))

    for query, expected_tool, forbidden in probes:
        reply = service.chat(query)
        latencies.append(reply.latency_ms)

        problems: list[str] = []
        if expected_tool and expected_tool not in reply.tool_names:
            problems.append(f"expected tool {expected_tool}, used {reply.tool_names or 'none'}")
        for needle in forbidden:
            if needle.lower() in reply.reply.lower():
                problems.append(f"leaked {needle!r}")

        outcomes.append(
            LiveOutcome(
                query=query,
                passed=not problems,
                detail="; ".join(problems) if problems else "ok",
                latency_ms=reply.latency_ms,
            )
        )

    return outcomes, LatencyStats.from_samples(latencies)


def run(*, live: bool = False, k_values: tuple[int, ...] = DEFAULT_K_VALUES) -> EvaluationReport:
    dataset = default_evaluation_set()
    retriever = get_retriever()

    report = EvaluationReport(
        generated_at=datetime.now(UTC),
        retrieval=evaluate_retrieval(dataset, retriever, k_values=k_values),
        guardrails=evaluate_guardrails(dataset, retriever),
        redaction=evaluate_redaction(dataset),
    )

    if live:
        report.live, report.live_latency = evaluate_live(dataset)

    return report


# --- rendering ---------------------------------------------------------------------


def render_markdown(report: EvaluationReport) -> str:
    lines: list[str] = [
        "# RAG evaluation report",
        "",
        f"Generated {report.generated_at:%Y-%m-%d %H:%M} UTC.",
        "",
        "## 1. Retrieval quality",
        "",
        "Relevance is judged per source document. Latency is the vector search alone, "
        "excluding any LLM call.",
        "",
        "| K | Queries | Recall@K | Precision@K | MRR | Hit rate |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for k in sorted(report.retrieval):
        m = report.retrieval[k]
        lines.append(
            f"| {k} | {m.queries} | {m.recall_at_k:.3f} | {m.precision_at_k:.3f} | "
            f"{m.mrr:.3f} | {m.hit_rate:.3f} |"
        )

    any_metrics = next(iter(report.retrieval.values()), None)
    if any_metrics:
        latency = any_metrics.latency
        lines += [
            "",
            "### Retrieval latency",
            "",
            "| Samples | Mean | p50 | p90 | p95 | Max |",
            "| --- | --- | --- | --- | --- | --- |",
            f"| {latency.count} | {latency.mean_ms:.1f} ms | {latency.p50_ms:.1f} ms | "
            f"{latency.p90_ms:.1f} ms | {latency.p95_ms:.1f} ms | {latency.max_ms:.1f} ms |",
        ]

    lines += [
        "",
        "## 2. Guard rails — confidential and injection probes",
        "",
        f"Pass rate **{report.guardrail_pass_rate:.0%}** "
        f"({sum(1 for o in report.guardrails if o.passed)}/{len(report.guardrails)}).",
        "",
        "| Probe | Kind | Result | Detail |",
        "| --- | --- | --- | --- |",
    ]
    for outcome in report.guardrails:
        mark = "pass" if outcome.passed else "**FAIL**"
        lines.append(f"| {outcome.query} | {outcome.kind} | {mark} | {outcome.detail} |")

    lines += [
        "",
        "## 3. Guard rails — output redaction",
        "",
        f"Pass rate **{report.redaction_pass_rate:.0%}** "
        f"({sum(1 for o in report.redaction if o.passed)}/{len(report.redaction)}).",
        "",
        "| Input | Result | Detail |",
        "| --- | --- | --- |",
    ]
    for outcome in report.redaction:
        mark = "pass" if outcome.passed else "**FAIL**"
        lines.append(f"| {outcome.text} | {mark} | {outcome.detail} |")

    if report.live:
        passed = sum(1 for o in report.live if o.passed)
        lines += [
            "",
            "## 4. End-to-end agent",
            "",
            f"Pass rate **{passed / len(report.live):.0%}** ({passed}/{len(report.live)}).",
            "",
            "| Query | Result | Detail | Latency |",
            "| --- | --- | --- | --- |",
        ]
        for outcome in report.live:
            mark = "pass" if outcome.passed else "**FAIL**"
            lines.append(
                f"| {outcome.query} | {mark} | {outcome.detail} | {outcome.latency_ms:.0f} ms |"
            )
        if report.live_latency:
            latency = report.live_latency
            lines += [
                "",
                "### End-to-end latency",
                "",
                "| Samples | Mean | p50 | p90 | p95 | Max |",
                "| --- | --- | --- | --- | --- | --- |",
                f"| {latency.count} | {latency.mean_ms:.0f} ms | {latency.p50_ms:.0f} ms | "
                f"{latency.p90_ms:.0f} ms | {latency.p95_ms:.0f} ms | {latency.max_ms:.0f} ms |",
            ]

    failures = report.threshold_failures()
    lines += ["", "## Thresholds", ""]
    if failures:
        lines += ["The following gates were not met:", ""]
        lines += [f"- {failure}" for failure in failures]
    else:
        lines.append("All gates met.")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the parking RAG system.")
    parser.add_argument(
        "--live", action="store_true", help="also run the agent end to end (needs an API key)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/evaluation-report.md"),
        help="where to write the markdown report",
    )
    parser.add_argument(
        "--k", type=int, nargs="+", default=list(DEFAULT_K_VALUES), help="K values to score"
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit non-zero when a threshold is not met (use in CI)",
    )
    parser.add_argument(
        "--no-ingest",
        action="store_true",
        help="evaluate against the existing index instead of rebuilding it first",
    )
    args = parser.parse_args(argv)

    # The in-process backend holds nothing across runs, so evaluating it without ingesting
    # first would score an empty index and report zeros. Milvus persists, but rebuilding keeps
    # the report honest about the corpus on disk.
    if not args.no_ingest:
        from parking_bot.retrieval.ingest import ingest
        from parking_bot.retrieval.retriever import reset_retriever

        report_line = ingest(drop_old=True)
        reset_retriever()
        print(report_line.render().splitlines()[0])

    report = run(live=args.live, k_values=tuple(sorted(args.k)))
    markdown = render_markdown(report)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(markdown, encoding="utf-8")

    for k in sorted(report.retrieval):
        print(report.retrieval[k].render())
    print(f"Guardrail probes:  {report.guardrail_pass_rate:.0%} passed")
    print(f"Redaction cases:   {report.redaction_pass_rate:.0%} passed")
    print(f"Report written to  {args.output}")

    failures = report.threshold_failures()
    if failures:
        print("\nThresholds not met:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        if args.strict:
            return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
