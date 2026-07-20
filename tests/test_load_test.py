"""The load harness itself.

A benchmark that silently measures nothing is worse than no benchmark, so these check that the
harness runs the work, times it, counts failures and reports *why* they failed. Iteration
counts are tiny: the point is the mechanism, not the numbers.
"""

from __future__ import annotations

import pytest

from parking_bot.evaluation.load_test import (
    SUITES,
    LoadResult,
    _run_concurrently,
    render_markdown,
    run,
)


def test_the_harness_runs_every_iteration() -> None:
    seen: list[int] = []

    result = _run_concurrently("t", seen.append, iterations=10, workers=1)

    assert sorted(seen) == list(range(10))
    assert result.iterations == 10
    assert result.failures == 0


def test_latencies_are_recorded_per_operation() -> None:
    result = _run_concurrently("t", lambda index: None, iterations=8, workers=2)

    assert result.latency.count == 8
    assert result.throughput_per_s > 0


def test_failures_are_counted_and_explained() -> None:
    """"3 failed" without a reason cannot be acted on."""

    def sometimes(index: int) -> None:
        if index % 2 == 0:
            raise ValueError("boom")

    result = _run_concurrently("t", sometimes, iterations=10, workers=1)

    assert result.failures == 5
    assert result.failure_reasons == {"ValueError: boom": 5}


def test_distinct_failures_are_bucketed_separately() -> None:
    def varied(index: int) -> None:
        raise (ValueError("a") if index % 2 else KeyError("b"))

    result = _run_concurrently("t", varied, iterations=4, workers=1)

    assert len(result.failure_reasons) == 2


def test_work_runs_across_several_threads() -> None:
    import threading

    threads: set[int] = set()
    lock = threading.Lock()

    def record(index: int) -> None:
        with lock:
            threads.add(threading.get_ident())

    _run_concurrently("t", record, iterations=40, workers=4)

    assert len(threads) > 1


@pytest.mark.parametrize("suite", sorted(SUITES))
def test_each_suite_runs_and_reports(suite: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every suite must actually execute. Two iterations is enough to prove the wiring."""
    monkeypatch.setenv("VECTOR_STORE", "memory")

    results = run(iterations=2, workers=1, suites=[suite], ledger_backend="direct")

    assert len(results) == 1
    assert results[0].iterations == 2
    assert results[0].failures == 0, results[0].failure_reasons


def test_an_unknown_suite_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown suite"):
        run(iterations=1, workers=1, suites=["nonsense"])


def test_the_ledger_suite_validates_what_it_wrote() -> None:
    """A load test that does not check its output only measures how fast it can be wrong."""
    results = run(iterations=3, workers=2, suites=["ledger"], ledger_backend="direct")

    assert any("malformed" in note for note in results[0].notes)
    assert "0 malformed" in " ".join(results[0].notes)


def test_the_report_renders_every_suite() -> None:
    from parking_bot.evaluation.metrics import LatencyStats

    results = [
        LoadResult(
            name="example",
            iterations=10,
            workers=2,
            duration_s=1.0,
            latency=LatencyStats.from_samples([1.0, 2.0, 3.0]),
            failures=1,
            notes=["a note"],
            failure_reasons={"ValueError: boom": 1},
        )
    ]

    markdown = render_markdown(results, iterations=10, workers=2)

    assert "# Load test report" in markdown
    assert "example" in markdown
    assert "## Notes" in markdown
    assert "## Failures" in markdown
    assert "ValueError: boom" in markdown


def test_the_report_omits_the_failure_section_when_clean() -> None:
    from parking_bot.evaluation.metrics import LatencyStats

    results = [
        LoadResult("clean", 5, 1, 1.0, LatencyStats.from_samples([1.0]))
    ]

    assert "## Failures" not in render_markdown(results, iterations=5, workers=1)
