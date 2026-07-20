"""Metric arithmetic, checked against hand-worked examples."""

from __future__ import annotations

import pytest

from parking_bot.evaluation.metrics import (
    LatencyStats,
    aggregate,
    hit_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_counts_relevant_documents_found() -> None:
    # two of the three relevant documents are in the top 3
    assert recall_at_k(["a", "b", "x", "c"], ["a", "b", "c"], 3) == pytest.approx(2 / 3)


def test_recall_is_one_when_everything_relevant_is_retrieved() -> None:
    assert recall_at_k(["a", "b"], ["a", "b"], 2) == 1.0


def test_recall_is_zero_when_nothing_relevant_is_retrieved() -> None:
    assert recall_at_k(["x", "y"], ["a"], 2) == 0.0


def test_recall_with_no_relevant_documents_is_zero() -> None:
    assert recall_at_k(["a"], [], 3) == 0.0


def test_precision_counts_relevant_among_returned() -> None:
    assert precision_at_k(["a", "x", "y", "z"], ["a"], 4) == pytest.approx(0.25)


def test_precision_denominator_is_capped_at_results_returned() -> None:
    """Two results, both relevant, is precision 1.0 -- not 0.4 for failing to return five."""
    assert precision_at_k(["a", "b"], ["a", "b"], 5) == 1.0


def test_precision_of_empty_results_is_zero() -> None:
    assert precision_at_k([], ["a"], 3) == 0.0
    assert precision_at_k(["a"], ["a"], 0) == 0.0


def test_repeated_chunks_of_one_document_count_once() -> None:
    """Three chunks of the same document is one hit, not three."""
    assert precision_at_k(["a", "a", "a", "b"], ["a"], 4) == pytest.approx(0.5)


def test_reciprocal_rank_uses_the_first_relevant_position() -> None:
    assert reciprocal_rank(["x", "a"], ["a"]) == pytest.approx(0.5)
    assert reciprocal_rank(["a", "x"], ["a"]) == 1.0
    assert reciprocal_rank(["x", "y"], ["a"]) == 0.0


def test_hit_at_k_is_binary() -> None:
    assert hit_at_k(["x", "a"], ["a"], 2) == 1.0
    assert hit_at_k(["x", "a"], ["a"], 1) == 0.0


def test_latency_stats_over_a_known_sample() -> None:
    stats = LatencyStats.from_samples([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])

    assert stats.count == 10
    assert stats.mean_ms == pytest.approx(55.0)
    assert stats.max_ms == 100
    assert stats.p50_ms <= stats.p90_ms <= stats.p95_ms <= stats.max_ms


def test_latency_stats_of_empty_sample_are_zero() -> None:
    stats = LatencyStats.from_samples([])

    assert stats.count == 0
    assert stats.p95_ms == 0.0


def test_aggregate_macro_averages_across_queries() -> None:
    results = [
        (["a", "x"], ["a"]),  # recall 1.0, precision 0.5, rr 1.0
        (["y", "b"], ["b"]),  # recall 1.0, precision 0.5, rr 0.5
    ]

    metrics = aggregate(results, k=2, latencies_ms=[5.0, 7.0])

    assert metrics.queries == 2
    assert metrics.recall_at_k == pytest.approx(1.0)
    assert metrics.precision_at_k == pytest.approx(0.5)
    assert metrics.mrr == pytest.approx(0.75)
    assert metrics.hit_rate == pytest.approx(1.0)
    assert metrics.latency.count == 2


def test_aggregate_of_nothing_is_all_zero() -> None:
    metrics = aggregate([], k=3)

    assert metrics.queries == 0
    assert metrics.recall_at_k == 0.0


def test_render_is_human_readable() -> None:
    rendered = aggregate([(["a"], ["a"])], k=1, latencies_ms=[1.0]).render()

    assert "Recall@1" in rendered
    assert "MRR" in rendered
