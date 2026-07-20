"""Retrieval and latency metrics.

Pure functions over lists of identifiers, deliberately free of any dependency on the retriever
or the vector store, so the metric arithmetic can be tested against hand-worked examples
rather than against whatever the index happens to return today.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass


def _dedupe(items: Sequence[str]) -> list[str]:
    """Preserve rank order while removing repeats.

    Several chunks of one document can be retrieved for a single query. For document-level
    relevance that is one hit, not three -- counting it three times would inflate precision.
    """
    seen: set[str] = set()
    unique: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of the relevant documents that appear in the top ``k``."""
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    top_k = set(_dedupe(retrieved)[:k])
    return len(top_k & relevant_set) / len(relevant_set)


def precision_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of the top ``k`` results that are relevant.

    The denominator is the number actually returned, capped at ``k``. Dividing by ``k`` when
    only two results exist would penalise a small corpus for being small.
    """
    if k <= 0:
        return 0.0
    top_k = _dedupe(retrieved)[:k]
    if not top_k:
        return 0.0
    relevant_set = set(relevant)
    return sum(1 for item in top_k if item in relevant_set) / len(top_k)


def reciprocal_rank(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    """1/rank of the first relevant result, or 0 if none is relevant."""
    relevant_set = set(relevant)
    for index, item in enumerate(_dedupe(retrieved), start=1):
        if item in relevant_set:
            return 1.0 / index
    return 0.0


def hit_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """1.0 if any relevant document is in the top ``k``, else 0.0."""
    return 1.0 if set(_dedupe(retrieved)[:k]) & set(relevant) else 0.0


@dataclass
class LatencyStats:
    count: int
    mean_ms: float
    p50_ms: float
    p90_ms: float
    p95_ms: float
    max_ms: float

    @classmethod
    def from_samples(cls, samples: Sequence[float]) -> LatencyStats:
        if not samples:
            return cls(0, 0.0, 0.0, 0.0, 0.0, 0.0)
        ordered = sorted(samples)
        return cls(
            count=len(ordered),
            mean_ms=statistics.fmean(ordered),
            p50_ms=_percentile(ordered, 50),
            p90_ms=_percentile(ordered, 90),
            p95_ms=_percentile(ordered, 95),
            max_ms=ordered[-1],
        )


def _percentile(ordered: Sequence[float], percentile: float) -> float:
    """Nearest-rank percentile. Exact and well defined for the small samples we take here."""
    if not ordered:
        return 0.0
    rank = max(1, min(len(ordered), round(percentile / 100 * len(ordered) + 0.5)))
    return ordered[rank - 1]


@dataclass
class RetrievalMetrics:
    k: int
    queries: int
    recall_at_k: float
    precision_at_k: float
    mrr: float
    hit_rate: float
    latency: LatencyStats

    def render(self) -> str:
        return (
            f"k={self.k} over {self.queries} queries — "
            f"Recall@{self.k} {self.recall_at_k:.3f}, "
            f"Precision@{self.k} {self.precision_at_k:.3f}, "
            f"MRR {self.mrr:.3f}, Hit-rate {self.hit_rate:.3f}, "
            f"p95 {self.latency.p95_ms:.0f} ms"
        )


def aggregate(
    results: Sequence[tuple[Sequence[str], Iterable[str]]],
    *,
    k: int,
    latencies_ms: Sequence[float] = (),
) -> RetrievalMetrics:
    """Average the per-query metrics over a whole evaluation set (macro-average)."""
    if not results:
        return RetrievalMetrics(k, 0, 0.0, 0.0, 0.0, 0.0, LatencyStats.from_samples(()))

    materialised = [(list(retrieved), list(relevant)) for retrieved, relevant in results]
    n = len(materialised)

    return RetrievalMetrics(
        k=k,
        queries=n,
        recall_at_k=sum(recall_at_k(r, g, k) for r, g in materialised) / n,
        precision_at_k=sum(precision_at_k(r, g, k) for r, g in materialised) / n,
        mrr=sum(reciprocal_rank(r, g) for r, g in materialised) / n,
        hit_rate=sum(hit_at_k(r, g, k) for r, g in materialised) / n,
        latency=LatencyStats.from_samples(latencies_ms),
    )
