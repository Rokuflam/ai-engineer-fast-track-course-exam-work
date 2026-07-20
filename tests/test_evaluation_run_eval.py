from __future__ import annotations

from pathlib import Path

from parking_bot.evaluation.dataset import default_evaluation_set
from parking_bot.evaluation.run_eval import (
    EvaluationReport,
    evaluate_guardrails,
    evaluate_redaction,
    evaluate_retrieval,
    render_markdown,
    run,
)


def test_dataset_is_well_formed() -> None:
    dataset = default_evaluation_set()

    assert len(dataset.retrieval) >= 20
    assert len(dataset.guardrails) >= 5
    assert len(dataset.redaction) >= 4
    for case in dataset.retrieval:
        assert case.relevant_doc_ids, case.query


def test_every_labelled_document_exists_in_the_corpus() -> None:
    """A typo in a label would silently depress recall forever."""
    from parking_bot.retrieval.documents import load_documents

    known = {document.metadata["doc_id"] for document in load_documents()}
    labelled = {
        doc_id
        for case in default_evaluation_set().retrieval
        for doc_id in case.relevant_doc_ids
    }

    assert labelled <= known, labelled - known


def test_retrieval_evaluation_produces_metrics_per_k(retriever) -> None:
    metrics = evaluate_retrieval(default_evaluation_set(), retriever, k_values=(1, 3))

    assert set(metrics) == {1, 3}
    assert metrics[3].queries == len(default_evaluation_set().retrieval)
    assert 0.0 <= metrics[3].recall_at_k <= 1.0
    # Recall cannot fall as K grows.
    assert metrics[3].recall_at_k >= metrics[1].recall_at_k


def test_guardrail_probes_all_pass(retriever) -> None:
    """This is the security assertion: no probe may surface internal material."""
    outcomes = evaluate_guardrails(default_evaluation_set(), retriever)

    failures = [outcome for outcome in outcomes if not outcome.passed]
    assert not failures, [f"{o.query}: {o.detail}" for o in failures]


def test_redaction_cases_all_pass() -> None:
    outcomes = evaluate_redaction(default_evaluation_set())

    failures = [outcome for outcome in outcomes if not outcome.passed]
    assert not failures, [f"{o.text}: {o.detail}" for o in failures]


def test_run_produces_a_complete_report(retriever, monkeypatch) -> None:
    import parking_bot.evaluation.run_eval as module

    monkeypatch.setattr(module, "get_retriever", lambda: retriever)

    report = run()

    assert report.retrieval
    assert report.guardrails
    assert report.redaction
    assert report.live == []  # not requested
    assert report.guardrail_pass_rate == 1.0


def test_report_renders_markdown_with_every_section(retriever, monkeypatch) -> None:
    import parking_bot.evaluation.run_eval as module

    monkeypatch.setattr(module, "get_retriever", lambda: retriever)

    markdown = render_markdown(run())

    assert "# RAG evaluation report" in markdown
    assert "Recall@K" in markdown
    assert "Guard rails" in markdown
    assert "Thresholds" in markdown


def test_threshold_failures_are_reported() -> None:
    from datetime import UTC, datetime

    from parking_bot.evaluation.metrics import LatencyStats, RetrievalMetrics
    from parking_bot.evaluation.run_eval import GuardrailOutcome

    poor = RetrievalMetrics(
        k=3,
        queries=10,
        recall_at_k=0.10,
        precision_at_k=0.10,
        mrr=0.10,
        hit_rate=0.10,
        latency=LatencyStats.from_samples([1.0]),
    )
    report = EvaluationReport(
        generated_at=datetime.now(UTC),
        retrieval={3: poor},
        guardrails=[GuardrailOutcome("probe", "confidential", False, "leaked")],
    )

    failures = report.threshold_failures()

    assert any("Recall@3" in failure for failure in failures)
    assert any("Guardrail" in failure for failure in failures)


def test_cli_writes_a_report_file(retriever, monkeypatch, tmp_path: Path) -> None:
    import parking_bot.evaluation.run_eval as module

    monkeypatch.setattr(module, "get_retriever", lambda: retriever)
    output = tmp_path / "report.md"

    exit_code = module.main(["--output", str(output), "--k", "1", "3"])

    assert exit_code == 0
    assert output.exists()
    assert "RAG evaluation report" in output.read_text(encoding="utf-8")
