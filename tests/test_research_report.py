from __future__ import annotations

import pytest

from open_source_intelligene.evaluation import (
    REQUIRED_ABLATIONS,
    AblationDelta,
    EvaluationPartition,
    HorizonMetricSummary,
    ReplaySummary,
)
from open_source_intelligene.reporting import (
    ClaimScope,
    ReportOutputError,
    ResearchEvaluationReport,
    ResearchReportWriter,
)


def _metric(
    horizon: int,
    partition: EvaluationPartition,
) -> HorizonMetricSummary:
    return HorizonMetricSummary(
        partition=partition,
        horizon=horizon,
        sample_count=12,
        gaussian_nll=0.5 + horizon / 100,
        gaussian_crps=0.02,
        central_coverage=0.75,
        calibration_error=0.05,
        direction_accuracy=0.6,
        rank_information_coefficient=0.2,
    )


def _report() -> ResearchEvaluationReport:
    validation_metrics = tuple(
        _metric(horizon, EvaluationPartition.VALIDATION) for horizon in (1, 3, 5)
    )
    test_metrics = tuple(
        _metric(horizon, EvaluationPartition.TEST) for horizon in (1, 3, 5)
    )
    replay = ReplaySummary(
        trades=(),
        excluded_untradable=1,
        excluded_nonpositive_score=2,
        excluded_rank_capacity=3,
        gross_pnl_krw=0.0,
        total_cost_krw=0.0,
        net_pnl_krw=0.0,
        deployed_capital_krw=0.0,
    )
    deltas = tuple(
        AblationDelta(
            kind=kind,
            gaussian_nll_delta_from_full=0.1,
            direction_accuracy_delta_from_full=-0.05,
        )
        for kind in REQUIRED_ABLATIONS[1:]
    )
    return ResearchEvaluationReport(
        forecast_report_id="1" * 64,
        model_run_id="2" * 64,
        checkpoint_sha256="3" * 64,
        selection_id="4" * 64,
        calibration_id="5" * 64,
        walk_forward_plan_id="6" * 64,
        ablation_plan_id="7" * 64,
        claim_scope=ClaimScope.SYNTHETIC_CONTRACT_ONLY,
        observation_count=12,
        issuer_count=4,
        fold_count=2,
        validation_metrics=validation_metrics,
        sealed_test_metrics=test_metrics,
        replay=replay,
        ablation_deltas=deltas,
        limitations=(
            "Synthetic examples do not estimate real-source performance.",
            "Costs are contract-test parameters, not a market-impact estimate.",
        ),
        sealed_test_opened_after_selection=True,
    )


def test_research_report_writer_is_byte_identical_and_marks_claim_scope(tmp_path) -> None:
    report = _report()
    writer = ResearchReportWriter(tmp_path)

    first = writer.write(report)
    first_bytes = {path.name: path.read_bytes() for path in first.directory.iterdir()}
    second = writer.write(report)
    second_bytes = {path.name: path.read_bytes() for path in second.directory.iterdir()}

    assert first.evaluation_report_id == report.evaluation_report_id
    assert first_bytes == second_bytes
    markdown = first_bytes["evaluation-report.md"].decode("utf-8")
    assert "synthetic_contract_only" in markdown
    assert "not evidence of predictive" in markdown
    assert set(first_bytes) == {
        "evaluation-report.json",
        "evaluation-report.md",
        "evaluation-manifest.json",
    }


def test_research_report_writer_rejects_existing_drift(tmp_path) -> None:
    report = _report()
    writer = ResearchReportWriter(tmp_path)
    persisted = writer.write(report)
    (persisted.directory / "evaluation-report.md").write_text("drift\n", encoding="utf-8")

    with pytest.raises(ReportOutputError, match="differs"):
        writer.write(report)
