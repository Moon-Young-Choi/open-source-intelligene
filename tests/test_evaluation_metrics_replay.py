from __future__ import annotations

import pytest

from open_source_intelligene.evaluation import (
    EvaluationContractError,
    EvaluationPartition,
    MarginalForecastRecord,
    ReplayForecast,
    ReplayPolicy,
    fit_scale_calibration,
    run_long_only_replay,
    summarize_marginal_metrics,
)


def _record(
    index: int,
    *,
    horizon: int,
    mean: float,
    scale: float,
    actual: float,
    partition: EvaluationPartition = EvaluationPartition.VALIDATION,
) -> MarginalForecastRecord:
    return MarginalForecastRecord(
        observation_id=f"{index:064x}",
        fold_id="a" * 64,
        partition=partition,
        horizon=horizon,
        mean=mean,
        scale=scale,
        actual=actual,
    )


def test_scale_calibration_fits_validation_only_and_applies_by_horizon() -> None:
    validation = (
        _record(1, horizon=1, mean=0.00, scale=0.01, actual=0.01),
        _record(2, horizon=1, mean=0.01, scale=0.01, actual=0.03),
        _record(3, horizon=1, mean=-0.01, scale=0.02, actual=-0.02),
        _record(4, horizon=3, mean=0.00, scale=0.02, actual=0.01),
        _record(5, horizon=3, mean=0.01, scale=0.02, actual=-0.02),
    )

    calibration = fit_scale_calibration(validation, central_coverage=0.8)
    test_record = _record(
        6,
        horizon=1,
        mean=0.01,
        scale=0.01,
        actual=0.02,
        partition=EvaluationPartition.TEST,
    )
    calibrated = calibration.apply(test_record)

    assert len(calibration.calibration_id) == 64
    assert calibrated.partition is EvaluationPartition.TEST
    assert calibrated.scale == pytest.approx(
        test_record.scale * calibration.multiplier(1)
    )


def test_scale_calibration_rejects_test_fit() -> None:
    test_record = _record(
        1,
        horizon=1,
        mean=0.0,
        scale=0.1,
        actual=0.2,
        partition=EvaluationPartition.TEST,
    )

    with pytest.raises(EvaluationContractError, match="validation records only"):
        fit_scale_calibration((test_record,))


def test_scale_calibration_rejects_duplicate_records() -> None:
    record = _record(1, horizon=1, mean=0.0, scale=0.1, actual=0.2)

    with pytest.raises(EvaluationContractError, match="duplicate"):
        fit_scale_calibration((record, record))


def test_metric_summary_reports_probabilistic_direction_and_rank_metrics() -> None:
    records = (
        _record(1, horizon=1, mean=-0.02, scale=0.02, actual=-0.01),
        _record(2, horizon=1, mean=0.00, scale=0.02, actual=0.01),
        _record(3, horizon=1, mean=0.03, scale=0.02, actual=0.04),
    )

    summary = summarize_marginal_metrics(records)[0]

    assert summary.partition is EvaluationPartition.VALIDATION
    assert summary.horizon == 1
    assert summary.sample_count == 3
    assert summary.gaussian_nll < 0
    assert summary.gaussian_crps > 0
    assert 0 <= summary.central_coverage <= 1
    assert summary.direction_accuracy == 1
    assert summary.rank_information_coefficient == pytest.approx(1.0)


def test_metric_summary_rejects_mixed_partitions_and_duplicate_records() -> None:
    validation = _record(1, horizon=1, mean=0.0, scale=0.1, actual=0.1)
    test = _record(
        2,
        horizon=1,
        mean=0.0,
        scale=0.1,
        actual=0.1,
        partition=EvaluationPartition.TEST,
    )

    with pytest.raises(EvaluationContractError, match="mix"):
        summarize_marginal_metrics((validation, test))
    with pytest.raises(EvaluationContractError, match="duplicate"):
        summarize_marginal_metrics((validation, validation))


def _forecast(
    index: int,
    *,
    score: float,
    actual: float,
    turnover: float = 1000.0,
    tradable: bool = True,
) -> ReplayForecast:
    return ReplayForecast(
        observation_id=f"{index:064x}",
        entry_session_index=10,
        exit_session_index=11,
        expected_return=score,
        actual_return=actual,
        entry_turnover_krw=turnover,
        tradable=tradable,
    )


def test_replay_applies_rank_position_participation_and_cost_constraints() -> None:
    forecasts = (
        _forecast(1, score=0.05, actual=0.04),
        _forecast(2, score=0.04, actual=-0.01, turnover=10_000.0),
        _forecast(3, score=0.03, actual=0.10),
        _forecast(4, score=-0.01, actual=0.20),
        _forecast(5, score=0.20, actual=0.20, tradable=False),
    )
    policy = ReplayPolicy(
        gross_capital=1000.0,
        maximum_names=2,
        maximum_position_fraction=0.6,
        maximum_turnover_participation=0.2,
        entry_fee_bps=1.0,
        exit_fee_bps=1.0,
        slippage_bps_each_way=2.0,
        square_root_impact_coefficient=0.001,
    )

    result = run_long_only_replay(forecasts, policy)

    assert [trade.observation_id for trade in result.trades] == [f"{1:064x}", f"{2:064x}"]
    assert result.trades[0].position_krw == pytest.approx(200.0)
    assert result.trades[1].position_krw == pytest.approx(500.0)
    assert result.excluded_untradable == 1
    assert result.excluded_nonpositive_score == 1
    assert result.excluded_rank_capacity == 1
    assert result.total_cost_krw > 0
    assert result.net_pnl_krw == pytest.approx(
        result.gross_pnl_krw - result.total_cost_krw
    )
