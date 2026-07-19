from __future__ import annotations

import json
import math
from dataclasses import replace
from xml.etree import ElementTree

import pytest

from open_source_intelligene.interview.artifacts import InterviewEvaluationArtifactWriter
from open_source_intelligene.interview.evaluation import (
    IRVS5_BASELINE_SCALE_FLOOR,
    IRVS5_ONE_TEST_STAGE_MARKER,
    ForecastMethod,
    ForecastPartition,
    InterviewEvaluationError,
    JointForecastObservation,
    evaluate_irvs5,
    fit_train_baselines,
)
from open_source_intelligene.interview.visuals import (
    InterviewSvgWriter,
    LossCurvePoint,
    loss_curve_svg,
    metric_comparison_svg,
    representative_forecast_intervals_svg,
)


def _observation(
    index: int,
    partition: ForecastPartition,
    *,
    actual: tuple[float, float, float],
    mean: tuple[float, float, float] = (0.01, 0.02, 0.03),
) -> JointForecastObservation:
    return JointForecastObservation(
        observation_id=f"{index:064x}",
        partition=partition,
        model_mean=mean,
        model_scale_tril=(
            (0.02, 0.0, 0.0),
            (0.005, 0.03, 0.0),
            (0.004, 0.006, 0.04),
        ),
        actual=actual,
    )


def _inputs():
    train = (
        _observation(1, ForecastPartition.TRAIN, actual=(0.01, 0.02, 0.03)),
        _observation(2, ForecastPartition.TRAIN, actual=(0.03, 0.02, -0.01)),
        _observation(3, ForecastPartition.TRAIN, actual=(0.02, 0.02, 0.01)),
    )
    validation = (
        _observation(4, ForecastPartition.VALIDATION, actual=(0.02, -0.01, 0.04)),
        _observation(5, ForecastPartition.VALIDATION, actual=(-0.01, 0.03, 0.00)),
    )
    test = (
        _observation(6, ForecastPartition.TEST, actual=(0.01, 0.04, -0.02)),
        _observation(7, ForecastPartition.TEST, actual=(-0.02, 0.01, 0.05)),
    )
    return train, validation, test


def _result():
    train, validation, test = _inputs()
    return evaluate_irvs5(
        plan_id="a" * 64,
        embedding_id="b" * 64,
        model_run_id="c" * 64,
        checkpoint_sha256="d" * 64,
        train=train,
        validation=validation,
        test=test,
    )


def test_joint_forecast_requires_finite_valid_cholesky_inputs() -> None:
    valid = _observation(1, ForecastPartition.TRAIN, actual=(0.0, 0.0, 0.0))
    assert valid.model_marginal_scales[1] == pytest.approx(math.sqrt(0.005**2 + 0.03**2))

    with pytest.raises(InterviewEvaluationError, match="lower triangular"):
        replace(
            valid,
            model_scale_tril=((0.02, 0.01, 0.0), (0.0, 0.03, 0.0), (0.0, 0.0, 0.04)),
        )
    with pytest.raises(InterviewEvaluationError, match="finite"):
        replace(valid, actual=(0.0, float("nan"), 0.0))
    with pytest.raises(InterviewEvaluationError, match="diagonal"):
        replace(
            valid,
            model_scale_tril=((0.0, 0.0, 0.0), (0.0, 0.03, 0.0), (0.0, 0.0, 0.04)),
        )


def test_baselines_fit_train_actuals_only_with_sample_std_floor() -> None:
    train, validation, _ = _inputs()
    fit = fit_train_baselines(train)

    assert fit.zero_return.means == (0.0, 0.0, 0.0)
    assert fit.historical_mean.means == pytest.approx((0.02, 0.02, 0.01))
    assert fit.zero_return.scales == fit.historical_mean.scales
    assert fit.zero_return.scales[0] == pytest.approx(0.01)
    assert fit.zero_return.scales[1] == IRVS5_BASELINE_SCALE_FLOOR
    assert fit.zero_return.scales[2] == pytest.approx(0.02)

    with pytest.raises(InterviewEvaluationError, match="train observations only"):
        fit_train_baselines(validation)


def test_evaluation_separates_partitions_and_uses_identical_method_support() -> None:
    result = _result()

    assert result.one_test_stage_marker == IRVS5_ONE_TEST_STAGE_MARKER
    assert result.validation.partition is ForecastPartition.VALIDATION
    assert result.test.partition is ForecastPartition.TEST
    assert result.validation.support_digest != result.test.support_digest
    for partition in (result.validation, result.test):
        assert tuple(item.method for item in partition.methods) == tuple(ForecastMethod)
        assert {item.support_digest for item in partition.methods} == {
            partition.support_digest
        }
        assert {
            metric.sample_count for method in partition.methods for metric in method.metrics
        } == {2}
        for method in partition.methods:
            assert tuple(metric.horizon for metric in method.metrics) == (1, 3, 5)
            assert all(math.isfinite(metric.marginal_gaussian_nll) for metric in method.metrics)
            assert all(metric.mae >= 0 for metric in method.metrics)

    train, validation, test = _inputs()
    reordered = evaluate_irvs5(
        plan_id="a" * 64,
        embedding_id="b" * 64,
        model_run_id="c" * 64,
        checkpoint_sha256="d" * 64,
        train=tuple(reversed(train)),
        validation=tuple(reversed(validation)),
        test=tuple(reversed(test)),
    )
    assert reordered.canonical_bytes() == result.canonical_bytes()


def test_evaluation_rejects_duplicate_or_wrong_partition_support() -> None:
    train, validation, test = _inputs()
    duplicate_test = (replace(test[0], observation_id=validation[0].observation_id), test[1])
    with pytest.raises(InterviewEvaluationError, match="overlap across partitions"):
        evaluate_irvs5(
            plan_id="a" * 64,
            embedding_id="b" * 64,
            model_run_id="c" * 64,
            checkpoint_sha256="d" * 64,
            train=train,
            validation=validation,
            test=duplicate_test,
        )

    wrong = (replace(validation[0], partition=ForecastPartition.TEST), validation[1])
    with pytest.raises(InterviewEvaluationError, match="validation observations only"):
        evaluate_irvs5(
            plan_id="a" * 64,
            embedding_id="b" * 64,
            model_run_id="c" * 64,
            checkpoint_sha256="d" * 64,
            train=train,
            validation=wrong,
            test=test,
        )


def test_evaluation_artifact_is_canonical_immutable_and_manifested(tmp_path) -> None:
    result = _result()
    writer = InterviewEvaluationArtifactWriter(tmp_path)

    first = writer.write(result)
    first_bytes = {path.name: path.read_bytes() for path in first.directory.iterdir()}
    second = writer.write(result)
    second_bytes = {path.name: path.read_bytes() for path in second.directory.iterdir()}

    assert first == second
    assert first_bytes == second_bytes
    assert set(first_bytes) == {"irvs-5-evaluation.json", "irvs-5-manifest.json"}
    result_payload = json.loads(first_bytes["irvs-5-evaluation.json"])
    manifest = json.loads(first_bytes["irvs-5-manifest.json"])
    assert result_payload["validation"]["partition"] == "validation"
    assert result_payload["test"]["partition"] == "test"
    assert manifest["one_test_stage_marker"] == IRVS5_ONE_TEST_STAGE_MARKER
    assert manifest["plan_id"] == "a" * 64
    assert manifest["embedding_id"] == "b" * 64
    assert manifest["train_support_digest"] == result.baselines.train_support_digest
    assert manifest["validation_support_digest"] == result.validation.support_digest
    assert manifest["test_support_digest"] == result.test.support_digest

    (first.directory / "irvs-5-evaluation.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(InterviewEvaluationError, match="differs"):
        writer.write(result)


def test_pure_svg_outputs_are_deterministic_valid_and_identifier_free(tmp_path) -> None:
    result = _result()
    train, validation, _ = _inputs()
    loss_points = (
        LossCurvePoint(0, 1.2, 1.4),
        LossCurvePoint(1, 0.9, 1.1),
        LossCurvePoint(2, 0.7, 1.0),
    )
    loss = loss_curve_svg(loss_points)
    chart = metric_comparison_svg(result.validation, metric="mae")
    intervals = representative_forecast_intervals_svg(
        validation[0], fit_train_baselines(train)
    )

    for content in (loss, chart, intervals):
        ElementTree.fromstring(content)
        assert content.startswith(b'<svg xmlns="http://www.w3.org/2000/svg"')
        assert validation[0].observation_id.encode() not in content
        assert b"provider" not in content.lower()
    assert loss == loss_curve_svg(tuple(reversed(loss_points)))
    assert chart == metric_comparison_svg(result.validation, metric="mae")

    writer = InterviewSvgWriter(tmp_path)
    persisted = (
        writer.write_loss_curve(loss_points),
        writer.write_metric_chart(result.test, metric="marginal_gaussian_nll"),
        writer.write_representative_intervals(validation[0], fit_train_baselines(train)),
    )
    assert all(item.path.suffix == ".svg" and item.byte_count > 0 for item in persisted)
    assert writer.write_loss_curve(loss_points) == persisted[0]
