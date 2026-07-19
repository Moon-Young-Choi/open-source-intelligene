"""Encoder-independent IRVS-5 probabilistic evaluation.

The module accepts already-produced joint Gaussian forecasts.  It deliberately
does not import an encoder, trainer, dataset reader, or the repository's wider
reporting API.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from enum import StrEnum
from statistics import NormalDist
from typing import Iterable


IRVS5_HORIZONS = (1, 3, 5)
IRVS5_INTERVAL_COVERAGE = 0.8
IRVS5_BASELINE_SCALE_FLOOR = 1e-4
IRVS5_RESULT_SCHEMA_VERSION = 1
IRVS5_ONE_TEST_STAGE_MARKER = "single-test-evaluation-after-validation/v1"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_NORMAL = NormalDist()
_INTERVAL_RADIUS = _NORMAL.inv_cdf((1.0 + IRVS5_INTERVAL_COVERAGE) / 2.0)


class InterviewEvaluationError(ValueError):
    """An IRVS-5 input or result violates the fixed evaluation protocol."""


class ForecastPartition(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


class ForecastMethod(StrEnum):
    MODEL = "model"
    ZERO_RETURN = "zero_return"
    TRAIN_HISTORICAL_MEAN = "train_historical_mean"


IRVS5_METHODS = tuple(ForecastMethod)


def _require_sha256(name: str, value: str) -> None:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise InterviewEvaluationError(f"{name} must be a lowercase SHA-256")


def _require_finite_vector(name: str, values: tuple[float, ...]) -> None:
    if not isinstance(values, tuple) or len(values) != len(IRVS5_HORIZONS):
        raise InterviewEvaluationError(f"{name} must contain values for horizons 1/3/5")
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
        raise InterviewEvaluationError(f"{name} must contain finite numeric values")


def _canonical_json(value: object) -> bytes:
    try:
        text = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise InterviewEvaluationError("IRVS-5 result is not strict canonical JSON") from error
    return (text + "\n").encode("utf-8")


@dataclass(frozen=True, slots=True)
class JointForecastObservation:
    """One model forecast and realized return path on fixed 1/3/5 horizons."""

    observation_id: str
    partition: ForecastPartition
    model_mean: tuple[float, ...]
    model_scale_tril: tuple[tuple[float, ...], ...]
    actual: tuple[float, ...]

    def __post_init__(self) -> None:
        _require_sha256("observation_id", self.observation_id)
        if not isinstance(self.partition, ForecastPartition):
            raise InterviewEvaluationError("Forecast partition must use ForecastPartition")
        _require_finite_vector("model_mean", self.model_mean)
        _require_finite_vector("actual", self.actual)
        width = len(IRVS5_HORIZONS)
        if not isinstance(self.model_scale_tril, tuple) or len(self.model_scale_tril) != width:
            raise InterviewEvaluationError("model_scale_tril must be a 3x3 matrix")
        for row_index, row in enumerate(self.model_scale_tril):
            if not isinstance(row, tuple) or len(row) != width:
                raise InterviewEvaluationError("model_scale_tril must be a 3x3 matrix")
            for column_index, value in enumerate(row):
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise InterviewEvaluationError("model_scale_tril must be finite")
                if column_index > row_index and value != 0:
                    raise InterviewEvaluationError("model_scale_tril must be lower triangular")
            if row[row_index] <= 0:
                raise InterviewEvaluationError("model_scale_tril diagonal must be positive")
            marginal_scale = math.sqrt(math.fsum(value * value for value in row))
            if not math.isfinite(marginal_scale) or marginal_scale <= 0:
                raise InterviewEvaluationError("model marginal scales must be finite and positive")

    @property
    def model_marginal_scales(self) -> tuple[float, ...]:
        return tuple(math.sqrt(math.fsum(value * value for value in row)) for row in self.model_scale_tril)


def support_digest(
    observations: Iterable[JointForecastObservation],
    *,
    expected_partition: ForecastPartition,
) -> str:
    """Hash the exact observation/horizon support after strict partition checks."""

    values = tuple(observations)
    if not values:
        raise InterviewEvaluationError("Evaluation support cannot be empty")
    if any(item.partition is not expected_partition for item in values):
        raise InterviewEvaluationError(
            f"Expected {expected_partition.value} observations only"
        )
    identifiers = [item.observation_id for item in values]
    if len(identifiers) != len(set(identifiers)):
        raise InterviewEvaluationError("Evaluation support repeats an observation ID")
    return hashlib.sha256(
        _canonical_json(
            {
                "horizons": list(IRVS5_HORIZONS),
                "observation_ids": sorted(identifiers),
                "partition": expected_partition.value,
            }
        )
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class BaselineParameters:
    method: ForecastMethod
    means: tuple[float, ...]
    scales: tuple[float, ...]
    train_sample_count: int
    train_support_digest: str
    scale_floor: float = field(default=IRVS5_BASELINE_SCALE_FLOOR, init=False)

    def __post_init__(self) -> None:
        if self.method not in {
            ForecastMethod.ZERO_RETURN,
            ForecastMethod.TRAIN_HISTORICAL_MEAN,
        }:
            raise InterviewEvaluationError("Baseline parameters require a baseline method")
        _require_finite_vector("baseline means", self.means)
        _require_finite_vector("baseline scales", self.scales)
        if any(value < self.scale_floor for value in self.scales):
            raise InterviewEvaluationError("Baseline scale lies below the fixed floor")
        if type(self.train_sample_count) is not int or self.train_sample_count < 2:
            raise InterviewEvaluationError("Baseline fitting requires at least two train rows")
        _require_sha256("train_support_digest", self.train_support_digest)

    def to_mapping(self) -> dict[str, object]:
        return {
            "means": list(self.means),
            "method": self.method.value,
            "scale_floor": self.scale_floor,
            "scales": list(self.scales),
            "train_sample_count": self.train_sample_count,
            "train_support_digest": self.train_support_digest,
        }


@dataclass(frozen=True, slots=True)
class TrainBaselineFit:
    zero_return: BaselineParameters
    historical_mean: BaselineParameters

    def __post_init__(self) -> None:
        if self.zero_return.method is not ForecastMethod.ZERO_RETURN:
            raise InterviewEvaluationError("Zero-return baseline is mislabelled")
        if self.historical_mean.method is not ForecastMethod.TRAIN_HISTORICAL_MEAN:
            raise InterviewEvaluationError("Historical-mean baseline is mislabelled")
        if (
            self.zero_return.train_support_digest
            != self.historical_mean.train_support_digest
            or self.zero_return.train_sample_count != self.historical_mean.train_sample_count
            or self.zero_return.scales != self.historical_mean.scales
        ):
            raise InterviewEvaluationError("Baselines were not fit on identical train support")

    @property
    def train_support_digest(self) -> str:
        return self.zero_return.train_support_digest

    def for_method(self, method: ForecastMethod) -> BaselineParameters:
        if method is ForecastMethod.ZERO_RETURN:
            return self.zero_return
        if method is ForecastMethod.TRAIN_HISTORICAL_MEAN:
            return self.historical_mean
        raise InterviewEvaluationError("The model has no fitted baseline parameters")

    def to_mapping(self) -> dict[str, object]:
        return {
            "historical_mean": self.historical_mean.to_mapping(),
            "zero_return": self.zero_return.to_mapping(),
        }


def fit_train_baselines(
    train: tuple[JointForecastObservation, ...],
) -> TrainBaselineFit:
    """Fit both fixed baselines from TRAIN actuals and no other partition."""

    digest = support_digest(train, expected_partition=ForecastPartition.TRAIN)
    if len(train) < 2:
        raise InterviewEvaluationError("Train sample standard deviation needs two rows")
    ordered = tuple(sorted(train, key=lambda item: item.observation_id))
    columns = tuple(tuple(item.actual[index] for item in ordered) for index in range(3))
    means = tuple(math.fsum(column) / len(column) for column in columns)
    scales: list[float] = []
    for mean, column in zip(means, columns, strict=True):
        variance = math.fsum((value - mean) ** 2 for value in column) / (len(column) - 1)
        scales.append(max(math.sqrt(max(variance, 0.0)), IRVS5_BASELINE_SCALE_FLOOR))
    common = {
        "scales": tuple(scales),
        "train_sample_count": len(train),
        "train_support_digest": digest,
    }
    return TrainBaselineFit(
        zero_return=BaselineParameters(
            method=ForecastMethod.ZERO_RETURN,
            means=(0.0, 0.0, 0.0),
            **common,
        ),
        historical_mean=BaselineParameters(
            method=ForecastMethod.TRAIN_HISTORICAL_MEAN,
            means=means,
            **common,
        ),
    )


@dataclass(frozen=True, slots=True)
class HorizonMetricResult:
    horizon: int
    sample_count: int
    marginal_gaussian_nll: float
    gaussian_crps: float
    mae: float
    direction_accuracy: float
    interval_coverage_80: float

    def __post_init__(self) -> None:
        if self.horizon not in IRVS5_HORIZONS or self.sample_count <= 0:
            raise InterviewEvaluationError("Metric horizon/sample count is invalid")
        numeric = (
            self.marginal_gaussian_nll,
            self.gaussian_crps,
            self.mae,
            self.direction_accuracy,
            self.interval_coverage_80,
        )
        if any(not math.isfinite(value) for value in numeric):
            raise InterviewEvaluationError("Evaluation metrics must be finite")
        if self.gaussian_crps < 0 or self.mae < 0:
            raise InterviewEvaluationError("CRPS and MAE cannot be negative")
        if not 0 <= self.direction_accuracy <= 1 or not 0 <= self.interval_coverage_80 <= 1:
            raise InterviewEvaluationError("Accuracy and coverage must lie in [0, 1]")

    def to_mapping(self) -> dict[str, object]:
        return {
            "direction_accuracy": self.direction_accuracy,
            "gaussian_crps": self.gaussian_crps,
            "horizon": self.horizon,
            "interval_coverage_80": self.interval_coverage_80,
            "mae": self.mae,
            "marginal_gaussian_nll": self.marginal_gaussian_nll,
            "sample_count": self.sample_count,
        }


@dataclass(frozen=True, slots=True)
class MethodEvaluation:
    method: ForecastMethod
    partition: ForecastPartition
    support_digest: str
    metrics: tuple[HorizonMetricResult, ...]

    def __post_init__(self) -> None:
        if self.partition not in {ForecastPartition.VALIDATION, ForecastPartition.TEST}:
            raise InterviewEvaluationError("Method evaluation must be validation or test")
        _require_sha256("support_digest", self.support_digest)
        if tuple(item.horizon for item in self.metrics) != IRVS5_HORIZONS:
            raise InterviewEvaluationError("Method metrics must cover ordered horizons 1/3/5")
        if len({item.sample_count for item in self.metrics}) != 1:
            raise InterviewEvaluationError("Method horizon sample counts differ")

    def to_mapping(self) -> dict[str, object]:
        return {
            "method": self.method.value,
            "metrics": [item.to_mapping() for item in self.metrics],
            "partition": self.partition.value,
            "support_digest": self.support_digest,
        }


@dataclass(frozen=True, slots=True)
class PartitionEvaluation:
    partition: ForecastPartition
    support_digest: str
    methods: tuple[MethodEvaluation, ...]

    def __post_init__(self) -> None:
        if self.partition not in {ForecastPartition.VALIDATION, ForecastPartition.TEST}:
            raise InterviewEvaluationError("Partition result must be validation or test")
        _require_sha256("support_digest", self.support_digest)
        if tuple(item.method for item in self.methods) != IRVS5_METHODS:
            raise InterviewEvaluationError("Partition methods differ from the IRVS-5 protocol")
        for method in self.methods:
            if method.partition is not self.partition or method.support_digest != self.support_digest:
                raise InterviewEvaluationError("Methods were not scored on identical support")
        counts = {tuple(metric.sample_count for metric in item.metrics) for item in self.methods}
        if len(counts) != 1:
            raise InterviewEvaluationError("Method sample counts differ")

    def method(self, method: ForecastMethod) -> MethodEvaluation:
        return next(item for item in self.methods if item.method is method)

    def to_mapping(self) -> dict[str, object]:
        return {
            "methods": [item.to_mapping() for item in self.methods],
            "partition": self.partition.value,
            "support_digest": self.support_digest,
        }


def _metric_summary(
    records: tuple[tuple[float, float, float], ...],
    *,
    horizon: int,
) -> HorizonMetricResult:
    nll: list[float] = []
    crps: list[float] = []
    absolute_errors: list[float] = []
    direction = 0
    covered = 0
    for mean, scale, actual in records:
        standardized = (actual - mean) / scale
        if not math.isfinite(standardized):
            raise InterviewEvaluationError("Standardized forecast residual is non-finite")
        squared = standardized * standardized
        if not math.isfinite(squared):
            raise InterviewEvaluationError("Standardized forecast residual overflowed")
        nll_value = 0.5 * math.log(2.0 * math.pi) + math.log(scale) + 0.5 * squared
        density = math.exp(-0.5 * squared) / math.sqrt(2.0 * math.pi)
        cumulative = _NORMAL.cdf(standardized)
        crps_value = (
            scale
            * (
                standardized * (2.0 * cumulative - 1.0)
                + 2.0 * density
                - 1.0 / math.sqrt(math.pi)
            )
        )
        absolute_error = abs(actual - mean)
        radius = _INTERVAL_RADIUS * scale
        if any(
            not math.isfinite(value)
            for value in (nll_value, crps_value, absolute_error, radius)
        ):
            raise InterviewEvaluationError("Derived forecast metric is non-finite")
        nll.append(nll_value)
        crps.append(crps_value)
        absolute_errors.append(absolute_error)
        direction += (mean >= 0.0) == (actual >= 0.0)
        covered += absolute_error <= radius
    count = len(records)
    return HorizonMetricResult(
        horizon=horizon,
        sample_count=count,
        marginal_gaussian_nll=math.fsum(nll) / count,
        gaussian_crps=math.fsum(crps) / count,
        mae=math.fsum(absolute_errors) / count,
        direction_accuracy=direction / count,
        interval_coverage_80=covered / count,
    )


def _evaluate_method(
    observations: tuple[JointForecastObservation, ...],
    *,
    partition: ForecastPartition,
    method: ForecastMethod,
    baselines: TrainBaselineFit,
) -> MethodEvaluation:
    digest = support_digest(observations, expected_partition=partition)
    per_horizon: list[HorizonMetricResult] = []
    baseline = None if method is ForecastMethod.MODEL else baselines.for_method(method)
    for index, horizon in enumerate(IRVS5_HORIZONS):
        records: list[tuple[float, float, float]] = []
        for observation in sorted(observations, key=lambda item: item.observation_id):
            if baseline is None:
                mean = observation.model_mean[index]
                scale = observation.model_marginal_scales[index]
            else:
                mean = baseline.means[index]
                scale = baseline.scales[index]
            records.append((mean, scale, observation.actual[index]))
        per_horizon.append(_metric_summary(tuple(records), horizon=horizon))
    return MethodEvaluation(method, partition, digest, tuple(per_horizon))


def _evaluate_partition(
    observations: tuple[JointForecastObservation, ...],
    *,
    partition: ForecastPartition,
    baselines: TrainBaselineFit,
) -> PartitionEvaluation:
    digest = support_digest(observations, expected_partition=partition)
    methods = tuple(
        _evaluate_method(
            observations,
            partition=partition,
            method=method,
            baselines=baselines,
        )
        for method in IRVS5_METHODS
    )
    return PartitionEvaluation(partition, digest, methods)


@dataclass(frozen=True, slots=True)
class InterviewEvaluationResult:
    plan_id: str
    embedding_id: str
    model_run_id: str
    checkpoint_sha256: str
    baselines: TrainBaselineFit
    validation: PartitionEvaluation
    test: PartitionEvaluation
    one_test_stage_marker: str = field(default=IRVS5_ONE_TEST_STAGE_MARKER, init=False)
    schema_version: int = field(default=IRVS5_RESULT_SCHEMA_VERSION, init=False)

    def __post_init__(self) -> None:
        for name, value in (
            ("plan_id", self.plan_id),
            ("embedding_id", self.embedding_id),
            ("model_run_id", self.model_run_id),
            ("checkpoint_sha256", self.checkpoint_sha256),
        ):
            _require_sha256(name, value)
        if self.validation.partition is not ForecastPartition.VALIDATION:
            raise InterviewEvaluationError("Validation result is mispartitioned")
        if self.test.partition is not ForecastPartition.TEST:
            raise InterviewEvaluationError("Test result is mispartitioned")
        if self.validation.support_digest == self.test.support_digest:
            raise InterviewEvaluationError("Validation and test support must be distinct")

    @property
    def result_id(self) -> str:
        return hashlib.sha256(self.canonical_bytes(include_result_id=False)).hexdigest()

    def to_mapping(self, *, include_result_id: bool = True) -> dict[str, object]:
        value: dict[str, object] = {
            "baselines": self.baselines.to_mapping(),
            "checkpoint_sha256": self.checkpoint_sha256,
            "embedding_id": self.embedding_id,
            "horizons": list(IRVS5_HORIZONS),
            "interval_coverage": IRVS5_INTERVAL_COVERAGE,
            "model_run_id": self.model_run_id,
            "one_test_stage_marker": self.one_test_stage_marker,
            "plan_id": self.plan_id,
            "schema_version": self.schema_version,
            "test": self.test.to_mapping(),
            "validation": self.validation.to_mapping(),
        }
        if include_result_id:
            value["result_id"] = self.result_id
        return value

    def canonical_bytes(self, *, include_result_id: bool = True) -> bytes:
        return _canonical_json(self.to_mapping(include_result_id=include_result_id))


def evaluate_irvs5(
    *,
    plan_id: str,
    embedding_id: str,
    model_run_id: str,
    checkpoint_sha256: str,
    train: tuple[JointForecastObservation, ...],
    validation: tuple[JointForecastObservation, ...],
    test: tuple[JointForecastObservation, ...],
) -> InterviewEvaluationResult:
    """Fit on TRAIN and evaluate one validation stage plus one test stage."""

    all_identifiers = [
        item.observation_id for partition in (train, validation, test) for item in partition
    ]
    if len(all_identifiers) != len(set(all_identifiers)):
        raise InterviewEvaluationError("Observation IDs overlap across partitions")
    baselines = fit_train_baselines(train)
    validation_result = _evaluate_partition(
        validation,
        partition=ForecastPartition.VALIDATION,
        baselines=baselines,
    )
    test_result = _evaluate_partition(
        test,
        partition=ForecastPartition.TEST,
        baselines=baselines,
    )
    return InterviewEvaluationResult(
        plan_id=plan_id,
        embedding_id=embedding_id,
        model_run_id=model_run_id,
        checkpoint_sha256=checkpoint_sha256,
        baselines=baselines,
        validation=validation_result,
        test=test_result,
    )
