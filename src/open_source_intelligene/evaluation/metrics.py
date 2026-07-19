"""Validation-only scale calibration and probabilistic forecast metrics."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from statistics import NormalDist

from .selection import EvaluationPartition
from .splits import EvaluationContractError


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_NORMAL = NormalDist()


@dataclass(frozen=True, slots=True)
class MarginalForecastRecord:
    observation_id: str
    fold_id: str
    partition: EvaluationPartition
    horizon: int
    mean: float
    scale: float
    actual: float

    def __post_init__(self) -> None:
        if not _SHA256.fullmatch(self.observation_id) or not _SHA256.fullmatch(self.fold_id):
            raise EvaluationContractError("Forecast metric IDs must be SHA-256 values")
        if self.horizon <= 0:
            raise EvaluationContractError("Forecast horizon must be positive")
        if self.scale <= 0:
            raise EvaluationContractError("Forecast scale must be positive")
        if any(not math.isfinite(value) for value in (self.mean, self.scale, self.actual)):
            raise EvaluationContractError("Forecast values must be finite")

    @property
    def record_id(self) -> str:
        payload = {
            "observation_id": self.observation_id,
            "fold_id": self.fold_id,
            "partition": self.partition.value,
            "horizon": self.horizon,
            "mean": self.mean,
            "scale": self.scale,
            "actual": self.actual,
        }
        return hashlib.sha256(
            (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode(
                "utf-8"
            )
        ).hexdigest()


@dataclass(frozen=True, slots=True)
class ScaleCalibration:
    """Per-horizon conformal scale multiplier learned on validation only."""

    central_coverage: float
    horizon_multipliers: tuple[tuple[int, float], ...]
    validation_record_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not 0 < self.central_coverage < 1:
            raise EvaluationContractError("Calibration coverage must lie in (0, 1)")
        horizons = [horizon for horizon, _ in self.horizon_multipliers]
        if horizons != sorted(set(horizons)) or not horizons:
            raise EvaluationContractError("Calibration horizons must be sorted and unique")
        if any(multiplier <= 0 for _, multiplier in self.horizon_multipliers):
            raise EvaluationContractError("Calibration multipliers must be positive")
        if not self.validation_record_ids or any(
            not _SHA256.fullmatch(value) for value in self.validation_record_ids
        ):
            raise EvaluationContractError("Calibration requires validation record IDs")

    @property
    def calibration_id(self) -> str:
        payload = {
            "central_coverage": self.central_coverage,
            "horizon_multipliers": [list(item) for item in self.horizon_multipliers],
            "validation_record_ids": list(self.validation_record_ids),
            "fit_partition": EvaluationPartition.VALIDATION.value,
        }
        return hashlib.sha256(
            (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode(
                "utf-8"
            )
        ).hexdigest()

    def multiplier(self, horizon: int) -> float:
        values = dict(self.horizon_multipliers)
        if horizon not in values:
            raise EvaluationContractError("Calibration does not cover this horizon")
        return values[horizon]

    def apply(self, record: MarginalForecastRecord) -> MarginalForecastRecord:
        return MarginalForecastRecord(
            observation_id=record.observation_id,
            fold_id=record.fold_id,
            partition=record.partition,
            horizon=record.horizon,
            mean=record.mean,
            scale=record.scale * self.multiplier(record.horizon),
            actual=record.actual,
        )


@dataclass(frozen=True, slots=True)
class HorizonMetricSummary:
    partition: EvaluationPartition
    horizon: int
    sample_count: int
    gaussian_nll: float
    gaussian_crps: float
    central_coverage: float
    calibration_error: float
    direction_accuracy: float
    rank_information_coefficient: float


def _finite_sample_quantile(values: list[float], coverage: float) -> float:
    ordered = sorted(values)
    rank = math.ceil((len(ordered) + 1) * coverage)
    return ordered[min(max(rank, 1), len(ordered)) - 1]


def fit_scale_calibration(
    records: tuple[MarginalForecastRecord, ...],
    *,
    central_coverage: float = 0.8,
) -> ScaleCalibration:
    """Fit conformal marginal scale multipliers from validation records only."""

    if not records:
        raise EvaluationContractError("Calibration requires forecast records")
    if any(record.partition is not EvaluationPartition.VALIDATION for record in records):
        raise EvaluationContractError("Calibration fit accepts validation records only")
    record_ids = [record.record_id for record in records]
    if len(record_ids) != len(set(record_ids)):
        raise EvaluationContractError("Calibration contains duplicate forecast records")
    if not 0 < central_coverage < 1:
        raise EvaluationContractError("Calibration coverage must lie in (0, 1)")
    normal_radius = _NORMAL.inv_cdf((1 + central_coverage) / 2)
    grouped: dict[int, list[float]] = {}
    for record in records:
        grouped.setdefault(record.horizon, []).append(
            abs(record.actual - record.mean) / record.scale
        )
    multipliers = tuple(
        (
            horizon,
            max(_finite_sample_quantile(values, central_coverage) / normal_radius, 1e-8),
        )
        for horizon, values in sorted(grouped.items())
    )
    return ScaleCalibration(
        central_coverage=central_coverage,
        horizon_multipliers=multipliers,
        validation_record_ids=tuple(sorted(record.record_id for record in records)),
    )


def _average_ranks(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: (item[1], item[0]))
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(indexed):
        stop = cursor + 1
        while stop < len(indexed) and indexed[stop][1] == indexed[cursor][1]:
            stop += 1
        average = (cursor + 1 + stop) / 2
        for original_index, _ in indexed[cursor:stop]:
            ranks[original_index] = average
        cursor = stop
    return ranks


def _correlation(left: list[float], right: list[float]) -> float:
    if len(left) < 2:
        return 0.0
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    numerator = sum(
        (left_value - left_mean) * (right_value - right_mean)
        for left_value, right_value in zip(left, right, strict=True)
    )
    denominator = math.sqrt(
        sum((value - left_mean) ** 2 for value in left)
        * sum((value - right_mean) ** 2 for value in right)
    )
    return 0.0 if denominator == 0 else numerator / denominator


def summarize_marginal_metrics(
    records: tuple[MarginalForecastRecord, ...],
    *,
    central_coverage: float = 0.8,
) -> tuple[HorizonMetricSummary, ...]:
    """Summarize NLL, CRPS, interval, direction, and rank by horizon."""

    if not records or not 0 < central_coverage < 1:
        raise EvaluationContractError("Metric summary inputs are invalid")
    partitions = {record.partition for record in records}
    if len(partitions) != 1:
        raise EvaluationContractError("Metric summary cannot mix evaluation partitions")
    partition = next(iter(partitions))
    record_ids = [record.record_id for record in records]
    if len(record_ids) != len(set(record_ids)):
        raise EvaluationContractError("Metric summary contains duplicate forecast records")
    grouped: dict[int, list[MarginalForecastRecord]] = {}
    for record in records:
        grouped.setdefault(record.horizon, []).append(record)
    radius = _NORMAL.inv_cdf((1 + central_coverage) / 2)
    summaries: list[HorizonMetricSummary] = []
    for horizon, values in sorted(grouped.items()):
        nll_values: list[float] = []
        crps_values: list[float] = []
        covered = 0
        correct_direction = 0
        means: list[float] = []
        actuals: list[float] = []
        for record in values:
            standardized = (record.actual - record.mean) / record.scale
            nll_values.append(
                0.5 * math.log(2 * math.pi * record.scale**2)
                + 0.5 * standardized**2
            )
            density = math.exp(-(standardized**2) / 2) / math.sqrt(2 * math.pi)
            cumulative = _NORMAL.cdf(standardized)
            crps_values.append(
                record.scale
                * (
                    standardized * (2 * cumulative - 1)
                    + 2 * density
                    - 1 / math.sqrt(math.pi)
                )
            )
            covered += abs(record.actual - record.mean) <= radius * record.scale
            correct_direction += (record.mean >= 0) == (record.actual >= 0)
            means.append(record.mean)
            actuals.append(record.actual)
        empirical_coverage = covered / len(values)
        rank_ic = _correlation(_average_ranks(means), _average_ranks(actuals))
        summaries.append(
            HorizonMetricSummary(
                partition=partition,
                horizon=horizon,
                sample_count=len(values),
                gaussian_nll=sum(nll_values) / len(values),
                gaussian_crps=sum(crps_values) / len(values),
                central_coverage=empirical_coverage,
                calibration_error=abs(empirical_coverage - central_coverage),
                direction_accuracy=correct_direction / len(values),
                rank_information_coefficient=rank_ic,
            )
        )
    return tuple(summaries)
