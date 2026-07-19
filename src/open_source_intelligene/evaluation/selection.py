"""Validation-only model-capacity and hyperparameter selection."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from enum import StrEnum

from .splits import EvaluationContractError


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class EvaluationPartition(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


@dataclass(frozen=True, slots=True)
class ModelCandidate:
    """Canonical configuration considered before any final-test access."""

    k_max: int
    gate_parameterization: str
    sparsity_coefficient: float
    diversity_coefficient: float
    patch_length: int
    patch_stride: int
    configuration_json: str = "{}"

    def __post_init__(self) -> None:
        if self.k_max <= 0 or self.patch_length <= 0 or self.patch_stride <= 0:
            raise EvaluationContractError("Candidate capacities must be positive")
        if not self.gate_parameterization.strip():
            raise EvaluationContractError("Gate parameterization cannot be blank")
        if self.sparsity_coefficient < 0 or self.diversity_coefficient < 0:
            raise EvaluationContractError("Candidate regularization cannot be negative")
        try:
            parsed = json.loads(self.configuration_json)
        except json.JSONDecodeError as error:
            raise EvaluationContractError("Candidate configuration_json is invalid") from error
        if not isinstance(parsed, dict):
            raise EvaluationContractError("Candidate configuration_json must encode an object")
        canonical = json.dumps(parsed, sort_keys=True, separators=(",", ":"))
        if canonical != self.configuration_json:
            raise EvaluationContractError("Candidate configuration_json must be canonical")

    @property
    def candidate_id(self) -> str:
        return hashlib.sha256(
            (
                json.dumps(
                    {
                        "k_max": self.k_max,
                        "gate_parameterization": self.gate_parameterization,
                        "sparsity_coefficient": self.sparsity_coefficient,
                        "diversity_coefficient": self.diversity_coefficient,
                        "patch_length": self.patch_length,
                        "patch_stride": self.patch_stride,
                        "configuration": json.loads(self.configuration_json),
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n"
            ).encode("utf-8")
        ).hexdigest()


@dataclass(frozen=True, slots=True)
class CandidateScore:
    candidate_id: str
    fold_id: str
    partition: EvaluationPartition
    sample_count: int
    negative_log_likelihood: float
    calibration_error: float
    compute_units: float

    def __post_init__(self) -> None:
        if not _SHA256.fullmatch(self.candidate_id) or not _SHA256.fullmatch(self.fold_id):
            raise EvaluationContractError("Candidate score IDs must be SHA-256 values")
        if self.sample_count <= 0:
            raise EvaluationContractError("Candidate score sample count must be positive")
        values = (
            self.negative_log_likelihood,
            self.calibration_error,
            self.compute_units,
        )
        if any(not math.isfinite(value) for value in values):
            raise EvaluationContractError("Candidate score values must be finite")
        if self.calibration_error < 0 or self.compute_units <= 0:
            raise EvaluationContractError("Calibration error/compute values are invalid")


@dataclass(frozen=True, slots=True)
class SelectionPolicy:
    calibration_weight: float = 1.0
    log_compute_weight: float = 0.0

    def __post_init__(self) -> None:
        if self.calibration_weight < 0 or self.log_compute_weight < 0:
            raise EvaluationContractError("Selection weights cannot be negative")


@dataclass(frozen=True, slots=True)
class SelectionResult:
    selected_candidate_id: str
    selected_k_max: int
    candidate_objectives: tuple[tuple[str, float], ...]
    validation_fold_ids: tuple[str, ...]
    policy: SelectionPolicy

    @property
    def selection_id(self) -> str:
        payload = {
            "selected_candidate_id": self.selected_candidate_id,
            "selected_k_max": self.selected_k_max,
            "candidate_objectives": [list(item) for item in self.candidate_objectives],
            "validation_fold_ids": list(self.validation_fold_ids),
            "policy": {
                "calibration_weight": self.policy.calibration_weight,
                "log_compute_weight": self.policy.log_compute_weight,
            },
            "selection_partition": EvaluationPartition.VALIDATION.value,
        }
        return hashlib.sha256(
            (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode(
                "utf-8"
            )
        ).hexdigest()


def select_candidate(
    candidates: tuple[ModelCandidate, ...],
    scores: tuple[CandidateScore, ...],
    policy: SelectionPolicy = SelectionPolicy(),
) -> SelectionResult:
    """Choose using identical validation folds; reject train or test metrics."""

    if not candidates or not scores:
        raise EvaluationContractError("Selection requires candidates and scores")
    if any(score.partition is not EvaluationPartition.VALIDATION for score in scores):
        raise EvaluationContractError("Model selection accepts validation scores only")
    candidate_map = {candidate.candidate_id: candidate for candidate in candidates}
    if len(candidate_map) != len(candidates):
        raise EvaluationContractError("Model candidates must be unique")
    if any(score.candidate_id not in candidate_map for score in scores):
        raise EvaluationContractError("Score references an unknown candidate")
    fold_sets: dict[str, set[str]] = {candidate_id: set() for candidate_id in candidate_map}
    grouped: dict[str, list[CandidateScore]] = {candidate_id: [] for candidate_id in candidate_map}
    for score in scores:
        if score.fold_id in fold_sets[score.candidate_id]:
            raise EvaluationContractError("Candidate has a duplicate fold score")
        fold_sets[score.candidate_id].add(score.fold_id)
        grouped[score.candidate_id].append(score)
    expected_folds = next(iter(fold_sets.values()))
    if not expected_folds or any(folds != expected_folds for folds in fold_sets.values()):
        raise EvaluationContractError("All candidates must use identical validation folds")
    sample_counts_by_fold: dict[str, set[int]] = {}
    for score in scores:
        sample_counts_by_fold.setdefault(score.fold_id, set()).add(score.sample_count)
    if any(len(counts) != 1 for counts in sample_counts_by_fold.values()):
        raise EvaluationContractError(
            "All candidates must use identical validation support per fold"
        )

    objectives: list[tuple[str, float]] = []
    for candidate_id, candidate_scores in grouped.items():
        total_samples = sum(score.sample_count for score in candidate_scores)
        mean_nll = sum(
            score.negative_log_likelihood * score.sample_count for score in candidate_scores
        ) / total_samples
        mean_calibration = sum(
            score.calibration_error * score.sample_count for score in candidate_scores
        ) / total_samples
        mean_compute = sum(score.compute_units for score in candidate_scores) / len(
            candidate_scores
        )
        objective = (
            mean_nll
            + policy.calibration_weight * mean_calibration
            + policy.log_compute_weight * math.log1p(mean_compute)
        )
        objectives.append((candidate_id, objective))
    objectives.sort(key=lambda item: (item[1], item[0]))
    selected_id = objectives[0][0]
    return SelectionResult(
        selected_candidate_id=selected_id,
        selected_k_max=candidate_map[selected_id].k_max,
        candidate_objectives=tuple(objectives),
        validation_fold_ids=tuple(sorted(expected_folds)),
        policy=policy,
    )
