"""Expanding walk-forward folds with purge, embargo, and family isolation."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class EvaluationContractError(ValueError):
    """An evaluation input would make chronology or isolation ambiguous."""


@dataclass(frozen=True, slots=True)
class CorrectionFamilyAssignment:
    """One source-derived receipt-to-family link kept outside model features."""

    rcept_no: str
    family_id: str

    def __post_init__(self) -> None:
        if len(self.rcept_no) != 14 or not self.rcept_no.isdigit():
            raise EvaluationContractError("Correction assignment receipt number is invalid")
        if not _SHA256.fullmatch(self.family_id):
            raise EvaluationContractError("Correction family ID must be a SHA-256")


@dataclass(frozen=True, slots=True)
class CorrectionFamilyRegistry:
    """Exact external lineage artifact; missing receipts fail evaluation closed."""

    lineage_source_sha256: str
    derivation_policy_id: str
    assignments: tuple[CorrectionFamilyAssignment, ...]

    def __post_init__(self) -> None:
        if not _SHA256.fullmatch(self.lineage_source_sha256):
            raise EvaluationContractError("Lineage source must have an exact SHA-256")
        if not self.derivation_policy_id.strip() or not self.assignments:
            raise EvaluationContractError("Correction registry policy/assignments are required")
        receipts = [assignment.rcept_no for assignment in self.assignments]
        if receipts != sorted(set(receipts)):
            raise EvaluationContractError(
                "Correction assignments must be uniquely sorted by receipt number"
            )

    @property
    def registry_id(self) -> str:
        return hashlib.sha256(
            _canonical_json(
                {
                    "lineage_source_sha256": self.lineage_source_sha256,
                    "derivation_policy_id": self.derivation_policy_id,
                    "assignments": [
                        {
                            "rcept_no": assignment.rcept_no,
                            "family_id": assignment.family_id,
                        }
                        for assignment in self.assignments
                    ],
                }
            )
        ).hexdigest()

    def family_for(self, rcept_no: str) -> str:
        matches = [
            assignment.family_id
            for assignment in self.assignments
            if assignment.rcept_no == rcept_no
        ]
        if len(matches) != 1:
            raise EvaluationContractError(
                "Receipt is missing from the exact correction-family registry"
            )
        return matches[0]


@dataclass(frozen=True, slots=True)
class TemporalSample:
    """One example located on an integer observed-session axis."""

    observation_id: str
    correction_family_id: str
    entry_session_index: int
    label_end_session_index: int

    def __post_init__(self) -> None:
        if not _SHA256.fullmatch(self.observation_id):
            raise EvaluationContractError("Observation ID must be a full SHA-256")
        if not self.correction_family_id.strip():
            raise EvaluationContractError("Correction family ID cannot be blank")
        if self.entry_session_index < 0:
            raise EvaluationContractError("Entry session index cannot be negative")
        if self.label_end_session_index < self.entry_session_index:
            raise EvaluationContractError("Label cannot end before entry")


@dataclass(frozen=True, slots=True)
class WalkForwardConfig:
    """Session-count windows; test metrics never feed model selection."""

    minimum_train_sessions: int
    validation_sessions: int
    test_sessions: int
    step_sessions: int
    purge_sessions: int = 5
    embargo_sessions: int = 5

    def __post_init__(self) -> None:
        positive = (
            self.minimum_train_sessions,
            self.validation_sessions,
            self.test_sessions,
            self.step_sessions,
        )
        if any(value <= 0 for value in positive):
            raise EvaluationContractError("Walk-forward window sizes must be positive")
        if self.purge_sessions < 0 or self.embargo_sessions < 0:
            raise EvaluationContractError("Purge and embargo cannot be negative")


@dataclass(frozen=True, slots=True)
class WalkForwardFold:
    """One validation-selection window followed by a sealed test window."""

    fold_index: int
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]
    validation_start_session: int
    validation_end_session: int
    test_start_session: int
    test_end_session: int
    purged_train_count: int
    family_excluded_count: int

    def __post_init__(self) -> None:
        partitions = self.train + self.validation + self.test
        if not self.train or not self.validation or not self.test:
            raise EvaluationContractError("Every fold partition must be non-empty")
        if len(set(partitions)) != len(partitions):
            raise EvaluationContractError("A fold observation appears in multiple partitions")
        if not (
            self.validation_start_session <= self.validation_end_session
            < self.test_start_session
            <= self.test_end_session
        ):
            raise EvaluationContractError("Fold session boundaries are not chronological")

    @property
    def fold_id(self) -> str:
        return hashlib.sha256(
            _canonical_json(
                {
                    "fold_index": self.fold_index,
                    "train": list(self.train),
                    "validation": list(self.validation),
                    "test": list(self.test),
                    "validation_start_session": self.validation_start_session,
                    "validation_end_session": self.validation_end_session,
                    "test_start_session": self.test_start_session,
                    "test_end_session": self.test_end_session,
                    "purged_train_count": self.purged_train_count,
                    "family_excluded_count": self.family_excluded_count,
                }
            )
        ).hexdigest()


@dataclass(frozen=True, slots=True)
class WalkForwardPlan:
    config: WalkForwardConfig
    folds: tuple[WalkForwardFold, ...]

    def __post_init__(self) -> None:
        if not self.folds:
            raise EvaluationContractError("Walk-forward plan contains no viable fold")
        if tuple(fold.fold_index for fold in self.folds) != tuple(range(len(self.folds))):
            raise EvaluationContractError("Walk-forward folds are not consecutively indexed")

    @property
    def plan_id(self) -> str:
        return hashlib.sha256(
            _canonical_json(
                {
                    "config": {
                        "minimum_train_sessions": self.config.minimum_train_sessions,
                        "validation_sessions": self.config.validation_sessions,
                        "test_sessions": self.config.test_sessions,
                        "step_sessions": self.config.step_sessions,
                        "purge_sessions": self.config.purge_sessions,
                        "embargo_sessions": self.config.embargo_sessions,
                    },
                    "fold_ids": [fold.fold_id for fold in self.folds],
                }
            )
        ).hexdigest()


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
    ).encode("utf-8")


def _ids(samples: list[TemporalSample]) -> tuple[str, ...]:
    return tuple(
        sample.observation_id
        for sample in sorted(samples, key=lambda item: (item.entry_session_index, item.observation_id))
    )


def build_walk_forward_plan(
    samples: tuple[TemporalSample, ...],
    config: WalkForwardConfig,
) -> WalkForwardPlan:
    """Build all viable expanding folds, failing if the sample axis is ambiguous."""

    if not samples:
        raise EvaluationContractError("Cannot split an empty sample set")
    observation_ids = [sample.observation_id for sample in samples]
    if len(set(observation_ids)) != len(observation_ids):
        raise EvaluationContractError("Temporal sample observation IDs must be unique")
    ordered = sorted(samples, key=lambda item: (item.entry_session_index, item.observation_id))
    minimum_entry = ordered[0].entry_session_index
    maximum_entry = ordered[-1].entry_session_index
    validation_start = minimum_entry + config.minimum_train_sessions
    folds: list[WalkForwardFold] = []
    fold_index = 0
    while True:
        validation_end = validation_start + config.validation_sessions - 1
        test_start = validation_end + config.embargo_sessions + 1
        test_end = test_start + config.test_sessions - 1
        if test_end > maximum_entry:
            break

        train_candidates = [
            sample for sample in ordered if sample.entry_session_index < validation_start
        ]
        purge_boundary = validation_start - config.purge_sessions
        train_after_purge = [
            sample
            for sample in train_candidates
            if sample.label_end_session_index < purge_boundary
        ]
        validation_candidates = [
            sample
            for sample in ordered
            if validation_start <= sample.entry_session_index <= validation_end
            and sample.label_end_session_index < test_start
        ]
        test_candidates = [
            sample
            for sample in ordered
            if test_start <= sample.entry_session_index <= test_end
        ]

        test_families = {sample.correction_family_id for sample in test_candidates}
        validation = [
            sample
            for sample in validation_candidates
            if sample.correction_family_id not in test_families
        ]
        held_out_families = test_families | {
            sample.correction_family_id for sample in validation
        }
        train = [
            sample
            for sample in train_after_purge
            if sample.correction_family_id not in held_out_families
        ]
        family_excluded = (
            len(train_after_purge)
            - len(train)
            + len(validation_candidates)
            - len(validation)
        )
        if train and validation and test_candidates:
            folds.append(
                WalkForwardFold(
                    fold_index=fold_index,
                    train=_ids(train),
                    validation=_ids(validation),
                    test=_ids(test_candidates),
                    validation_start_session=validation_start,
                    validation_end_session=validation_end,
                    test_start_session=test_start,
                    test_end_session=test_end,
                    purged_train_count=len(train_candidates) - len(train_after_purge),
                    family_excluded_count=family_excluded,
                )
            )
            fold_index += 1
        validation_start += config.step_sessions
    return WalkForwardPlan(config=config, folds=tuple(folds))
