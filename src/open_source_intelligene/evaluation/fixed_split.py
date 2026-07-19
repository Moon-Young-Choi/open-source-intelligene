"""One fixed entry-date split for the interview research slice."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from typing import Protocol

from ..artifacts import CorpusSourceLockV1
from ..dataset import ModelReadyExampleV1, RestoredDatasetBuild
from .selection import EvaluationPartition
from .splits import CorrectionFamilyRegistry, EvaluationContractError


FIXED_ENTRY_SPLIT_POLICY_ID = "entry-date-label-purge-latest-family-holdout/v1"


class _DateWindow(Protocol):
    start_date: date
    end_date: date


class EntryDateSplitPlan(Protocol):
    """Narrow plan surface needed by the split, avoiding a package cycle."""

    plan_id: str
    lookback_sessions: int
    horizons: tuple[int, ...]
    minimum_train_examples: int
    minimum_validation_examples: int
    minimum_test_examples: int
    entry_validation: _DateWindow
    entry_test: _DateWindow

    def entry_partition(self, value: date) -> str | None: ...


class FixedSplitExclusionReason(StrEnum):
    ENTRY_OUTSIDE_PLAN = "entry_outside_plan"
    LABEL_CROSSES_PARTITION = "label_crosses_partition"
    EARLIER_CORRECTION_FAMILY = "earlier_correction_family"


@dataclass(frozen=True, slots=True)
class FixedSplitAssignment:
    observation_id: str
    rcept_no: str
    correction_family_id: str
    partition: EvaluationPartition
    entry_session: date
    label_end_session: date


@dataclass(frozen=True, slots=True)
class FixedSplitExclusion:
    observation_id: str
    rcept_no: str
    reason: FixedSplitExclusionReason
    provisional_partition: EvaluationPartition | None


@dataclass(frozen=True, slots=True)
class FixedDatasetSplit:
    """Deterministic fixed split plus exact audit assignments."""

    plan_id: str
    build_id: str
    build_manifest_sha256: str
    correction_registry_id: str
    train: tuple[ModelReadyExampleV1, ...]
    validation: tuple[ModelReadyExampleV1, ...]
    test: tuple[ModelReadyExampleV1, ...]
    assignments: tuple[FixedSplitAssignment, ...]
    exclusions: tuple[FixedSplitExclusion, ...]
    policy_id: str = field(default=FIXED_ENTRY_SPLIT_POLICY_ID, init=False)

    def __post_init__(self) -> None:
        examples = self.train + self.validation + self.test
        ids = [item.observation_id for item in examples]
        if len(set(ids)) != len(ids):
            raise EvaluationContractError("Fixed split repeats an observation")
        assignment_ids = [item.observation_id for item in self.assignments]
        if assignment_ids != sorted(ids):
            raise EvaluationContractError("Fixed split assignments differ from examples")
        family_partitions: dict[str, set[EvaluationPartition]] = {}
        for assignment in self.assignments:
            family_partitions.setdefault(assignment.correction_family_id, set()).add(
                assignment.partition
            )
        if any(len(partitions) != 1 for partitions in family_partitions.values()):
            raise EvaluationContractError("Correction family crosses fixed partitions")
        exclusion_ids = [item.observation_id for item in self.exclusions]
        if len(set(exclusion_ids)) != len(exclusion_ids) or set(ids) & set(exclusion_ids):
            raise EvaluationContractError("Fixed split exclusions are duplicated or retained")

    @property
    def split_id(self) -> str:
        payload = {
            "policy_id": self.policy_id,
            "plan_id": self.plan_id,
            "build_id": self.build_id,
            "build_manifest_sha256": self.build_manifest_sha256,
            "correction_registry_id": self.correction_registry_id,
            "assignments": [
                {
                    "observation_id": item.observation_id,
                    "rcept_no": item.rcept_no,
                    "correction_family_id": item.correction_family_id,
                    "partition": item.partition.value,
                    "entry_session": item.entry_session.isoformat(),
                    "label_end_session": item.label_end_session.isoformat(),
                }
                for item in self.assignments
            ],
            "exclusions": [
                {
                    "observation_id": item.observation_id,
                    "rcept_no": item.rcept_no,
                    "reason": item.reason.value,
                    "provisional_partition": (
                        item.provisional_partition.value
                        if item.provisional_partition is not None
                        else None
                    ),
                }
                for item in self.exclusions
            ],
        }
        return hashlib.sha256(
            (
                json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
                + "\n"
            ).encode("utf-8")
        ).hexdigest()

    def examples_for(
        self, partition: EvaluationPartition
    ) -> tuple[ModelReadyExampleV1, ...]:
        return {
            EvaluationPartition.TRAIN: self.train,
            EvaluationPartition.VALIDATION: self.validation,
            EvaluationPartition.TEST: self.test,
        }[partition]


@dataclass(frozen=True, slots=True)
class _Candidate:
    example: ModelReadyExampleV1
    family_id: str
    partition: EvaluationPartition


def build_fixed_dataset_split(
    restored: RestoredDatasetBuild,
    plan: EntryDateSplitPlan,
    correction_registry: CorrectionFamilyRegistry,
) -> FixedDatasetSplit:
    """Assign by entry session, purge crossing labels, and isolate correction families."""

    source_lock = restored.source_lock
    if not isinstance(source_lock, CorpusSourceLockV1):
        raise EvaluationContractError("Fixed IRVS split requires a corpus source lock")
    if source_lock.corpus_plan_id != plan.plan_id:
        raise EvaluationContractError("Corpus source lock differs from the IRVS plan")
    if restored.result.source_lock_id != source_lock.lock_id:
        raise EvaluationContractError("Restored dataset differs from its source lock")
    if restored.build_id != restored.result.build_id:
        raise EvaluationContractError("Restored dataset build ID differs from its contents")
    spec = restored.result.build_spec
    if spec.lookback_sessions != plan.lookback_sessions or spec.horizons != plan.horizons:
        raise EvaluationContractError("Dataset timing differs from the IRVS plan")

    candidates: list[_Candidate] = []
    exclusions: list[FixedSplitExclusion] = []
    for example in restored.result.examples:
        entry_session = example.example.label.entry_session
        partition_name = plan.entry_partition(entry_session)
        if partition_name is None:
            exclusions.append(
                FixedSplitExclusion(
                    example.observation_id,
                    example.rcept_no,
                    FixedSplitExclusionReason.ENTRY_OUTSIDE_PLAN,
                    None,
                )
            )
            continue
        try:
            partition = EvaluationPartition(partition_name)
        except ValueError as error:
            raise EvaluationContractError("IRVS plan returned an unknown partition") from error
        label_end = example.example.label.bars[-1].trade_date
        next_start = None
        if partition is EvaluationPartition.TRAIN:
            next_start = plan.entry_validation.start_date
        elif partition is EvaluationPartition.VALIDATION:
            next_start = plan.entry_test.start_date
        if next_start is not None and label_end >= next_start:
            exclusions.append(
                FixedSplitExclusion(
                    example.observation_id,
                    example.rcept_no,
                    FixedSplitExclusionReason.LABEL_CROSSES_PARTITION,
                    partition,
                )
            )
            continue
        candidates.append(
            _Candidate(
                example=example,
                family_id=correction_registry.family_for(example.rcept_no),
                partition=partition,
            )
        )

    rank = {
        EvaluationPartition.TRAIN: 0,
        EvaluationPartition.VALIDATION: 1,
        EvaluationPartition.TEST: 2,
    }
    heldout_partition = {
        family_id: max(
            (item.partition for item in candidates if item.family_id == family_id),
            key=rank.__getitem__,
        )
        for family_id in {item.family_id for item in candidates}
    }
    retained: list[_Candidate] = []
    for item in candidates:
        if item.partition is heldout_partition[item.family_id]:
            retained.append(item)
        else:
            exclusions.append(
                FixedSplitExclusion(
                    item.example.observation_id,
                    item.example.rcept_no,
                    FixedSplitExclusionReason.EARLIER_CORRECTION_FAMILY,
                    item.partition,
                )
            )

    def ordered(partition: EvaluationPartition) -> tuple[ModelReadyExampleV1, ...]:
        return tuple(
            item.example
            for item in sorted(
                (candidate for candidate in retained if candidate.partition is partition),
                key=lambda candidate: (
                    candidate.example.example.label.entry_session,
                    candidate.example.observation_id,
                ),
            )
        )

    train = ordered(EvaluationPartition.TRAIN)
    validation = ordered(EvaluationPartition.VALIDATION)
    test = ordered(EvaluationPartition.TEST)
    minimums = (
        ("train", len(train), plan.minimum_train_examples),
        ("validation", len(validation), plan.minimum_validation_examples),
        ("test", len(test), plan.minimum_test_examples),
    )
    failures = [
        f"{name}={actual}<{minimum}" for name, actual, minimum in minimums if actual < minimum
    ]
    if failures:
        raise EvaluationContractError(
            "Fixed IRVS split is below minimum support: " + ", ".join(failures)
        )

    assignments = tuple(
        sorted(
            (
                FixedSplitAssignment(
                    observation_id=item.example.observation_id,
                    rcept_no=item.example.rcept_no,
                    correction_family_id=item.family_id,
                    partition=item.partition,
                    entry_session=item.example.example.label.entry_session,
                    label_end_session=item.example.example.label.bars[-1].trade_date,
                )
                for item in retained
            ),
            key=lambda item: item.observation_id,
        )
    )
    return FixedDatasetSplit(
        plan_id=plan.plan_id,
        build_id=restored.build_id,
        build_manifest_sha256=restored.manifest_sha256,
        correction_registry_id=correction_registry.registry_id,
        train=train,
        validation=validation,
        test=test,
        assignments=assignments,
        exclusions=tuple(sorted(exclusions, key=lambda item: item.observation_id)),
    )
