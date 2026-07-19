"""Required ablation matrix and train-only timing-shuffle contracts."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from dataclasses import dataclass
from enum import StrEnum

from ..document import BlockKind
from ..models import DocumentBlockModelInput, DocumentModelInput
from .selection import EvaluationPartition
from .splits import EvaluationContractError


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class AblationKind(StrEnum):
    FULL = "full"
    DOCUMENT_ONLY = "document_only"
    MARKET_ONLY = "market_only"
    STRUCTURE_REMOVED = "structure_removed"
    TRAIN_TIMING_SHUFFLE = "train_timing_shuffle"


REQUIRED_ABLATIONS = tuple(AblationKind)


@dataclass(frozen=True, slots=True)
class AblationSpec:
    kind: AblationKind
    document_enabled: bool
    market_enabled: bool
    structure_enabled: bool
    train_timing_shuffled: bool


_SPECIFICATIONS = {
    AblationKind.FULL: AblationSpec(AblationKind.FULL, True, True, True, False),
    AblationKind.DOCUMENT_ONLY: AblationSpec(
        AblationKind.DOCUMENT_ONLY, True, False, True, False
    ),
    AblationKind.MARKET_ONLY: AblationSpec(
        AblationKind.MARKET_ONLY, False, True, False, False
    ),
    AblationKind.STRUCTURE_REMOVED: AblationSpec(
        AblationKind.STRUCTURE_REMOVED, True, True, False, False
    ),
    AblationKind.TRAIN_TIMING_SHUFFLE: AblationSpec(
        AblationKind.TRAIN_TIMING_SHUFFLE, True, True, True, True
    ),
}


@dataclass(frozen=True, slots=True)
class AblationPlan:
    walk_forward_plan_id: str
    seed: int
    specs: tuple[AblationSpec, ...]

    def __post_init__(self) -> None:
        if not _SHA256.fullmatch(self.walk_forward_plan_id) or self.seed < 0:
            raise EvaluationContractError("Ablation plan ID/seed is invalid")
        if tuple(spec.kind for spec in self.specs) != REQUIRED_ABLATIONS:
            raise EvaluationContractError("Ablation plan must contain the required ordered matrix")
        if any(spec != _SPECIFICATIONS[spec.kind] for spec in self.specs):
            raise EvaluationContractError("Ablation flags differ from the fixed specification")

    @property
    def plan_id(self) -> str:
        payload = {
            "walk_forward_plan_id": self.walk_forward_plan_id,
            "seed": self.seed,
            "specs": [
                {
                    "kind": spec.kind.value,
                    "document_enabled": spec.document_enabled,
                    "market_enabled": spec.market_enabled,
                    "structure_enabled": spec.structure_enabled,
                    "train_timing_shuffled": spec.train_timing_shuffled,
                }
                for spec in self.specs
            ],
        }
        return hashlib.sha256(
            (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode(
                "utf-8"
            )
        ).hexdigest()


def required_ablation_plan(walk_forward_plan_id: str, *, seed: int) -> AblationPlan:
    return AblationPlan(
        walk_forward_plan_id=walk_forward_plan_id,
        seed=seed,
        specs=tuple(_SPECIFICATIONS[kind] for kind in REQUIRED_ABLATIONS),
    )


def train_only_timing_derangement(
    train_observation_ids: tuple[str, ...],
    *,
    seed: int,
) -> tuple[tuple[str, str], ...]:
    """Map each train document to another train timing target with no fixed point."""

    if len(train_observation_ids) < 2:
        raise EvaluationContractError("Timing shuffle requires at least two train examples")
    if len(set(train_observation_ids)) != len(train_observation_ids) or any(
        not _SHA256.fullmatch(value) for value in train_observation_ids
    ):
        raise EvaluationContractError("Timing shuffle IDs must be unique SHA-256 values")
    shuffled = list(sorted(train_observation_ids))
    random.Random(seed).shuffle(shuffled)
    offset = random.Random(seed ^ 0x5F3759DF).randrange(1, len(shuffled))
    mapping = tuple(
        (source, shuffled[(index + offset) % len(shuffled)])
        for index, source in enumerate(shuffled)
    )
    if any(source == target for source, target in mapping):
        raise EvaluationContractError("Timing shuffle unexpectedly contains a fixed point")
    return tuple(sorted(mapping))


def remove_document_structure(document: DocumentModelInput) -> DocumentModelInput:
    """Retain ordered text while neutralising all native structure for ablation."""

    return DocumentModelInput(
        blocks=tuple(
            DocumentBlockModelInput(
                source_entry="structure-removed",
                entry_index=0,
                block_index=index,
                kind=BlockKind.PARAGRAPH,
                text=block.text,
                dom_path=f"/structure-removed/block[{index + 1}]",
                path_namespace="structure-removed",
                table_id=None,
                parent_table_id=None,
                row_index=None,
                column_index=None,
                rowspan=None,
                colspan=None,
                cell_tag=None,
            )
            for index, block in enumerate(document.blocks)
        )
    )


@dataclass(frozen=True, slots=True)
class AblationScore:
    kind: AblationKind
    fold_id: str
    partition: EvaluationPartition
    sample_count: int
    gaussian_nll: float
    direction_accuracy: float

    def __post_init__(self) -> None:
        if not _SHA256.fullmatch(self.fold_id) or self.sample_count <= 0:
            raise EvaluationContractError("Ablation score fold/count is invalid")
        if any(
            not math.isfinite(value)
            for value in (self.gaussian_nll, self.direction_accuracy)
        ):
            raise EvaluationContractError("Ablation score values must be finite")
        if not 0 <= self.direction_accuracy <= 1:
            raise EvaluationContractError("Ablation direction accuracy must lie in [0, 1]")


@dataclass(frozen=True, slots=True)
class AblationDelta:
    kind: AblationKind
    gaussian_nll_delta_from_full: float
    direction_accuracy_delta_from_full: float


def compare_ablation_scores(
    scores: tuple[AblationScore, ...],
) -> tuple[AblationDelta, ...]:
    """Compare sealed-test ablations only when fold/sample support is identical."""

    if not scores or any(score.partition is not EvaluationPartition.TEST for score in scores):
        raise EvaluationContractError("Ablation comparison accepts sealed-test scores only")
    grouped: dict[AblationKind, dict[str, AblationScore]] = {
        kind: {} for kind in REQUIRED_ABLATIONS
    }
    for score in scores:
        if score.fold_id in grouped[score.kind]:
            raise EvaluationContractError("Duplicate ablation fold score")
        grouped[score.kind][score.fold_id] = score
    expected_folds = set(grouped[AblationKind.FULL])
    if not expected_folds or any(set(values) != expected_folds for values in grouped.values()):
        raise EvaluationContractError("All ablations must use identical sealed-test folds")
    for fold_id in expected_folds:
        counts = {grouped[kind][fold_id].sample_count for kind in REQUIRED_ABLATIONS}
        if len(counts) != 1:
            raise EvaluationContractError("Ablations must use identical fold sample counts")

    def weighted(kind: AblationKind, field: str) -> float:
        values = grouped[kind].values()
        total = sum(value.sample_count for value in values)
        return sum(getattr(value, field) * value.sample_count for value in values) / total

    full_nll = weighted(AblationKind.FULL, "gaussian_nll")
    full_direction = weighted(AblationKind.FULL, "direction_accuracy")
    return tuple(
        AblationDelta(
            kind=kind,
            gaussian_nll_delta_from_full=weighted(kind, "gaussian_nll") - full_nll,
            direction_accuracy_delta_from_full=weighted(kind, "direction_accuracy")
            - full_direction,
        )
        for kind in REQUIRED_ABLATIONS
        if kind is not AblationKind.FULL
    )
