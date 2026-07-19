"""Audited train/validation batching from restored model-ready examples."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..dataset import ModelReadyExampleV1
from ..evaluation.selection import EvaluationPartition
from .contracts import ModelContractError, ModelInputProvenance
from .input_adapter import ModelInputAdapter
from .training import ModelTrainingBatch


@dataclass(frozen=True, slots=True)
class AuditedModelTrainingBatch:
    """Training tensors plus non-feature IDs needed for cache and support audits."""

    observation_ids: tuple[str, ...]
    horizons: tuple[int, ...]
    provenance: tuple[ModelInputProvenance, ...]
    batch: ModelTrainingBatch

    def __post_init__(self) -> None:
        size = len(self.batch.documents)
        if len(self.observation_ids) != size or len(self.provenance) != size:
            raise ModelContractError("Audited training batch rows are not aligned")
        if len(set(self.observation_ids)) != size:
            raise ModelContractError("Audited training batch repeats an observation")
        if not self.horizons or tuple(sorted(set(self.horizons))) != self.horizons:
            raise ModelContractError("Audited training horizons are invalid")
        if self.batch.targets.shape[1] != len(self.horizons):
            raise ModelContractError("Training target width differs from horizons")
        if tuple(item.observation_id for item in self.provenance) != self.observation_ids:
            raise ModelContractError("Training provenance differs from observation IDs")


def build_model_training_batches(
    examples: tuple[ModelReadyExampleV1, ...],
    *,
    partition: EvaluationPartition,
    horizons: tuple[int, ...],
    batch_size: int,
    adapter: ModelInputAdapter | None = None,
) -> tuple[AuditedModelTrainingBatch, ...]:
    """Create deterministic train/validation batches; test access fails immediately."""

    if partition is EvaluationPartition.TEST:
        raise ModelContractError("Training batch builder cannot access final-test examples")
    if partition not in {EvaluationPartition.TRAIN, EvaluationPartition.VALIDATION}:
        raise ModelContractError("Training batch partition is unsupported")
    if type(batch_size) is not int or batch_size <= 0:
        raise ModelContractError("Training batch_size must be a positive integer")
    if not horizons or tuple(sorted(set(horizons))) != horizons or any(
        type(value) is not int or value <= 0 for value in horizons
    ):
        raise ModelContractError("Training horizons must be sorted unique positives")
    if not examples:
        raise ModelContractError("Training batch builder requires examples")
    observation_ids = [item.observation_id for item in examples]
    if len(set(observation_ids)) != len(observation_ids):
        raise ModelContractError("Training examples repeat an observation ID")

    input_adapter = adapter or ModelInputAdapter()
    prepared = tuple(input_adapter.prepare(item) for item in examples)
    if any(item.label.horizons != horizons for item in prepared):
        raise ModelContractError("Training example horizons differ from the batch contract")

    batches: list[AuditedModelTrainingBatch] = []
    for start in range(0, len(prepared), batch_size):
        rows = prepared[start : start + batch_size]
        targets = torch.tensor(
            [
                [float(row.label.target_for(horizon).open_to_close_return) for horizon in horizons]
                for row in rows
            ],
            dtype=torch.float32,
        )
        if targets.ndim != 2 or not torch.isfinite(targets).all():
            raise ModelContractError("Training targets must form a finite rank-two tensor")
        model_batch = ModelTrainingBatch(
            documents=tuple(row.document for row in rows),
            markets=tuple(row.market for row in rows),
            targets=targets,
            partition=partition,
        )
        batches.append(
            AuditedModelTrainingBatch(
                observation_ids=tuple(row.provenance.observation_id for row in rows),
                horizons=horizons,
                provenance=tuple(row.provenance for row in rows),
                batch=model_batch,
            )
        )
    return tuple(batches)
