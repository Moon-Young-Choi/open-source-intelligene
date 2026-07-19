"""Chronological train/validation fold training with deterministic checkpoints."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from safetensors.torch import load as load_safetensors
from safetensors.torch import save as save_safetensors
from torch import Tensor

from ..evaluation.selection import EvaluationPartition
from .contracts import DocumentModelInput, MarketModelInput, ModelContractError
from .torch_components import DisclosureMarketModel


@dataclass(frozen=True, slots=True)
class FoldTrainingConfig:
    seed: int
    maximum_epochs: int
    learning_rate: float
    weight_decay: float
    gradient_clip_norm: float
    early_stopping_patience: int
    sparsity_coefficient: float
    diversity_coefficient: float

    def __post_init__(self) -> None:
        if self.seed < 0 or self.maximum_epochs <= 0 or self.early_stopping_patience < 0:
            raise ModelContractError("Training counts/seed are invalid")
        positive = (self.learning_rate, self.gradient_clip_norm)
        if any(value <= 0 or not math.isfinite(value) for value in positive):
            raise ModelContractError("Learning rate and gradient clip must be positive")
        nonnegative = (
            self.weight_decay,
            self.sparsity_coefficient,
            self.diversity_coefficient,
        )
        if any(value < 0 or not math.isfinite(value) for value in nonnegative):
            raise ModelContractError("Training regularization values are invalid")


@dataclass(frozen=True, slots=True)
class ModelTrainingBatch:
    documents: tuple[DocumentModelInput, ...]
    markets: tuple[MarketModelInput, ...]
    targets: Tensor
    partition: EvaluationPartition

    def __post_init__(self) -> None:
        if not self.documents or len(self.documents) != len(self.markets):
            raise ModelContractError("Training batch inputs must be aligned and non-empty")
        if self.targets.ndim != 2 or self.targets.shape[0] != len(self.documents):
            raise ModelContractError("Training batch target shape is invalid")
        if self.partition is EvaluationPartition.TEST:
            raise ModelContractError("Fold trainer cannot receive final-test batches")


@dataclass(frozen=True, slots=True)
class EpochTrainingRecord:
    epoch: int
    train_loss: float
    validation_nll: float


@dataclass(frozen=True, slots=True)
class FoldTrainingResult:
    best_epoch: int
    best_validation_nll: float
    history: tuple[EpochTrainingRecord, ...]
    checkpoint_sha256: str
    checkpoint_bytes: bytes


def _checkpoint_bytes(model: DisclosureMarketModel) -> bytes:
    state = {
        name: tensor.detach().cpu().contiguous().clone()
        for name, tensor in sorted(model.state_dict().items())
    }
    return save_safetensors(state)


def _mean_validation_nll(
    model: DisclosureMarketModel,
    batches: tuple[ModelTrainingBatch, ...],
) -> float:
    total = 0.0
    count = 0
    model.eval()
    with torch.no_grad():
        for batch in batches:
            if batch.partition is not EvaluationPartition.VALIDATION:
                raise ModelContractError("Validation loop accepts validation batches only")
            output = model(batch.documents, batch.markets)
            value = output.forecast.negative_log_likelihood(batch.targets)
            batch_size = len(batch.documents)
            total += float(value.detach().cpu()) * batch_size
            count += batch_size
    return total / count


def train_one_fold(
    model_factory: Callable[[], DisclosureMarketModel],
    train_batches: tuple[ModelTrainingBatch, ...],
    validation_batches: tuple[ModelTrainingBatch, ...],
    config: FoldTrainingConfig,
) -> FoldTrainingResult:
    """Fit one candidate without exposing any sealed-test batch to the trainer."""

    if not train_batches or not validation_batches:
        raise ModelContractError("Fold training requires train and validation batches")
    if any(batch.partition is not EvaluationPartition.TRAIN for batch in train_batches):
        raise ModelContractError("Training loop accepts train batches only")
    if any(
        batch.partition is not EvaluationPartition.VALIDATION
        for batch in validation_batches
    ):
        raise ModelContractError("Training loop accepts validation batches only")
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():  # pragma: no cover - current verified environment is CPU
        torch.cuda.manual_seed_all(config.seed)
    torch.use_deterministic_algorithms(True)
    model = model_factory()
    if not isinstance(model, DisclosureMarketModel):
        raise ModelContractError("Training model factory returned an incompatible model")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    best_bytes: bytes | None = None
    best_validation = math.inf
    best_epoch = -1
    epochs_without_improvement = 0
    history: list[EpochTrainingRecord] = []
    for epoch in range(config.maximum_epochs):
        model.train()
        total_loss = 0.0
        total_count = 0
        for batch in train_batches:
            optimizer.zero_grad(set_to_none=True)
            output = model(batch.documents, batch.markets)
            loss = model.loss(
                output,
                batch.targets,
                sparsity_coefficient=config.sparsity_coefficient,
                diversity_coefficient=config.diversity_coefficient,
            )
            if not torch.isfinite(loss):
                raise ModelContractError("Training loss became non-finite")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
            optimizer.step()
            batch_size = len(batch.documents)
            total_loss += float(loss.detach().cpu()) * batch_size
            total_count += batch_size
        validation_nll = _mean_validation_nll(model, validation_batches)
        history.append(
            EpochTrainingRecord(
                epoch=epoch,
                train_loss=total_loss / total_count,
                validation_nll=validation_nll,
            )
        )
        if validation_nll < best_validation:
            best_validation = validation_nll
            best_epoch = epoch
            best_bytes = _checkpoint_bytes(model)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement > config.early_stopping_patience:
                break
    if best_bytes is None or best_epoch < 0:
        raise ModelContractError("Fold training produced no checkpoint")
    model.load_state_dict(load_safetensors(best_bytes), strict=True)
    return FoldTrainingResult(
        best_epoch=best_epoch,
        best_validation_nll=best_validation,
        history=tuple(history),
        checkpoint_sha256=hashlib.sha256(best_bytes).hexdigest(),
        checkpoint_bytes=best_bytes,
    )
