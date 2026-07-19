"""Deterministic CPU training over strict frozen-embedding cache batches."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import torch
from safetensors import SafetensorError
from safetensors.torch import load as load_safetensors
from safetensors.torch import save as save_safetensors
from torch import Tensor

from ..evaluation import EvaluationPartition
from .cached_model import CachedDisclosureMarketModel
from .contracts import EncoderState, ModelContractError
from .embedding_cache import CachedEmbedding


CACHED_TRAINING_SCHEMA_VERSION = 1
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_STOP_REASONS = ("maximum_epochs", "early_stopping", "time_budget")


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
    ).encode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _require_sha256(name: str, value: str) -> None:
    if not _SHA256.fullmatch(value):
        raise ModelContractError(f"{name} must be a full SHA-256")


def _support_sha256(observation_ids: tuple[str, ...]) -> str:
    return _sha256(_canonical_json(list(observation_ids)))


@dataclass(frozen=True, slots=True)
class EncodedTrainingBatch:
    """One train/validation batch with detached encoder states and exact support."""

    observation_ids: tuple[str, ...]
    embedding_cache_id: str
    document_state: EncoderState[Tensor]
    market_state: EncoderState[Tensor]
    targets: Tensor
    horizons: tuple[int, ...]
    partition: EvaluationPartition

    def __post_init__(self) -> None:
        if not self.observation_ids or len(set(self.observation_ids)) != len(
            self.observation_ids
        ):
            raise ModelContractError("Encoded batch observation IDs must be non-empty and unique")
        for observation_id in self.observation_ids:
            _require_sha256("observation id", observation_id)
        _require_sha256("embedding cache id", self.embedding_cache_id)
        if self.partition is EvaluationPartition.TEST:
            raise ModelContractError("Cached trainer cannot receive final-test batches")
        if self.partition not in (
            EvaluationPartition.TRAIN,
            EvaluationPartition.VALIDATION,
        ):
            raise ModelContractError("Encoded batch has an unsupported partition")
        if tuple(sorted(set(self.horizons))) != self.horizons or any(
            horizon <= 0 for horizon in self.horizons
        ):
            raise ModelContractError("Encoded batch horizons must be sorted unique positives")
        states = (self.document_state.states, self.market_state.states)
        masks = (self.document_state.valid_mask, self.market_state.valid_mask)
        batch_size = len(self.observation_ids)
        for state, mask in zip(states, masks, strict=True):
            if not isinstance(state, Tensor) or not isinstance(mask, Tensor):
                raise ModelContractError("Encoded batch states must be torch tensors")
            if state.ndim != 3 or tuple(mask.shape) != tuple(state.shape[:2]):
                raise ModelContractError("Encoded batch state/mask shapes differ")
            if state.shape[0] != batch_size:
                raise ModelContractError("Encoded batch support and tensor rows differ")
            if state.dtype != torch.float32 or mask.dtype != torch.bool:
                raise ModelContractError("Encoded batch tensor dtypes differ from schema v1")
            if state.device.type != "cpu" or mask.device.type != "cpu":
                raise ModelContractError("IRVS cached training is CPU-only")
            if state.requires_grad or state.grad_fn is not None:
                raise ModelContractError("Encoded batch states must remain detached")
            if not torch.isfinite(state).all() or not torch.all(mask.any(dim=1)):
                raise ModelContractError("Encoded batch states must be finite and non-empty")
        if tuple(self.targets.shape) != (batch_size, len(self.horizons)):
            raise ModelContractError("Encoded batch target shape differs from horizons")
        if self.targets.dtype != torch.float32 or self.targets.device.type != "cpu":
            raise ModelContractError("Encoded batch targets must be CPU float32")
        if self.targets.requires_grad or not torch.isfinite(self.targets).all():
            raise ModelContractError("Encoded batch targets must be finite and detached")

    @property
    def tensor_byte_count(self) -> int:
        tensors = (
            self.document_state.states,
            self.document_state.valid_mask,
            self.market_state.states,
            self.market_state.valid_mask,
            self.targets,
        )
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


def _pad_states(
    embeddings: Sequence[CachedEmbedding],
    *,
    state_name: str,
) -> tuple[Tensor, Tensor, int]:
    if state_name == "document":
        states = [item.document_states for item in embeddings]
        masks = [item.document_valid_mask for item in embeddings]
    elif state_name == "market":
        states = [item.market_states for item in embeddings]
        masks = [item.market_valid_mask for item in embeddings]
    else:  # pragma: no cover - internal call contract
        raise AssertionError("unknown cached state")
    hidden_sizes = {int(state.shape[1]) for state in states}
    if len(hidden_sizes) != 1:
        raise ModelContractError(f"Cached {state_name} hidden sizes differ")
    hidden_size = hidden_sizes.pop()
    maximum_positions = max(int(state.shape[0]) for state in states)
    padded = torch.zeros(
        (len(states), maximum_positions, hidden_size),
        dtype=torch.float32,
    )
    valid = torch.zeros((len(states), maximum_positions), dtype=torch.bool)
    for index, (state, mask) in enumerate(zip(states, masks, strict=True)):
        length = state.shape[0]
        padded[index, :length] = state
        valid[index, :length] = mask
    return padded, valid, hidden_size


def collate_encoded_training_batch(
    embeddings: Sequence[CachedEmbedding],
    targets: Sequence[Sequence[float]],
    *,
    horizons: tuple[int, ...] = (1, 3, 5),
    partition: EvaluationPartition,
) -> EncodedTrainingBatch:
    """Pad variable-length cache entries without reintroducing raw inputs."""

    if not embeddings or len(embeddings) != len(targets):
        raise ModelContractError("Cached embeddings and targets must be aligned and non-empty")
    document_revisions = {item.document_revision for item in embeddings}
    market_revisions = {item.market_revision for item in embeddings}
    cache_ids = {item.embedding_cache_id for item in embeddings}
    if len(document_revisions) != 1 or len(market_revisions) != 1:
        raise ModelContractError("Cached batch mixes encoder revisions")
    if len(cache_ids) != 1:
        raise ModelContractError("Cached batch mixes embedding caches")
    document_states, document_mask, document_hidden = _pad_states(
        embeddings,
        state_name="document",
    )
    market_states, market_mask, market_hidden = _pad_states(
        embeddings,
        state_name="market",
    )
    target_tensor = torch.tensor(targets, dtype=torch.float32)
    return EncodedTrainingBatch(
        observation_ids=tuple(item.observation_id for item in embeddings),
        embedding_cache_id=cache_ids.pop(),
        document_state=EncoderState(
            states=document_states,
            valid_mask=document_mask,
            hidden_size=document_hidden,
            revision=document_revisions.pop(),
        ),
        market_state=EncoderState(
            states=market_states,
            valid_mask=market_mask,
            hidden_size=market_hidden,
            revision=market_revisions.pop(),
        ),
        targets=target_tensor,
        horizons=horizons,
        partition=partition,
    )


@dataclass(frozen=True, slots=True)
class CachedTrainingConfig:
    seed: int
    maximum_epochs: int
    maximum_seconds: float
    maximum_tensor_bytes_per_batch: int
    learning_rate: float
    weight_decay: float
    gradient_clip_norm: float
    early_stopping_patience: int
    sparsity_coefficient: float
    diversity_coefficient: float
    schema_version: int = CACHED_TRAINING_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != CACHED_TRAINING_SCHEMA_VERSION:
            raise ModelContractError("Unsupported cached training schema")
        if self.seed < 0 or self.maximum_epochs <= 0 or self.early_stopping_patience < 0:
            raise ModelContractError("Cached training counts/seed are invalid")
        if (
            self.maximum_seconds <= 0
            or not math.isfinite(self.maximum_seconds)
            or self.maximum_tensor_bytes_per_batch <= 0
        ):
            raise ModelContractError("Cached training time/tensor budgets must be positive")
        positives = (self.learning_rate, self.gradient_clip_norm)
        if any(value <= 0 or not math.isfinite(value) for value in positives):
            raise ModelContractError("Cached training learning rate/clip must be positive")
        nonnegative = (
            self.weight_decay,
            self.sparsity_coefficient,
            self.diversity_coefficient,
        )
        if any(value < 0 or not math.isfinite(value) for value in nonnegative):
            raise ModelContractError("Cached training regularization values are invalid")

    @property
    def config_id(self) -> str:
        return _sha256(_canonical_json(asdict(self)))


@dataclass(frozen=True, slots=True)
class CachedEpochRecord:
    epoch: int
    train_loss: float
    validation_nll: float

    def __post_init__(self) -> None:
        if self.epoch < 0 or not math.isfinite(self.train_loss):
            raise ModelContractError("Cached training history contains an invalid loss")
        if not math.isfinite(self.validation_nll):
            raise ModelContractError("Cached training history contains an invalid NLL")


@dataclass(frozen=True, slots=True)
class CachedTrainingRunManifest:
    """Bind cache support, deterministic config, history, and head-only checkpoint."""

    embedding_cache_id: str
    training_config_id: str
    train_support_sha256: str
    validation_support_sha256: str
    history_sha256: str
    checkpoint_sha256: str
    checkpoint_tensor_manifest_sha256: str
    checkpoint_byte_count: int
    best_epoch: int
    best_validation_nll: float
    trainable_parameter_count: int
    stop_reason: str
    runtime_seconds: float
    torch_version: str

    def __post_init__(self) -> None:
        for name, value in (
            ("embedding_cache_id", self.embedding_cache_id),
            ("training_config_id", self.training_config_id),
            ("train_support_sha256", self.train_support_sha256),
            ("validation_support_sha256", self.validation_support_sha256),
            ("history_sha256", self.history_sha256),
            ("checkpoint_sha256", self.checkpoint_sha256),
            ("checkpoint_tensor_manifest_sha256", self.checkpoint_tensor_manifest_sha256),
        ):
            _require_sha256(name, value)
        if self.checkpoint_byte_count <= 0 or self.best_epoch < 0:
            raise ModelContractError("Cached checkpoint byte count/epoch are invalid")
        if not math.isfinite(self.best_validation_nll):
            raise ModelContractError("Cached checkpoint validation NLL must be finite")
        if self.trainable_parameter_count <= 0:
            raise ModelContractError("Cached model must contain trainable head parameters")
        if self.stop_reason not in _STOP_REASONS:
            raise ModelContractError("Cached training stop reason is invalid")
        if self.runtime_seconds <= 0 or not math.isfinite(self.runtime_seconds):
            raise ModelContractError("Cached training runtime must be positive and finite")
        if not self.torch_version.strip():
            raise ModelContractError("Cached training must record the PyTorch version")

    def deterministic_mapping(self) -> dict[str, object]:
        """Exclude wall-clock evidence so the logical run ID remains reproducible."""

        return {
            "schema_version": CACHED_TRAINING_SCHEMA_VERSION,
            "embedding_cache_id": self.embedding_cache_id,
            "training_config_id": self.training_config_id,
            "train_support_sha256": self.train_support_sha256,
            "validation_support_sha256": self.validation_support_sha256,
            "history_sha256": self.history_sha256,
            "checkpoint_sha256": self.checkpoint_sha256,
            "checkpoint_tensor_manifest_sha256": self.checkpoint_tensor_manifest_sha256,
            "checkpoint_byte_count": self.checkpoint_byte_count,
            "best_epoch": self.best_epoch,
            "best_validation_nll": self.best_validation_nll,
            "trainable_parameter_count": self.trainable_parameter_count,
            "stop_reason": self.stop_reason,
            "torch_version": self.torch_version,
        }

    @property
    def training_run_id(self) -> str:
        return _sha256(_canonical_json(self.deterministic_mapping()))

    def to_mapping(self) -> dict[str, object]:
        return {
            **self.deterministic_mapping(),
            "training_run_id": self.training_run_id,
            "runtime_seconds": self.runtime_seconds,
        }


@dataclass(frozen=True, slots=True)
class CachedTrainingResult:
    best_epoch: int
    best_validation_nll: float
    history: tuple[CachedEpochRecord, ...]
    checkpoint_sha256: str
    checkpoint_bytes: bytes
    run_manifest: CachedTrainingRunManifest


def _checkpoint_bytes(model: CachedDisclosureMarketModel) -> bytes:
    model.assert_head_only_state()
    state = {
        name: tensor.detach().cpu().contiguous().clone()
        for name, tensor in sorted(model.state_dict().items())
    }
    return save_safetensors(state)


def _load_checkpoint_tensors(content: bytes) -> dict[str, Tensor]:
    try:
        tensors = load_safetensors(content)
    except (SafetensorError, ValueError, RuntimeError) as error:
        raise ModelContractError("Cached head checkpoint is not valid safetensors") from error
    if not tensors:
        raise ModelContractError("Cached head checkpoint cannot be empty")
    forbidden = ("document_encoder", "market_encoder", "kobigbird", "patchtst")
    if any(token in name.lower() for name in tensors for token in forbidden):
        raise ModelContractError("Cached head checkpoint contains encoder tensors")
    return tensors


def _checkpoint_tensor_manifest_sha256(tensors: dict[str, Tensor]) -> str:
    manifest = [
        {
            "name": name,
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
            "numel": tensor.numel(),
        }
        for name, tensor in sorted(tensors.items())
    ]
    return _sha256(_canonical_json(manifest))


def load_cached_head_checkpoint(
    model: CachedDisclosureMarketModel,
    checkpoint_bytes: bytes,
) -> None:
    tensors = _load_checkpoint_tensors(checkpoint_bytes)
    expected = set(model.state_dict())
    if set(tensors) != expected:
        raise ModelContractError("Cached checkpoint tensor names differ from head model")
    try:
        model.load_state_dict(tensors, strict=True)
    except RuntimeError as error:
        raise ModelContractError("Cached checkpoint tensor shapes differ from head model") from error
    model.assert_head_only_state()


def _validate_batch_support(
    batches: tuple[EncodedTrainingBatch, ...],
    *,
    partition: EvaluationPartition,
    maximum_tensor_bytes: int,
) -> tuple[str, ...]:
    if not isinstance(batches, tuple) or not batches:
        raise ModelContractError("Cached training requires non-empty batch collections")
    if any(not isinstance(batch, EncodedTrainingBatch) for batch in batches):
        raise ModelContractError("Cached training accepts EncodedTrainingBatch values only")
    observation_ids: list[str] = []
    horizons = batches[0].horizons
    for batch in batches:
        if batch.partition is not partition:
            raise ModelContractError("Cached training batch partition differs from its loop")
        if batch.horizons != horizons:
            raise ModelContractError("Cached training batches mix horizon contracts")
        if batch.tensor_byte_count > maximum_tensor_bytes:
            raise ModelContractError("Cached training batch exceeds its tensor-byte budget")
        observation_ids.extend(batch.observation_ids)
    if len(set(observation_ids)) != len(observation_ids):
        raise ModelContractError("Cached training support contains duplicate observations")
    return tuple(observation_ids)


def _validation_nll(
    model: CachedDisclosureMarketModel,
    batches: tuple[EncodedTrainingBatch, ...],
    *,
    deadline: float,
) -> tuple[float | None, bool]:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for batch in batches:
            if time.perf_counter() >= deadline:
                return None, True
            output = model(batch.document_state, batch.market_state)
            value = output.forecast.negative_log_likelihood(batch.targets)
            if not torch.isfinite(value):
                raise ModelContractError("Cached validation NLL became non-finite")
            batch_size = len(batch.observation_ids)
            total += float(value.detach().cpu()) * batch_size
            count += batch_size
    return total / count, False


def _assert_gradient_flow(model: CachedDisclosureMarketModel) -> None:
    for prefix in ("slot_allocator.", "fusion.", "decoder."):
        gradients = [
            parameter.grad
            for name, parameter in model.named_parameters()
            if name.startswith(prefix) and parameter.requires_grad
        ]
        if not gradients or not any(gradient is not None for gradient in gradients):
            raise ModelContractError(f"Cached training gradient did not reach {prefix[:-1]}")
        if any(
            gradient is not None and not torch.isfinite(gradient).all()
            for gradient in gradients
        ):
            raise ModelContractError("Cached training produced a non-finite gradient")


def train_cached_head(
    model_factory: Callable[[], CachedDisclosureMarketModel],
    train_batches: tuple[EncodedTrainingBatch, ...],
    validation_batches: tuple[EncodedTrainingBatch, ...],
    config: CachedTrainingConfig,
    *,
    embedding_cache_id: str,
) -> CachedTrainingResult:
    """Fit one CPU head without exposing labels or encoder parameters to its checkpoint."""

    _require_sha256("embedding cache id", embedding_cache_id)
    train_ids = _validate_batch_support(
        train_batches,
        partition=EvaluationPartition.TRAIN,
        maximum_tensor_bytes=config.maximum_tensor_bytes_per_batch,
    )
    validation_ids = _validate_batch_support(
        validation_batches,
        partition=EvaluationPartition.VALIDATION,
        maximum_tensor_bytes=config.maximum_tensor_bytes_per_batch,
    )
    if set(train_ids) & set(validation_ids):
        raise ModelContractError("Cached train and validation supports overlap")
    if any(
        batch.embedding_cache_id != embedding_cache_id
        for batch in (*train_batches, *validation_batches)
    ):
        raise ModelContractError("Cached training batches differ from the declared cache")
    if train_batches[0].horizons != validation_batches[0].horizons:
        raise ModelContractError("Cached train and validation horizons differ")

    torch.manual_seed(config.seed)
    torch.use_deterministic_algorithms(True)
    model = model_factory()
    if not isinstance(model, CachedDisclosureMarketModel):
        raise ModelContractError("Cached model factory returned an incompatible model")
    model.cpu()
    model.assert_head_only_state()
    trainable = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
    if not trainable:
        raise ModelContractError("Cached head has no trainable parameters")
    optimizer = torch.optim.AdamW(
        trainable,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    started = time.perf_counter()
    deadline = started + config.maximum_seconds
    history: list[CachedEpochRecord] = []
    best_bytes: bytes | None = None
    best_validation = math.inf
    best_epoch = -1
    epochs_without_improvement = 0
    stop_reason = "maximum_epochs"

    for epoch in range(config.maximum_epochs):
        if time.perf_counter() >= deadline:
            stop_reason = "time_budget"
            break
        model.train()
        total_loss = 0.0
        total_count = 0
        timed_out = False
        for batch in train_batches:
            if time.perf_counter() >= deadline:
                timed_out = True
                break
            optimizer.zero_grad(set_to_none=True)
            output = model(batch.document_state, batch.market_state)
            loss = model.loss(
                output,
                batch.targets,
                sparsity_coefficient=config.sparsity_coefficient,
                diversity_coefficient=config.diversity_coefficient,
            )
            if not torch.isfinite(loss):
                raise ModelContractError("Cached training loss became non-finite")
            loss.backward()
            _assert_gradient_flow(model)
            torch.nn.utils.clip_grad_norm_(trainable, config.gradient_clip_norm)
            optimizer.step()
            batch_size = len(batch.observation_ids)
            total_loss += float(loss.detach().cpu()) * batch_size
            total_count += batch_size
        if timed_out:
            stop_reason = "time_budget"
            break
        validation_nll, timed_out = _validation_nll(
            model,
            validation_batches,
            deadline=deadline,
        )
        if timed_out or validation_nll is None:
            stop_reason = "time_budget"
            break
        record = CachedEpochRecord(
            epoch=epoch,
            train_loss=total_loss / total_count,
            validation_nll=validation_nll,
        )
        history.append(record)
        if validation_nll < best_validation:
            best_validation = validation_nll
            best_epoch = epoch
            best_bytes = _checkpoint_bytes(model)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement > config.early_stopping_patience:
                stop_reason = "early_stopping"
                break
    if best_bytes is None or best_epoch < 0:
        raise ModelContractError("Cached training budget expired before a checkpoint")
    load_cached_head_checkpoint(model, best_bytes)
    if _checkpoint_bytes(model) != best_bytes:
        raise ModelContractError("Cached checkpoint round trip changed model bytes")
    runtime_seconds = max(time.perf_counter() - started, 1e-9)
    checkpoint_sha256 = _sha256(best_bytes)
    checkpoint_tensors = _load_checkpoint_tensors(best_bytes)
    history_sha256 = _sha256(
        _canonical_json([asdict(record) for record in history])
    )
    manifest = CachedTrainingRunManifest(
        embedding_cache_id=embedding_cache_id,
        training_config_id=config.config_id,
        train_support_sha256=_support_sha256(train_ids),
        validation_support_sha256=_support_sha256(validation_ids),
        history_sha256=history_sha256,
        checkpoint_sha256=checkpoint_sha256,
        checkpoint_tensor_manifest_sha256=_checkpoint_tensor_manifest_sha256(
            checkpoint_tensors
        ),
        checkpoint_byte_count=len(best_bytes),
        best_epoch=best_epoch,
        best_validation_nll=best_validation,
        trainable_parameter_count=model.trainable_parameter_count,
        stop_reason=stop_reason,
        runtime_seconds=runtime_seconds,
        torch_version=torch.__version__,
    )
    return CachedTrainingResult(
        best_epoch=best_epoch,
        best_validation_nll=best_validation,
        history=tuple(history),
        checkpoint_sha256=checkpoint_sha256,
        checkpoint_bytes=best_bytes,
        run_manifest=manifest,
    )
