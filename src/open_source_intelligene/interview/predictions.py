"""Strict IRVS-5 inference and immutable prediction artifacts.

This boundary consumes detached frozen-embedding batches and a separately loaded
head-only model.  It never imports an encoder or accepts raw provider inputs.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch

from ..evaluation.selection import EvaluationPartition
from ..models.cached_model import CachedDisclosureMarketModel
from ..models.contracts import ComponentRevision, EncoderState, ModelContractError
from ..models.embedding_cache import CachedEmbedding
from .evaluation import (
    IRVS5_HORIZONS,
    ForecastPartition,
    InterviewEvaluationError,
    JointForecastObservation,
    support_digest,
)


PREDICTION_ARTIFACT_SCHEMA_VERSION = 1
_ARTIFACT_KIND = "irvs-5-cached-head-predictions"
_IDENTITY_NAME = "prediction-identity.json"
_TRAIN_NAME = "train-actuals.jsonl"
_VALIDATION_NAME = "validation-predictions.jsonl"
_TEST_NAME = "test-predictions.jsonl"
_MANIFEST_NAME = "prediction-manifest.json"
_OUTPUT_NAMES = (_IDENTITY_NAME, _TRAIN_NAME, _VALIDATION_NAME, _TEST_NAME)
_EXPECTED_NAMES = frozenset((*_OUTPUT_NAMES, _MANIFEST_NAME))
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class InterviewPredictionError(InterviewEvaluationError):
    """An inference input or persisted prediction violates the IRVS contract."""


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
        raise InterviewPredictionError("Prediction content is not strict canonical JSON") from error
    return (text + "\n").encode("utf-8")


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _require_sha256(name: str, value: str) -> None:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise InterviewPredictionError(f"{name} must be a lowercase SHA-256")


def _support_sha256(
    observation_ids: Iterable[str],
    *,
    partition: ForecastPartition,
    ordered: bool,
) -> str:
    identifiers = tuple(observation_ids)
    if not identifiers or len(identifiers) != len(set(identifiers)):
        raise InterviewPredictionError("Prediction support must be non-empty and unique")
    for observation_id in identifiers:
        _require_sha256("observation_id", observation_id)
    payload = {
        "horizons": list(IRVS5_HORIZONS),
        "observation_ids": list(identifiers if ordered else sorted(identifiers)),
        "partition": partition.value,
    }
    return _sha256(_canonical_json(payload))


def _require_exact_keys(value: object, keys: set[str], *, name: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        raise InterviewPredictionError(f"{name} fields differ from schema v1")
    return value


def _no_duplicate_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise InterviewPredictionError(f"Prediction JSON repeats key {key!r}")
        result[key] = value
    return result


def _parse_canonical_json(content: bytes, *, name: str) -> dict[str, Any]:
    try:
        value = json.loads(content, object_pairs_hook=_no_duplicate_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise InterviewPredictionError(f"{name} is not valid UTF-8 JSON") from error
    if not isinstance(value, dict) or _canonical_json(value) != content:
        raise InterviewPredictionError(f"{name} is not canonical JSON")
    return value


def _parse_canonical_jsonl(content: bytes, *, name: str) -> tuple[dict[str, Any], ...]:
    if not content:
        raise InterviewPredictionError(f"{name} cannot be empty")
    lines = content.splitlines(keepends=True)
    if not lines or any(not line.endswith(b"\n") for line in lines):
        raise InterviewPredictionError(f"{name} must end every JSON row with LF")
    result: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, start=1):
        try:
            value = json.loads(line, object_pairs_hook=_no_duplicate_object)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise InterviewPredictionError(
                f"{name} row {line_number} is not valid UTF-8 JSON"
            ) from error
        if not isinstance(value, dict) or _canonical_json(value) != line:
            raise InterviewPredictionError(f"{name} row {line_number} is not canonical JSON")
        result.append(value)
    return tuple(result)


@dataclass(frozen=True, slots=True)
class PartitionPredictions:
    """Ordered forecasts plus the digest of the source batch row order."""

    partition: ForecastPartition
    observations: tuple[JointForecastObservation, ...]
    source_order_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.partition, ForecastPartition):
            raise InterviewPredictionError("Prediction partition must use ForecastPartition")
        if not self.observations:
            raise InterviewPredictionError("Prediction partition cannot be empty")
        if any(item.partition is not self.partition for item in self.observations):
            raise InterviewPredictionError("Prediction row partition differs from its container")
        identifiers = self.observation_ids
        expected = _support_sha256(identifiers, partition=self.partition, ordered=True)
        if self.source_order_sha256 != expected:
            raise InterviewPredictionError("Prediction output rows do not align with source order")
        # Reuse the evaluator's support contract as an independent check.
        support_digest(self.observations, expected_partition=self.partition)

    @property
    def observation_ids(self) -> tuple[str, ...]:
        return tuple(item.observation_id for item in self.observations)

    @property
    def support_sha256(self) -> str:
        return support_digest(self.observations, expected_partition=self.partition)


@dataclass(frozen=True, slots=True)
class IRVSPredictionSet:
    """Aligned train/validation/test outputs from one cache and one model state."""

    embedding_cache_id: str
    train: PartitionPredictions
    validation: PartitionPredictions
    test: PartitionPredictions
    horizons: tuple[int, ...] = IRVS5_HORIZONS

    def __post_init__(self) -> None:
        _require_sha256("embedding_cache_id", self.embedding_cache_id)
        if self.horizons != IRVS5_HORIZONS:
            raise InterviewPredictionError("IRVS predictions require horizons (1, 3, 5)")
        expected = (
            (self.train, ForecastPartition.TRAIN),
            (self.validation, ForecastPartition.VALIDATION),
            (self.test, ForecastPartition.TEST),
        )
        for value, partition in expected:
            if value.partition is not partition:
                raise InterviewPredictionError("Prediction partitions are not train/validation/test")
        supports = [set(value.observation_ids) for value, _ in expected]
        if any(supports[left] & supports[right] for left in range(3) for right in range(left + 1, 3)):
            raise InterviewPredictionError("Prediction supports overlap across partitions")


@dataclass(frozen=True, slots=True)
class EncodedInferenceBatch:
    """Detached cached states and labels for inference in any fixed partition.

    This type is intentionally separate from ``EncodedTrainingBatch``.  In
    particular, a TEST instance can never be accepted by ``train_cached_head``.
    """

    observation_ids: tuple[str, ...]
    embedding_cache_id: str
    document_state: EncoderState[torch.Tensor]
    market_state: EncoderState[torch.Tensor]
    targets: torch.Tensor
    horizons: tuple[int, ...]
    partition: EvaluationPartition

    def __post_init__(self) -> None:
        if not self.observation_ids or len(self.observation_ids) != len(
            set(self.observation_ids)
        ):
            raise InterviewPredictionError("Inference batch IDs must be non-empty and unique")
        for observation_id in self.observation_ids:
            _require_sha256("observation_id", observation_id)
        _require_sha256("embedding_cache_id", self.embedding_cache_id)
        if not isinstance(self.partition, EvaluationPartition):
            raise InterviewPredictionError("Inference batch has an unsupported partition")
        if tuple(sorted(set(self.horizons))) != self.horizons or any(
            horizon <= 0 for horizon in self.horizons
        ):
            raise InterviewPredictionError("Inference horizons must be sorted unique positives")

        batch_size = len(self.observation_ids)
        for state, mask in (
            (self.document_state.states, self.document_state.valid_mask),
            (self.market_state.states, self.market_state.valid_mask),
        ):
            if not isinstance(state, torch.Tensor) or not isinstance(mask, torch.Tensor):
                raise InterviewPredictionError("Inference states must be torch tensors")
            if state.ndim != 3 or tuple(mask.shape) != tuple(state.shape[:2]):
                raise InterviewPredictionError("Inference state/mask shapes differ")
            if state.shape[0] != batch_size:
                raise InterviewPredictionError("Inference support and tensor rows differ")
            if state.dtype != torch.float32 or mask.dtype != torch.bool:
                raise InterviewPredictionError("Inference tensor dtypes differ from schema v1")
            if state.device.type != "cpu" or mask.device.type != "cpu":
                raise InterviewPredictionError("Inference states must remain on CPU")
            if state.requires_grad or state.grad_fn is not None:
                raise InterviewPredictionError("Inference states must remain detached")
            if not torch.isfinite(state).all() or not torch.all(mask.any(dim=1)):
                raise InterviewPredictionError("Inference states must be finite and non-empty")
        if tuple(self.targets.shape) != (batch_size, len(self.horizons)):
            raise InterviewPredictionError("Inference target shape differs from horizons")
        if self.targets.dtype != torch.float32 or self.targets.device.type != "cpu":
            raise InterviewPredictionError("Inference targets must be CPU float32")
        if (
            self.targets.requires_grad
            or self.targets.grad_fn is not None
            or not torch.isfinite(self.targets).all()
        ):
            raise InterviewPredictionError("Inference targets must be finite and detached")


def _pad_cached_states(
    embeddings: Sequence[CachedEmbedding],
    *,
    state_name: str,
) -> tuple[torch.Tensor, torch.Tensor, int]:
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
        raise InterviewPredictionError(f"Cached {state_name} hidden sizes differ")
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


def collate_encoded_inference_batch(
    embeddings: Sequence[CachedEmbedding],
    targets: Sequence[Sequence[float]],
    *,
    partition: EvaluationPartition,
    horizons: tuple[int, ...] = IRVS5_HORIZONS,
) -> EncodedInferenceBatch:
    """Build an inference-only batch without weakening the trainer's TEST guard."""

    if not embeddings or len(embeddings) != len(targets):
        raise InterviewPredictionError("Cached embeddings and targets must align and be non-empty")
    if any(len(row) != len(horizons) for row in targets):
        raise InterviewPredictionError("Inference target rows must match horizons")
    document_revisions = {item.document_revision for item in embeddings}
    market_revisions = {item.market_revision for item in embeddings}
    cache_ids = {item.embedding_cache_id for item in embeddings}
    if len(document_revisions) != 1 or len(market_revisions) != 1:
        raise InterviewPredictionError("Inference batch mixes encoder revisions")
    if len(cache_ids) != 1:
        raise InterviewPredictionError("Inference batch mixes embedding caches")
    document_states, document_mask, document_hidden = _pad_cached_states(
        embeddings,
        state_name="document",
    )
    market_states, market_mask, market_hidden = _pad_cached_states(
        embeddings,
        state_name="market",
    )
    try:
        target_tensor = torch.tensor(targets, dtype=torch.float32)
    except (TypeError, ValueError) as error:
        raise InterviewPredictionError("Inference targets must be numeric") from error
    return EncodedInferenceBatch(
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


def _validate_inference_batches(
    batches: tuple[EncodedInferenceBatch, ...],
    *,
    partition: EvaluationPartition,
) -> tuple[tuple[str, ...], str, ComponentRevision, ComponentRevision]:
    if not isinstance(batches, tuple) or not batches:
        raise InterviewPredictionError(f"{partition.value} inference batches must be a tuple")
    identifiers: list[str] = []
    cache_ids: set[str] = set()
    document_revisions: set[ComponentRevision] = set()
    market_revisions: set[ComponentRevision] = set()
    for batch in batches:
        if not isinstance(batch, EncodedInferenceBatch):
            raise InterviewPredictionError("Inference accepts EncodedInferenceBatch values only")
        # Tensors remain mutable even though the batch dataclass is frozen.
        batch.__post_init__()
        if batch.partition is not partition:
            raise InterviewPredictionError(
                f"Expected {partition.value} inference batches only"
            )
        if batch.horizons != IRVS5_HORIZONS:
            raise InterviewPredictionError("IRVS inference requires horizons (1, 3, 5)")
        cache_ids.add(batch.embedding_cache_id)
        document_revisions.add(batch.document_state.revision)
        market_revisions.add(batch.market_state.revision)
        identifiers.extend(batch.observation_ids)
        tensors = (
            batch.document_state.states,
            batch.document_state.valid_mask,
            batch.market_state.states,
            batch.market_state.valid_mask,
            batch.targets,
        )
        if any(tensor.device.type != "cpu" for tensor in tensors):
            raise InterviewPredictionError("IRVS inference accepts detached CPU states only")
        if any(tensor.requires_grad or tensor.grad_fn is not None for tensor in tensors):
            raise InterviewPredictionError("IRVS inference accepts detached CPU states only")
        if not all(torch.isfinite(tensor).all() for tensor in tensors if tensor.dtype != torch.bool):
            raise InterviewPredictionError("IRVS inference tensors must be finite")
    ordered_ids = tuple(identifiers)
    if len(ordered_ids) != len(set(ordered_ids)):
        raise InterviewPredictionError(f"{partition.value} inference support repeats an ID")
    if len(cache_ids) != 1:
        raise InterviewPredictionError("Inference batches mix embedding cache IDs")
    if len(document_revisions) != 1 or len(market_revisions) != 1:
        raise InterviewPredictionError("Inference batches mix encoder revisions")
    return (
        ordered_ids,
        cache_ids.pop(),
        document_revisions.pop(),
        market_revisions.pop(),
    )


def _forecast_partition(partition: EvaluationPartition) -> ForecastPartition:
    return ForecastPartition(partition.value)


def _predict_partition(
    model: CachedDisclosureMarketModel,
    batches: tuple[EncodedInferenceBatch, ...],
    *,
    partition: EvaluationPartition,
    source_ids: tuple[str, ...],
) -> PartitionPredictions:
    output_rows: list[JointForecastObservation] = []
    forecast_partition = _forecast_partition(partition)
    for batch in batches:
        output = model(batch.document_state, batch.market_state)
        forecast = output.forecast
        batch_size = len(batch.observation_ids)
        if forecast.horizons != IRVS5_HORIZONS:
            raise InterviewPredictionError("Loaded decoder does not forecast horizons (1, 3, 5)")
        if tuple(forecast.mean.shape) != (batch_size, len(IRVS5_HORIZONS)):
            raise InterviewPredictionError("Forecast mean rows do not align with the input batch")
        if tuple(forecast.scale_tril.shape) != (
            batch_size,
            len(IRVS5_HORIZONS),
            len(IRVS5_HORIZONS),
        ):
            raise InterviewPredictionError("Forecast scale rows do not align with the input batch")
        tensors = (forecast.mean, forecast.scale_tril)
        if any(tensor.device.type != "cpu" for tensor in tensors):
            raise InterviewPredictionError("IRVS model forecasts must remain on CPU")
        if any(tensor.requires_grad or tensor.grad_fn is not None for tensor in tensors):
            raise InterviewPredictionError("IRVS model forecasts must be inference-only")
        if any(not torch.isfinite(tensor).all() for tensor in tensors):
            raise InterviewPredictionError("IRVS model forecasts must be finite")
        means = forecast.mean.tolist()
        scales = forecast.scale_tril.tolist()
        actuals = batch.targets.tolist()
        for observation_id, mean, scale, actual in zip(
            batch.observation_ids,
            means,
            scales,
            actuals,
            strict=True,
        ):
            output_rows.append(
                JointForecastObservation(
                    observation_id=observation_id,
                    partition=forecast_partition,
                    model_mean=tuple(float(value) for value in mean),
                    model_scale_tril=tuple(
                        tuple(float(value) for value in row) for row in scale
                    ),
                    actual=tuple(float(value) for value in actual),
                )
            )
    output_ids = tuple(item.observation_id for item in output_rows)
    if output_ids != source_ids:
        raise InterviewPredictionError("Prediction output rows do not align with source order")
    return PartitionPredictions(
        partition=forecast_partition,
        observations=tuple(output_rows),
        source_order_sha256=_support_sha256(
            source_ids,
            partition=forecast_partition,
            ordered=True,
        ),
    )


def predict_cached_irvs5(
    model: CachedDisclosureMarketModel,
    *,
    train_batches: tuple[EncodedInferenceBatch, ...],
    validation_batches: tuple[EncodedInferenceBatch, ...],
    test_batches: tuple[EncodedInferenceBatch, ...],
) -> IRVSPredictionSet:
    """Run one aligned CPU inference pass over strict train/validation/test support."""

    if not isinstance(model, CachedDisclosureMarketModel):
        raise InterviewPredictionError("IRVS inference requires a head-only cached model")
    try:
        model.assert_head_only_state()
    except ModelContractError as error:
        raise InterviewPredictionError("IRVS inference model is not a valid head-only state") from error
    state_tensors = tuple(model.state_dict().values())
    if not state_tensors or any(tensor.device.type != "cpu" for tensor in state_tensors):
        raise InterviewPredictionError("IRVS inference requires a loaded CPU head")
    if any(not torch.isfinite(tensor).all() for tensor in state_tensors):
        raise InterviewPredictionError("IRVS inference head contains non-finite tensors")

    validated = (
        _validate_inference_batches(train_batches, partition=EvaluationPartition.TRAIN),
        _validate_inference_batches(
            validation_batches,
            partition=EvaluationPartition.VALIDATION,
        ),
        _validate_inference_batches(test_batches, partition=EvaluationPartition.TEST),
    )
    source_ids = tuple(item[0] for item in validated)
    cache_ids = {item[1] for item in validated}
    if len(cache_ids) != 1:
        raise InterviewPredictionError("Inference partitions mix embedding cache IDs")
    document_revisions = {item[2] for item in validated}
    market_revisions = {item[3] for item in validated}
    if len(document_revisions) != 1 or len(market_revisions) != 1:
        raise InterviewPredictionError("Inference partitions mix encoder revisions")
    if model.slot_allocator.revision != next(iter(document_revisions)):
        raise InterviewPredictionError("Loaded head and document embeddings use different revisions")
    supports = tuple(set(item) for item in source_ids)
    if any(supports[left] & supports[right] for left in range(3) for right in range(left + 1, 3)):
        raise InterviewPredictionError("Inference supports overlap across partitions")

    model.eval()
    with torch.inference_mode():
        train = _predict_partition(
            model,
            train_batches,
            partition=EvaluationPartition.TRAIN,
            source_ids=source_ids[0],
        )
        validation = _predict_partition(
            model,
            validation_batches,
            partition=EvaluationPartition.VALIDATION,
            source_ids=source_ids[1],
        )
        test = _predict_partition(
            model,
            test_batches,
            partition=EvaluationPartition.TEST,
            source_ids=source_ids[2],
        )
    return IRVSPredictionSet(
        embedding_cache_id=cache_ids.pop(),
        train=train,
        validation=validation,
        test=test,
    )


@dataclass(frozen=True, slots=True)
class PredictionArtifactIdentity:
    """Exact upstream lineage and trained-head identity for persisted predictions."""

    plan_id: str
    dataset_manifest_sha256: str
    fixed_split_id: str
    lineage_lock_id: str
    embedding_cache_id: str
    training_run_id: str
    checkpoint_sha256: str

    def __post_init__(self) -> None:
        for name in (
            "plan_id",
            "dataset_manifest_sha256",
            "fixed_split_id",
            "lineage_lock_id",
            "embedding_cache_id",
            "training_run_id",
            "checkpoint_sha256",
        ):
            _require_sha256(name, getattr(self, name))

    def to_mapping(self) -> dict[str, object]:
        return {
            "checkpoint_sha256": self.checkpoint_sha256,
            "dataset_manifest_sha256": self.dataset_manifest_sha256,
            "embedding_cache_id": self.embedding_cache_id,
            "fixed_split_id": self.fixed_split_id,
            "lineage_lock_id": self.lineage_lock_id,
            "plan_id": self.plan_id,
            "schema_version": PREDICTION_ARTIFACT_SCHEMA_VERSION,
            "training_run_id": self.training_run_id,
        }

    @classmethod
    def from_mapping(cls, value: object) -> PredictionArtifactIdentity:
        mapping = _require_exact_keys(
            value,
            {
                "checkpoint_sha256",
                "dataset_manifest_sha256",
                "embedding_cache_id",
                "fixed_split_id",
                "lineage_lock_id",
                "plan_id",
                "schema_version",
                "training_run_id",
            },
            name="Prediction identity",
        )
        if mapping["schema_version"] != PREDICTION_ARTIFACT_SCHEMA_VERSION:
            raise InterviewPredictionError("Unsupported prediction identity schema")
        return cls(
            plan_id=mapping["plan_id"],
            dataset_manifest_sha256=mapping["dataset_manifest_sha256"],
            fixed_split_id=mapping["fixed_split_id"],
            lineage_lock_id=mapping["lineage_lock_id"],
            embedding_cache_id=mapping["embedding_cache_id"],
            training_run_id=mapping["training_run_id"],
            checkpoint_sha256=mapping["checkpoint_sha256"],
        )


@dataclass(frozen=True, slots=True)
class TrainActualObservation:
    observation_id: str
    actual: tuple[float, ...]

    def __post_init__(self) -> None:
        _require_sha256("observation_id", self.observation_id)
        if len(self.actual) != len(IRVS5_HORIZONS) or any(
            type(value) not in (int, float) or not math.isfinite(value) for value in self.actual
        ):
            raise InterviewPredictionError("Train actual must contain finite 1/3/5 values")


@dataclass(frozen=True, slots=True)
class PredictionArtifactFile:
    name: str
    sha256: str
    byte_count: int

    def __post_init__(self) -> None:
        if self.name not in _OUTPUT_NAMES:
            raise InterviewPredictionError("Prediction manifest names an unexpected output")
        _require_sha256("output sha256", self.sha256)
        if type(self.byte_count) is not int or self.byte_count <= 0:
            raise InterviewPredictionError("Prediction output byte count must be positive")

    def to_mapping(self) -> dict[str, object]:
        return {"byte_count": self.byte_count, "name": self.name, "sha256": self.sha256}


@dataclass(frozen=True, slots=True)
class PersistedPredictionArtifact:
    artifact_id: str
    directory: Path
    identity: PredictionArtifactIdentity
    train_actuals: tuple[TrainActualObservation, ...]
    validation: PartitionPredictions
    test: PartitionPredictions
    files: tuple[PredictionArtifactFile, ...]
    manifest_sha256: str

    def __post_init__(self) -> None:
        _require_sha256("prediction artifact_id", self.artifact_id)
        _require_sha256("prediction manifest_sha256", self.manifest_sha256)


def _observation_mapping(observation: JointForecastObservation) -> dict[str, object]:
    return {
        "actual": list(observation.actual),
        "model_mean": list(observation.model_mean),
        "model_scale_tril": [list(row) for row in observation.model_scale_tril],
        "observation_id": observation.observation_id,
        "partition": observation.partition.value,
    }


def _train_actual_mapping(observation: JointForecastObservation) -> dict[str, object]:
    return {
        "actual": list(observation.actual),
        "observation_id": observation.observation_id,
        "partition": ForecastPartition.TRAIN.value,
    }


def _jsonl(rows: Iterable[dict[str, object]]) -> bytes:
    return b"".join(_canonical_json(row) for row in rows)


def _support_mapping(
    partition: ForecastPartition,
    identifiers: tuple[str, ...],
) -> dict[str, object]:
    return {
        "count": len(identifiers),
        "ordered_support_sha256": _support_sha256(
            identifiers,
            partition=partition,
            ordered=True,
        ),
        "partition": partition.value,
        "support_sha256": _support_sha256(
            identifiers,
            partition=partition,
            ordered=False,
        ),
    }


def _artifact_content(
    predictions: IRVSPredictionSet,
    identity: PredictionArtifactIdentity,
) -> tuple[dict[str, bytes], dict[str, Any], str]:
    if predictions.embedding_cache_id != identity.embedding_cache_id:
        raise InterviewPredictionError("Prediction set and artifact identity cache IDs differ")
    content = {
        _IDENTITY_NAME: _canonical_json(identity.to_mapping()),
        _TRAIN_NAME: _jsonl(_train_actual_mapping(item) for item in predictions.train.observations),
        _VALIDATION_NAME: _jsonl(
            _observation_mapping(item) for item in predictions.validation.observations
        ),
        _TEST_NAME: _jsonl(_observation_mapping(item) for item in predictions.test.observations),
    }
    outputs = tuple(
        PredictionArtifactFile(name=name, sha256=_sha256(content[name]), byte_count=len(content[name]))
        for name in _OUTPUT_NAMES
    )
    supports = [
        _support_mapping(ForecastPartition.TRAIN, predictions.train.observation_ids),
        _support_mapping(ForecastPartition.VALIDATION, predictions.validation.observation_ids),
        _support_mapping(ForecastPartition.TEST, predictions.test.observation_ids),
    ]
    manifest_core: dict[str, Any] = {
        "artifact_kind": _ARTIFACT_KIND,
        "identity_sha256": _sha256(content[_IDENTITY_NAME]),
        "outputs": [item.to_mapping() for item in outputs],
        "schema_version": PREDICTION_ARTIFACT_SCHEMA_VERSION,
        "supports": supports,
    }
    artifact_id = _sha256(_canonical_json(manifest_core))
    manifest = {"artifact_id": artifact_id, **manifest_core}
    content[_MANIFEST_NAME] = _canonical_json(manifest)
    return content, manifest, artifact_id


class InterviewPredictionArtifactWriter:
    """Write or strictly reuse one immutable canonical prediction directory."""

    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root.expanduser().absolute()

    def write(
        self,
        predictions: IRVSPredictionSet,
        identity: PredictionArtifactIdentity,
    ) -> PersistedPredictionArtifact:
        content, _, artifact_id = _artifact_content(predictions, identity)
        self.output_root.mkdir(parents=True, exist_ok=True)
        if not self.output_root.is_dir() or self.output_root.is_symlink():
            raise InterviewPredictionError("Prediction output root must be a real directory")
        target = self.output_root / f"irvs-pred-{artifact_id[:20]}"
        if target.exists():
            return self._require_existing(target, predictions, identity, artifact_id)

        staging = Path(
            tempfile.mkdtemp(prefix=f".irvs-pred-{artifact_id[:12]}-", dir=self.output_root)
        )
        try:
            for name in (*_OUTPUT_NAMES, _MANIFEST_NAME):
                with (staging / name).open("xb") as output:
                    output.write(content[name])
            try:
                staging.rename(target)
            except OSError:
                if not target.exists():
                    raise
            if staging.exists():
                shutil.rmtree(staging)
            return self._require_existing(target, predictions, identity, artifact_id)
        finally:
            if staging.exists():
                shutil.rmtree(staging)

    @staticmethod
    def _require_existing(
        target: Path,
        predictions: IRVSPredictionSet,
        identity: PredictionArtifactIdentity,
        artifact_id: str,
    ) -> PersistedPredictionArtifact:
        restored = InterviewPredictionArtifactReader(target).read(expected_identity=identity)
        train_actuals = tuple(
            TrainActualObservation(item.observation_id, item.actual)
            for item in predictions.train.observations
        )
        if (
            restored.artifact_id != artifact_id
            or restored.train_actuals != train_actuals
            or restored.validation != predictions.validation
            or restored.test != predictions.test
        ):
            raise InterviewPredictionError("Existing immutable prediction artifact differs")
        return restored


class InterviewPredictionArtifactReader:
    """Strictly verify hashes, schemas, supports, row order, and exact file set."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory.expanduser().absolute()

    def read(
        self,
        *,
        expected_identity: PredictionArtifactIdentity | None = None,
    ) -> PersistedPredictionArtifact:
        if not self.directory.is_dir() or self.directory.is_symlink():
            raise InterviewPredictionError("Prediction artifact must be a real directory")
        paths = tuple(self.directory.iterdir())
        if any(not path.is_file() or path.is_symlink() for path in paths):
            raise InterviewPredictionError("Prediction artifact may contain regular files only")
        names = {path.name for path in paths}
        if names != _EXPECTED_NAMES:
            raise InterviewPredictionError("Prediction artifact file set differs from schema v1")

        content = {name: (self.directory / name).read_bytes() for name in _EXPECTED_NAMES}
        manifest = _parse_canonical_json(content[_MANIFEST_NAME], name=_MANIFEST_NAME)
        manifest = _require_exact_keys(
            manifest,
            {
                "artifact_id",
                "artifact_kind",
                "identity_sha256",
                "outputs",
                "schema_version",
                "supports",
            },
            name="Prediction manifest",
        )
        if (
            manifest["artifact_kind"] != _ARTIFACT_KIND
            or manifest["schema_version"] != PREDICTION_ARTIFACT_SCHEMA_VERSION
        ):
            raise InterviewPredictionError("Unsupported prediction artifact schema")

        files = self._read_files(manifest["outputs"], content)
        identity_sha256 = _sha256(content[_IDENTITY_NAME])
        if manifest["identity_sha256"] != identity_sha256:
            raise InterviewPredictionError("Prediction identity hash differs from manifest")
        identity = PredictionArtifactIdentity.from_mapping(
            _parse_canonical_json(content[_IDENTITY_NAME], name=_IDENTITY_NAME)
        )
        if expected_identity is not None and identity != expected_identity:
            raise InterviewPredictionError("Prediction artifact identity differs from expected")

        train_actuals = self._read_train_actuals(content[_TRAIN_NAME])
        validation_rows = self._read_forecasts(
            content[_VALIDATION_NAME],
            partition=ForecastPartition.VALIDATION,
            name=_VALIDATION_NAME,
        )
        test_rows = self._read_forecasts(
            content[_TEST_NAME],
            partition=ForecastPartition.TEST,
            name=_TEST_NAME,
        )
        support_rows = self._read_supports(
            manifest["supports"],
            train_actuals=train_actuals,
            validation_rows=validation_rows,
            test_rows=test_rows,
        )
        validation = PartitionPredictions(
            ForecastPartition.VALIDATION,
            validation_rows,
            support_rows[ForecastPartition.VALIDATION]["ordered_support_sha256"],
        )
        test = PartitionPredictions(
            ForecastPartition.TEST,
            test_rows,
            support_rows[ForecastPartition.TEST]["ordered_support_sha256"],
        )
        identifiers = (
            {item.observation_id for item in train_actuals},
            set(validation.observation_ids),
            set(test.observation_ids),
        )
        if any(identifiers[left] & identifiers[right] for left in range(3) for right in range(left + 1, 3)):
            raise InterviewPredictionError("Persisted prediction supports overlap")

        manifest_core = {key: value for key, value in manifest.items() if key != "artifact_id"}
        artifact_id = _sha256(_canonical_json(manifest_core))
        if manifest["artifact_id"] != artifact_id:
            raise InterviewPredictionError("Prediction artifact ID differs from manifest content")
        return PersistedPredictionArtifact(
            artifact_id=artifact_id,
            directory=self.directory,
            identity=identity,
            train_actuals=train_actuals,
            validation=validation,
            test=test,
            files=files,
            manifest_sha256=_sha256(content[_MANIFEST_NAME]),
        )

    @staticmethod
    def _read_files(
        value: object,
        content: dict[str, bytes],
    ) -> tuple[PredictionArtifactFile, ...]:
        if not isinstance(value, list) or len(value) != len(_OUTPUT_NAMES):
            raise InterviewPredictionError("Prediction output manifest is incomplete")
        result: list[PredictionArtifactFile] = []
        for expected_name, item in zip(_OUTPUT_NAMES, value, strict=True):
            mapping = _require_exact_keys(
                item,
                {"byte_count", "name", "sha256"},
                name="Prediction output",
            )
            output = PredictionArtifactFile(
                name=mapping["name"],
                sha256=mapping["sha256"],
                byte_count=mapping["byte_count"],
            )
            if output.name != expected_name:
                raise InterviewPredictionError("Prediction outputs are not in schema order")
            observed = content[expected_name]
            if output.byte_count != len(observed) or output.sha256 != _sha256(observed):
                raise InterviewPredictionError(f"Prediction output integrity failed: {expected_name}")
            result.append(output)
        return tuple(result)

    @staticmethod
    def _read_train_actuals(content: bytes) -> tuple[TrainActualObservation, ...]:
        rows = _parse_canonical_jsonl(content, name=_TRAIN_NAME)
        result: list[TrainActualObservation] = []
        for row in rows:
            mapping = _require_exact_keys(
                row,
                {"actual", "observation_id", "partition"},
                name="Train actual row",
            )
            if mapping["partition"] != ForecastPartition.TRAIN.value:
                raise InterviewPredictionError("Train actual file contains another partition")
            if not isinstance(mapping["actual"], list):
                raise InterviewPredictionError("Train actual values must be a list")
            result.append(
                TrainActualObservation(
                    observation_id=mapping["observation_id"],
                    actual=tuple(mapping["actual"]),
                )
            )
        return tuple(result)

    @staticmethod
    def _read_forecasts(
        content: bytes,
        *,
        partition: ForecastPartition,
        name: str,
    ) -> tuple[JointForecastObservation, ...]:
        rows = _parse_canonical_jsonl(content, name=name)
        result: list[JointForecastObservation] = []
        for row in rows:
            mapping = _require_exact_keys(
                row,
                {
                    "actual",
                    "model_mean",
                    "model_scale_tril",
                    "observation_id",
                    "partition",
                },
                name="Forecast row",
            )
            if mapping["partition"] != partition.value:
                raise InterviewPredictionError(f"{name} contains another partition")
            if not all(
                isinstance(mapping[key], list)
                for key in ("actual", "model_mean", "model_scale_tril")
            ):
                raise InterviewPredictionError("Forecast numeric values must be JSON arrays")
            scale = mapping["model_scale_tril"]
            if not all(isinstance(item, list) for item in scale):
                raise InterviewPredictionError("Forecast scale must be a matrix")
            try:
                result.append(
                    JointForecastObservation(
                        observation_id=mapping["observation_id"],
                        partition=partition,
                        model_mean=tuple(mapping["model_mean"]),
                        model_scale_tril=tuple(tuple(item) for item in scale),
                        actual=tuple(mapping["actual"]),
                    )
                )
            except InterviewEvaluationError as error:
                raise InterviewPredictionError(f"Invalid persisted forecast row: {error}") from error
        return tuple(result)

    @staticmethod
    def _read_supports(
        value: object,
        *,
        train_actuals: tuple[TrainActualObservation, ...],
        validation_rows: tuple[JointForecastObservation, ...],
        test_rows: tuple[JointForecastObservation, ...],
    ) -> dict[ForecastPartition, dict[str, Any]]:
        if not isinstance(value, list) or len(value) != 3:
            raise InterviewPredictionError("Prediction support manifest is incomplete")
        rows_by_partition = {
            ForecastPartition.TRAIN: tuple(item.observation_id for item in train_actuals),
            ForecastPartition.VALIDATION: tuple(item.observation_id for item in validation_rows),
            ForecastPartition.TEST: tuple(item.observation_id for item in test_rows),
        }
        result: dict[ForecastPartition, dict[str, Any]] = {}
        for expected_partition, item in zip(ForecastPartition, value, strict=True):
            mapping = _require_exact_keys(
                item,
                {"count", "ordered_support_sha256", "partition", "support_sha256"},
                name="Prediction support",
            )
            if mapping["partition"] != expected_partition.value:
                raise InterviewPredictionError("Prediction supports are not in schema order")
            identifiers = rows_by_partition[expected_partition]
            expected = _support_mapping(expected_partition, identifiers)
            if mapping != expected:
                raise InterviewPredictionError("Prediction support hash/count differs from rows")
            result[expected_partition] = mapping
        return result
