"""Strict immutable IRVS-4 artifacts for one cached-head training run."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NoReturn

import torch
from safetensors import SafetensorError
from safetensors.torch import load as load_safetensors

from ..models.cached_training import (
    CACHED_TRAINING_SCHEMA_VERSION,
    CachedEpochRecord,
    CachedTrainingConfig,
    CachedTrainingResult,
    CachedTrainingRunManifest,
)
from ..models.contracts import ModelContractError


INTERVIEW_TRAINING_ARTIFACT_SCHEMA_VERSION = 1
_ARTIFACT_KIND = "irvs-4-cached-head-training"
_CONFIG_NAME = "training-config.json"
_HISTORY_NAME = "epoch-history.json"
_CHECKPOINT_NAME = "head.safetensors"
_MANIFEST_NAME = "training-manifest.json"
_PAYLOAD_NAMES = (_HISTORY_NAME, _CHECKPOINT_NAME, _CONFIG_NAME)
_EXPECTED_NAMES = frozenset((*_PAYLOAD_NAMES, _MANIFEST_NAME))
_HEAD_PREFIXES = ("slot_allocator.", "fusion.", "decoder.")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class InterviewTrainingArtifactError(ModelContractError):
    """An IRVS-4 training bundle is inconsistent, mutable, or corrupt."""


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
        raise InterviewTrainingArtifactError(
            "IRVS-4 artifact value is not strict canonical JSON"
        ) from error
    return (text + "\n").encode("utf-8")


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _require_sha256(name: str, value: object) -> str:
    if type(value) is not str or not _SHA256.fullmatch(value):
        raise InterviewTrainingArtifactError(f"{name} must be a full SHA-256")
    return value


def _reject_constant(value: str) -> NoReturn:
    raise InterviewTrainingArtifactError(f"Non-finite JSON number is forbidden: {value}")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value: dict[str, object] = {}
    for key, item in pairs:
        if key in value:
            raise InterviewTrainingArtifactError(f"Duplicate JSON object key is forbidden: {key}")
        value[key] = item
    return value


def _read_canonical_json(content: bytes, name: str) -> object:
    try:
        value = json.loads(
            content.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise InterviewTrainingArtifactError(f"{name} is not strict UTF-8 JSON") from error
    if _canonical_json(value) != content:
        raise InterviewTrainingArtifactError(f"{name} is not canonical JSON")
    return value


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise InterviewTrainingArtifactError(f"{name} must be a JSON object")
    return value


def _exact_fields(value: Mapping[str, object], expected: set[str], name: str) -> None:
    if set(value) != expected:
        raise InterviewTrainingArtifactError(f"{name} fields differ from schema v1")


def _string(value: object, name: str) -> str:
    if type(value) is not str or not value.strip():
        raise InterviewTrainingArtifactError(f"{name} must be a non-empty string")
    return value


def _integer(value: object, name: str) -> int:
    if type(value) is not int:
        raise InterviewTrainingArtifactError(f"{name} must be an integer")
    return value


def _float(value: object, name: str) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise InterviewTrainingArtifactError(f"{name} must be a finite JSON float")
    return value


@dataclass(frozen=True, slots=True)
class TrainingArtifactFile:
    """Hash and byte length for one non-manifest bundle payload."""

    name: str
    sha256: str
    byte_count: int

    def __post_init__(self) -> None:
        if self.name not in _PAYLOAD_NAMES:
            raise InterviewTrainingArtifactError("IRVS-4 output name differs from schema v1")
        _require_sha256(f"{self.name} hash", self.sha256)
        if type(self.byte_count) is not int or self.byte_count <= 0:
            raise InterviewTrainingArtifactError(f"{self.name} byte count must be positive")

    def to_mapping(self) -> dict[str, object]:
        return {
            "byte_count": self.byte_count,
            "name": self.name,
            "sha256": self.sha256,
        }

    @classmethod
    def from_mapping(cls, value: object) -> TrainingArtifactFile:
        item = _mapping(value, "IRVS-4 output")
        _exact_fields(item, {"byte_count", "name", "sha256"}, "IRVS-4 output")
        return cls(
            name=_string(item["name"], "IRVS-4 output name"),
            sha256=_require_sha256("IRVS-4 output hash", item["sha256"]),
            byte_count=_integer(item["byte_count"], "IRVS-4 output byte count"),
        )


@dataclass(frozen=True, slots=True)
class TrainingCheckpointTensor:
    """Shape-only description of one head tensor; never tensor values."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    numel: int

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.name.startswith(_HEAD_PREFIXES):
            raise InterviewTrainingArtifactError(
                "IRVS-4 checkpoint contains a tensor outside the cached head"
            )
        if not self.dtype.strip():
            raise InterviewTrainingArtifactError("IRVS-4 tensor dtype cannot be blank")
        if any(type(size) is not int or size < 0 for size in self.shape):
            raise InterviewTrainingArtifactError("IRVS-4 tensor shape is invalid")
        if type(self.numel) is not int or self.numel < 0:
            raise InterviewTrainingArtifactError("IRVS-4 tensor element count is invalid")
        expected_numel = math.prod(self.shape)
        if expected_numel != self.numel:
            raise InterviewTrainingArtifactError("IRVS-4 tensor shape and element count differ")

    def to_mapping(self) -> dict[str, object]:
        return {
            "dtype": self.dtype,
            "name": self.name,
            "numel": self.numel,
            "shape": list(self.shape),
        }

    @classmethod
    def from_mapping(cls, value: object) -> TrainingCheckpointTensor:
        item = _mapping(value, "IRVS-4 checkpoint tensor")
        _exact_fields(
            item,
            {"dtype", "name", "numel", "shape"},
            "IRVS-4 checkpoint tensor",
        )
        shape_value = item["shape"]
        if not isinstance(shape_value, list):
            raise InterviewTrainingArtifactError("IRVS-4 tensor shape must be an array")
        shape = tuple(_integer(size, "IRVS-4 tensor dimension") for size in shape_value)
        return cls(
            name=_string(item["name"], "IRVS-4 tensor name"),
            dtype=_string(item["dtype"], "IRVS-4 tensor dtype"),
            shape=shape,
            numel=_integer(item["numel"], "IRVS-4 tensor element count"),
        )


def _run_manifest_from_mapping(value: object) -> CachedTrainingRunManifest:
    item = _mapping(value, "IRVS-4 training run")
    expected = {
        "best_epoch",
        "best_validation_nll",
        "checkpoint_byte_count",
        "checkpoint_sha256",
        "checkpoint_tensor_manifest_sha256",
        "embedding_cache_id",
        "history_sha256",
        "runtime_seconds",
        "schema_version",
        "stop_reason",
        "torch_version",
        "train_support_sha256",
        "trainable_parameter_count",
        "training_config_id",
        "training_run_id",
        "validation_support_sha256",
    }
    _exact_fields(item, expected, "IRVS-4 training run")
    if _integer(item["schema_version"], "cached training schema version") != 1:
        raise InterviewTrainingArtifactError("Unsupported cached training schema")
    try:
        manifest = CachedTrainingRunManifest(
            embedding_cache_id=_require_sha256("embedding cache ID", item["embedding_cache_id"]),
            training_config_id=_require_sha256("training config ID", item["training_config_id"]),
            train_support_sha256=_require_sha256(
                "train support hash", item["train_support_sha256"]
            ),
            validation_support_sha256=_require_sha256(
                "validation support hash", item["validation_support_sha256"]
            ),
            history_sha256=_require_sha256("history hash", item["history_sha256"]),
            checkpoint_sha256=_require_sha256("checkpoint hash", item["checkpoint_sha256"]),
            checkpoint_tensor_manifest_sha256=_require_sha256(
                "checkpoint tensor manifest hash",
                item["checkpoint_tensor_manifest_sha256"],
            ),
            checkpoint_byte_count=_integer(item["checkpoint_byte_count"], "checkpoint byte count"),
            best_epoch=_integer(item["best_epoch"], "best epoch"),
            best_validation_nll=_float(item["best_validation_nll"], "best validation NLL"),
            trainable_parameter_count=_integer(
                item["trainable_parameter_count"], "trainable parameter count"
            ),
            stop_reason=_string(item["stop_reason"], "training stop reason"),
            runtime_seconds=_float(item["runtime_seconds"], "training runtime"),
            torch_version=_string(item["torch_version"], "PyTorch version"),
        )
    except ModelContractError as error:
        raise InterviewTrainingArtifactError("IRVS-4 cached training run is invalid") from error
    expected_run_id = _require_sha256("training run ID", item["training_run_id"])
    if manifest.training_run_id != expected_run_id:
        raise InterviewTrainingArtifactError("IRVS-4 training run ID differs")
    return manifest


@dataclass(frozen=True, slots=True)
class InterviewTrainingManifest:
    """Dataset, lineage, cache, support, runtime, and checkpoint binding."""

    plan_id: str
    dataset_build_id: str
    dataset_manifest_sha256: str
    lineage_registry_id: str
    run_manifest: CachedTrainingRunManifest
    checkpoint_tensors: tuple[TrainingCheckpointTensor, ...]
    outputs: tuple[TrainingArtifactFile, ...]

    def __post_init__(self) -> None:
        for name, value in (
            ("plan ID", self.plan_id),
            ("dataset build ID", self.dataset_build_id),
            ("dataset manifest hash", self.dataset_manifest_sha256),
            ("lineage registry ID", self.lineage_registry_id),
        ):
            _require_sha256(name, value)
        if not isinstance(self.run_manifest, CachedTrainingRunManifest):
            raise InterviewTrainingArtifactError("IRVS-4 training run manifest is invalid")
        tensor_names = tuple(tensor.name for tensor in self.checkpoint_tensors)
        if not tensor_names or tensor_names != tuple(sorted(set(tensor_names))):
            raise InterviewTrainingArtifactError(
                "IRVS-4 checkpoint tensor names must be sorted and unique"
            )
        output_names = tuple(output.name for output in self.outputs)
        if output_names != _PAYLOAD_NAMES:
            raise InterviewTrainingArtifactError(
                "IRVS-4 manifest must describe the exact payload set"
            )
        output_by_name = {output.name: output for output in self.outputs}
        run = self.run_manifest
        if output_by_name[_CONFIG_NAME].sha256 != run.training_config_id:
            raise InterviewTrainingArtifactError("IRVS-4 config hash differs from its run")
        if output_by_name[_HISTORY_NAME].sha256 != run.history_sha256:
            raise InterviewTrainingArtifactError("IRVS-4 history hash differs from its run")
        checkpoint = output_by_name[_CHECKPOINT_NAME]
        if (
            checkpoint.sha256 != run.checkpoint_sha256
            or checkpoint.byte_count != run.checkpoint_byte_count
        ):
            raise InterviewTrainingArtifactError("IRVS-4 checkpoint output differs from its run")
        tensor_hash = _sha256(
            _canonical_json([tensor.to_mapping() for tensor in self.checkpoint_tensors])
        )
        if tensor_hash != run.checkpoint_tensor_manifest_sha256:
            raise InterviewTrainingArtifactError(
                "IRVS-4 checkpoint tensor manifest hash differs from its run"
            )
        if sum(tensor.numel for tensor in self.checkpoint_tensors) != (
            run.trainable_parameter_count
        ):
            raise InterviewTrainingArtifactError(
                "IRVS-4 checkpoint tensors differ from the trainable parameter count"
            )

    @property
    def training_run_id(self) -> str:
        return self.run_manifest.training_run_id

    def to_mapping(self) -> dict[str, object]:
        return {
            "artifact_kind": _ARTIFACT_KIND,
            "checkpoint_tensor_manifest": [
                tensor.to_mapping() for tensor in self.checkpoint_tensors
            ],
            "dataset_build_id": self.dataset_build_id,
            "dataset_manifest_sha256": self.dataset_manifest_sha256,
            "lineage_registry_id": self.lineage_registry_id,
            "outputs": [output.to_mapping() for output in self.outputs],
            "plan_id": self.plan_id,
            "schema_version": INTERVIEW_TRAINING_ARTIFACT_SCHEMA_VERSION,
            "training_run": self.run_manifest.to_mapping(),
        }

    @classmethod
    def from_mapping(cls, value: object) -> InterviewTrainingManifest:
        item = _mapping(value, "IRVS-4 training manifest")
        expected = {
            "artifact_kind",
            "checkpoint_tensor_manifest",
            "dataset_build_id",
            "dataset_manifest_sha256",
            "lineage_registry_id",
            "outputs",
            "plan_id",
            "schema_version",
            "training_run",
        }
        _exact_fields(item, expected, "IRVS-4 training manifest")
        if item["artifact_kind"] != _ARTIFACT_KIND:
            raise InterviewTrainingArtifactError("IRVS-4 artifact kind differs")
        if _integer(item["schema_version"], "IRVS-4 schema version") != 1:
            raise InterviewTrainingArtifactError("Unsupported IRVS-4 artifact schema")
        tensor_values = item["checkpoint_tensor_manifest"]
        output_values = item["outputs"]
        if not isinstance(tensor_values, list) or not isinstance(output_values, list):
            raise InterviewTrainingArtifactError(
                "IRVS-4 tensor manifest and outputs must be arrays"
            )
        return cls(
            plan_id=_require_sha256("plan ID", item["plan_id"]),
            dataset_build_id=_require_sha256("dataset build ID", item["dataset_build_id"]),
            dataset_manifest_sha256=_require_sha256(
                "dataset manifest hash", item["dataset_manifest_sha256"]
            ),
            lineage_registry_id=_require_sha256("lineage registry ID", item["lineage_registry_id"]),
            run_manifest=_run_manifest_from_mapping(item["training_run"]),
            checkpoint_tensors=tuple(
                TrainingCheckpointTensor.from_mapping(tensor) for tensor in tensor_values
            ),
            outputs=tuple(TrainingArtifactFile.from_mapping(output) for output in output_values),
        )


@dataclass(frozen=True, slots=True)
class PersistedInterviewTraining:
    training_run_id: str
    directory: Path
    manifest_sha256: str
    manifest_byte_count: int


@dataclass(frozen=True, slots=True)
class RestoredInterviewTraining:
    """Strictly restored cached-head inputs and evidence."""

    directory: Path
    checkpoint_bytes: bytes
    config: CachedTrainingConfig
    history: tuple[CachedEpochRecord, ...]
    manifest: InterviewTrainingManifest

    @property
    def result(self) -> CachedTrainingResult:
        """Recreate the existing cached-training result without raw inputs."""

        run = self.manifest.run_manifest
        return CachedTrainingResult(
            best_epoch=run.best_epoch,
            best_validation_nll=run.best_validation_nll,
            history=self.history,
            checkpoint_sha256=run.checkpoint_sha256,
            checkpoint_bytes=self.checkpoint_bytes,
            run_manifest=run,
        )


def _config_from_mapping(value: object) -> CachedTrainingConfig:
    item = _mapping(value, "IRVS-4 training config")
    expected = {
        "diversity_coefficient",
        "early_stopping_patience",
        "gradient_clip_norm",
        "learning_rate",
        "maximum_epochs",
        "maximum_seconds",
        "maximum_tensor_bytes_per_batch",
        "schema_version",
        "seed",
        "sparsity_coefficient",
        "weight_decay",
    }
    _exact_fields(item, expected, "IRVS-4 training config")
    if _integer(item["schema_version"], "cached training schema version") != (
        CACHED_TRAINING_SCHEMA_VERSION
    ):
        raise InterviewTrainingArtifactError("Unsupported cached training schema")
    try:
        return CachedTrainingConfig(
            seed=_integer(item["seed"], "training seed"),
            maximum_epochs=_integer(item["maximum_epochs"], "maximum epochs"),
            maximum_seconds=_float(item["maximum_seconds"], "maximum seconds"),
            maximum_tensor_bytes_per_batch=_integer(
                item["maximum_tensor_bytes_per_batch"], "batch tensor-byte limit"
            ),
            learning_rate=_float(item["learning_rate"], "learning rate"),
            weight_decay=_float(item["weight_decay"], "weight decay"),
            gradient_clip_norm=_float(item["gradient_clip_norm"], "gradient clip norm"),
            early_stopping_patience=_integer(
                item["early_stopping_patience"], "early-stopping patience"
            ),
            sparsity_coefficient=_float(item["sparsity_coefficient"], "sparsity coefficient"),
            diversity_coefficient=_float(item["diversity_coefficient"], "diversity coefficient"),
            schema_version=_integer(item["schema_version"], "training schema version"),
        )
    except ModelContractError as error:
        raise InterviewTrainingArtifactError("IRVS-4 training config is invalid") from error


def _history_from_value(value: object) -> tuple[CachedEpochRecord, ...]:
    if not isinstance(value, list) or not value:
        raise InterviewTrainingArtifactError("IRVS-4 epoch history must be a non-empty array")
    records: list[CachedEpochRecord] = []
    for raw_record in value:
        item = _mapping(raw_record, "IRVS-4 epoch record")
        _exact_fields(
            item,
            {"epoch", "train_loss", "validation_nll"},
            "IRVS-4 epoch record",
        )
        try:
            record = CachedEpochRecord(
                epoch=_integer(item["epoch"], "epoch"),
                train_loss=_float(item["train_loss"], "training loss"),
                validation_nll=_float(item["validation_nll"], "validation NLL"),
            )
        except ModelContractError as error:
            raise InterviewTrainingArtifactError(
                "IRVS-4 epoch history contains an invalid record"
            ) from error
        records.append(record)
    history = tuple(records)
    if tuple(record.epoch for record in history) != tuple(range(len(history))):
        raise InterviewTrainingArtifactError(
            "IRVS-4 epoch history must be contiguous and start at zero"
        )
    return history


def _checkpoint_tensors(content: bytes) -> tuple[TrainingCheckpointTensor, ...]:
    if type(content) is not bytes or not content:
        raise InterviewTrainingArtifactError("IRVS-4 checkpoint bytes cannot be empty")
    try:
        tensors = load_safetensors(content)
    except (SafetensorError, ValueError, RuntimeError) as error:
        raise InterviewTrainingArtifactError(
            "IRVS-4 checkpoint is not valid safetensors"
        ) from error
    if not tensors:
        raise InterviewTrainingArtifactError("IRVS-4 checkpoint cannot be empty")
    try:
        header_size = int.from_bytes(content[:8], "little")
        header = json.loads(content[8 : 8 + header_size].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, OverflowError) as error:
        raise InterviewTrainingArtifactError(
            "IRVS-4 checkpoint has an invalid safetensors header"
        ) from error
    if not isinstance(header, Mapping) or "__metadata__" in header:
        raise InterviewTrainingArtifactError("IRVS-4 checkpoint metadata is forbidden")
    records: list[TrainingCheckpointTensor] = []
    for name, tensor in sorted(tensors.items()):
        if not name.startswith(_HEAD_PREFIXES):
            raise InterviewTrainingArtifactError(
                "IRVS-4 checkpoint contains encoder or non-head tensors"
            )
        if tensor.dtype is not torch.float32:
            raise InterviewTrainingArtifactError("IRVS-4 cached-head tensors must be float32")
        if not torch.isfinite(tensor).all():
            raise InterviewTrainingArtifactError("IRVS-4 checkpoint contains a non-finite tensor")
        records.append(
            TrainingCheckpointTensor(
                name=name,
                dtype=str(tensor.dtype),
                shape=tuple(tensor.shape),
                numel=tensor.numel(),
            )
        )
    return tuple(records)


def _validate_result(
    config: CachedTrainingConfig,
    result: CachedTrainingResult,
    *,
    config_bytes: bytes,
    history_bytes: bytes,
    checkpoint_tensors: tuple[TrainingCheckpointTensor, ...],
) -> None:
    if not isinstance(result.run_manifest, CachedTrainingRunManifest):
        raise InterviewTrainingArtifactError("IRVS-4 result has no cached run manifest")
    run = result.run_manifest
    if result.checkpoint_sha256 != _sha256(result.checkpoint_bytes):
        raise InterviewTrainingArtifactError("IRVS-4 result checkpoint hash differs")
    if (
        result.checkpoint_sha256 != run.checkpoint_sha256
        or len(result.checkpoint_bytes) != run.checkpoint_byte_count
    ):
        raise InterviewTrainingArtifactError("IRVS-4 result checkpoint differs from its run")
    if _sha256(config_bytes) != config.config_id or config.config_id != run.training_config_id:
        raise InterviewTrainingArtifactError("IRVS-4 config differs from its run")
    if _sha256(history_bytes) != run.history_sha256:
        raise InterviewTrainingArtifactError("IRVS-4 history differs from its run")
    tensor_hash = _sha256(_canonical_json([tensor.to_mapping() for tensor in checkpoint_tensors]))
    if tensor_hash != run.checkpoint_tensor_manifest_sha256:
        raise InterviewTrainingArtifactError(
            "IRVS-4 checkpoint tensor manifest differs from its run"
        )
    if result.best_epoch != run.best_epoch or result.best_validation_nll != run.best_validation_nll:
        raise InterviewTrainingArtifactError("IRVS-4 best checkpoint evidence differs")
    matches = [record for record in result.history if record.epoch == run.best_epoch]
    if len(matches) != 1 or matches[0].validation_nll != run.best_validation_nll:
        raise InterviewTrainingArtifactError("IRVS-4 best epoch is not bound to its history")
    minimum = min(record.validation_nll for record in result.history)
    if run.best_validation_nll != minimum:
        raise InterviewTrainingArtifactError(
            "IRVS-4 selected checkpoint is not the best validation epoch"
        )


def _output_record(name: str, content: bytes) -> TrainingArtifactFile:
    return TrainingArtifactFile(name=name, sha256=_sha256(content), byte_count=len(content))


class InterviewTrainingArtifactWriter:
    """Persist exactly one immutable config/history/head/manifest bundle."""

    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root.expanduser().resolve()

    @staticmethod
    def _put_exact(path: Path, content: bytes) -> None:
        try:
            with path.open("xb") as output:
                output.write(content)
            return
        except FileExistsError:
            pass
        if not path.is_file() or path.is_symlink() or path.read_bytes() != content:
            raise InterviewTrainingArtifactError(
                f"Existing immutable IRVS-4 artifact differs: {path.name}"
            )

    def write(
        self,
        result: CachedTrainingResult,
        config: CachedTrainingConfig,
        *,
        plan_id: str,
        dataset_build_id: str,
        dataset_manifest_sha256: str,
        lineage_registry_id: str,
    ) -> PersistedInterviewTraining:
        if not isinstance(result, CachedTrainingResult):
            raise InterviewTrainingArtifactError("IRVS-4 output requires CachedTrainingResult")
        if not isinstance(config, CachedTrainingConfig):
            raise InterviewTrainingArtifactError("IRVS-4 output requires CachedTrainingConfig")
        config_mapping = asdict(config)
        _config_from_mapping(config_mapping)
        history_mapping = [asdict(record) for record in result.history]
        history = _history_from_value(history_mapping)
        if history != result.history:
            raise InterviewTrainingArtifactError("IRVS-4 result history type differs")
        config_bytes = _canonical_json(config_mapping)
        history_bytes = _canonical_json(history_mapping)
        checkpoint_tensors = _checkpoint_tensors(result.checkpoint_bytes)
        _validate_result(
            config,
            result,
            config_bytes=config_bytes,
            history_bytes=history_bytes,
            checkpoint_tensors=checkpoint_tensors,
        )
        payloads = {
            _CONFIG_NAME: config_bytes,
            _HISTORY_NAME: history_bytes,
            _CHECKPOINT_NAME: result.checkpoint_bytes,
        }
        outputs = tuple(_output_record(name, payloads[name]) for name in _PAYLOAD_NAMES)
        manifest = InterviewTrainingManifest(
            plan_id=_require_sha256("plan ID", plan_id),
            dataset_build_id=_require_sha256("dataset build ID", dataset_build_id),
            dataset_manifest_sha256=_require_sha256(
                "dataset manifest hash", dataset_manifest_sha256
            ),
            lineage_registry_id=_require_sha256("lineage registry ID", lineage_registry_id),
            run_manifest=result.run_manifest,
            checkpoint_tensors=checkpoint_tensors,
            outputs=outputs,
        )
        manifest_bytes = _canonical_json(manifest.to_mapping())
        directory = self.output_root / f"irvs-4-{manifest.training_run_id[:20]}"
        directory.mkdir(parents=True, exist_ok=True)
        if directory.is_symlink() or not directory.is_dir():
            raise InterviewTrainingArtifactError(
                "IRVS-4 artifact directory must be a real directory"
            )
        unexpected = {path.name for path in directory.iterdir()} - _EXPECTED_NAMES
        if unexpected:
            raise InterviewTrainingArtifactError(
                f"Unexpected files in immutable IRVS-4 directory: {sorted(unexpected)}"
            )
        existing_names = {path.name for path in directory.iterdir()}
        if existing_names == _EXPECTED_NAMES:
            existing_manifest_bytes = (directory / _MANIFEST_NAME).read_bytes()
            existing = InterviewTrainingArtifactReader(self.output_root).read(
                expected_training_run_id=manifest.training_run_id,
                expected_manifest_sha256=_sha256(existing_manifest_bytes),
            )
            same_run = (
                existing.config == config
                and existing.history == result.history
                and existing.checkpoint_bytes == result.checkpoint_bytes
                and existing.manifest.plan_id == manifest.plan_id
                and existing.manifest.dataset_build_id == manifest.dataset_build_id
                and existing.manifest.dataset_manifest_sha256 == manifest.dataset_manifest_sha256
                and existing.manifest.lineage_registry_id == manifest.lineage_registry_id
                and existing.manifest.run_manifest.deterministic_mapping()
                == result.run_manifest.deterministic_mapping()
            )
            if not same_run:
                raise InterviewTrainingArtifactError(
                    "Existing immutable IRVS-4 artifact differs from this logical run"
                )
            return PersistedInterviewTraining(
                training_run_id=manifest.training_run_id,
                directory=directory,
                manifest_sha256=_sha256(existing_manifest_bytes),
                manifest_byte_count=len(existing_manifest_bytes),
            )
        for name in _PAYLOAD_NAMES:
            self._put_exact(directory / name, payloads[name])
        self._put_exact(directory / _MANIFEST_NAME, manifest_bytes)
        entries = tuple(directory.iterdir())
        if {path.name for path in entries} != _EXPECTED_NAMES or any(
            path.is_symlink() or not path.is_file() for path in entries
        ):
            raise InterviewTrainingArtifactError(
                "IRVS-4 artifact directory does not contain the exact file set"
            )
        return PersistedInterviewTraining(
            training_run_id=manifest.training_run_id,
            directory=directory,
            manifest_sha256=_sha256(manifest_bytes),
            manifest_byte_count=len(manifest_bytes),
        )


class InterviewTrainingArtifactReader:
    """Restore only an externally anchored, exact, canonical IRVS-4 bundle."""

    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root.expanduser().resolve()

    def read(
        self,
        *,
        expected_training_run_id: str,
        expected_manifest_sha256: str,
    ) -> RestoredInterviewTraining:
        run_id = _require_sha256("expected training run ID", expected_training_run_id)
        manifest_sha256 = _require_sha256(
            "expected training manifest hash", expected_manifest_sha256
        )
        directory = self.output_root / f"irvs-4-{run_id[:20]}"
        if directory.is_symlink() or not directory.is_dir():
            raise InterviewTrainingArtifactError(
                "IRVS-4 artifact directory is missing or is a symlink"
            )
        entries = tuple(directory.iterdir())
        if {path.name for path in entries} != _EXPECTED_NAMES or any(
            path.is_symlink() or not path.is_file() for path in entries
        ):
            raise InterviewTrainingArtifactError(
                "IRVS-4 artifact directory does not contain the exact file set"
            )
        manifest_bytes = (directory / _MANIFEST_NAME).read_bytes()
        if _sha256(manifest_bytes) != manifest_sha256:
            raise InterviewTrainingArtifactError("IRVS-4 training manifest hash differs")
        manifest_value = _read_canonical_json(manifest_bytes, _MANIFEST_NAME)
        manifest = InterviewTrainingManifest.from_mapping(manifest_value)
        if manifest.training_run_id != run_id:
            raise InterviewTrainingArtifactError("IRVS-4 training run ID differs")
        payloads = {name: (directory / name).read_bytes() for name in _PAYLOAD_NAMES}
        outputs = {output.name: output for output in manifest.outputs}
        for name, content in payloads.items():
            output = outputs[name]
            if len(content) != output.byte_count or _sha256(content) != output.sha256:
                raise InterviewTrainingArtifactError(
                    f"IRVS-4 payload hash or byte count differs: {name}"
                )
        config_value = _read_canonical_json(payloads[_CONFIG_NAME], _CONFIG_NAME)
        config = _config_from_mapping(config_value)
        history_value = _read_canonical_json(payloads[_HISTORY_NAME], _HISTORY_NAME)
        history = _history_from_value(history_value)
        checkpoint_tensors = _checkpoint_tensors(payloads[_CHECKPOINT_NAME])
        if checkpoint_tensors != manifest.checkpoint_tensors:
            raise InterviewTrainingArtifactError(
                "IRVS-4 checkpoint tensors differ from their manifest"
            )
        run = manifest.run_manifest
        restored_result = CachedTrainingResult(
            best_epoch=run.best_epoch,
            best_validation_nll=run.best_validation_nll,
            history=history,
            checkpoint_sha256=run.checkpoint_sha256,
            checkpoint_bytes=payloads[_CHECKPOINT_NAME],
            run_manifest=run,
        )
        _validate_result(
            config,
            restored_result,
            config_bytes=payloads[_CONFIG_NAME],
            history_bytes=payloads[_HISTORY_NAME],
            checkpoint_tensors=checkpoint_tensors,
        )
        return RestoredInterviewTraining(
            directory=directory,
            checkpoint_bytes=payloads[_CHECKPOINT_NAME],
            config=config,
            history=history,
            manifest=manifest,
        )
