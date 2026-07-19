"""Deterministic selected-run and checkpoint provenance contracts."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field

from .contracts import ComponentRevision, ModelContractError, PretrainedWeightRevision


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
    ).encode("utf-8")


def _require_sha256(name: str, value: str) -> None:
    if not _SHA256.fullmatch(value):
        raise ModelContractError(f"{name} must be a full SHA-256")


@dataclass(frozen=True, slots=True)
class SelectedExperimentManifest:
    """Everything fixed by chronological validation before sealed-test access."""

    source_lock_ids: tuple[str, ...]
    dataset_build_ids: tuple[str, ...]
    walk_forward_plan_id: str
    selection_id: str
    selected_candidate_id: str
    main_model_code_sha256: str
    component_revisions: tuple[ComponentRevision, ...]
    weight_revisions: tuple[PretrainedWeightRevision, ...]
    training_fold_ids: tuple[str, ...]
    seed: int
    horizons: tuple[int, ...]
    k_max: int
    gate_reporting_threshold: float
    sparsity_coefficient: float
    diversity_coefficient: float
    configuration_json: str
    final_test_accessed_during_selection: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        hash_groups = (
            self.source_lock_ids,
            self.dataset_build_ids,
            (self.walk_forward_plan_id,),
            (self.selection_id,),
            (self.selected_candidate_id,),
            (self.main_model_code_sha256,),
            self.training_fold_ids,
        )
        if any(not group for group in hash_groups):
            raise ModelContractError("Experiment provenance hash groups cannot be empty")
        for group in hash_groups:
            for value in group:
                _require_sha256("Experiment provenance value", value)
        if len(set(self.source_lock_ids)) != len(self.source_lock_ids):
            raise ModelContractError("Experiment source locks must be unique")
        if len(set(self.dataset_build_ids)) != len(self.dataset_build_ids):
            raise ModelContractError("Experiment dataset builds must be unique")
        if not self.component_revisions:
            raise ModelContractError("Experiment requires component revisions")
        if self.seed < 0 or self.k_max <= 0:
            raise ModelContractError("Experiment seed/K_max are invalid")
        if (
            tuple(sorted(set(self.horizons))) != self.horizons
            or not self.horizons
            or any(value <= 0 for value in self.horizons)
        ):
            raise ModelContractError("Experiment horizons must be sorted unique positives")
        values = (
            self.gate_reporting_threshold,
            self.sparsity_coefficient,
            self.diversity_coefficient,
        )
        if any(not math.isfinite(value) for value in values):
            raise ModelContractError("Experiment gate values must be finite")
        if not 0 < self.gate_reporting_threshold < 1:
            raise ModelContractError("Gate reporting threshold must lie in (0, 1)")
        if self.sparsity_coefficient < 0 or self.diversity_coefficient < 0:
            raise ModelContractError("Experiment regularization cannot be negative")
        try:
            parsed = json.loads(self.configuration_json)
        except json.JSONDecodeError as error:
            raise ModelContractError("Experiment configuration JSON is invalid") from error
        if not isinstance(parsed, dict):
            raise ModelContractError("Experiment configuration must be a JSON object")
        if json.dumps(parsed, sort_keys=True, separators=(",", ":")) != self.configuration_json:
            raise ModelContractError("Experiment configuration JSON must be canonical")

    def to_mapping(self) -> dict[str, object]:
        return {
            "source_lock_ids": list(self.source_lock_ids),
            "dataset_build_ids": list(self.dataset_build_ids),
            "walk_forward_plan_id": self.walk_forward_plan_id,
            "selection_id": self.selection_id,
            "selected_candidate_id": self.selected_candidate_id,
            "main_model_code_sha256": self.main_model_code_sha256,
            "component_revisions": [asdict(value) for value in self.component_revisions],
            "weight_revisions": [asdict(value) for value in self.weight_revisions],
            "training_fold_ids": list(self.training_fold_ids),
            "seed": self.seed,
            "horizons": list(self.horizons),
            "k_max": self.k_max,
            "gate_reporting_threshold": self.gate_reporting_threshold,
            "sparsity_coefficient": self.sparsity_coefficient,
            "diversity_coefficient": self.diversity_coefficient,
            "configuration": json.loads(self.configuration_json),
            "selection_partition": "validation",
            "final_test_accessed_during_selection": False,
        }

    @property
    def model_run_id(self) -> str:
        return hashlib.sha256(_canonical_json(self.to_mapping())).hexdigest()


@dataclass(frozen=True, slots=True)
class CheckpointManifest:
    model_run_id: str
    checkpoint_sha256: str
    tensor_manifest_sha256: str
    checkpoint_byte_count: int
    best_epoch: int
    best_validation_nll: float
    framework_versions: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        _require_sha256("model_run_id", self.model_run_id)
        _require_sha256("checkpoint_sha256", self.checkpoint_sha256)
        _require_sha256("tensor_manifest_sha256", self.tensor_manifest_sha256)
        if self.checkpoint_byte_count <= 0 or self.best_epoch < 0:
            raise ModelContractError("Checkpoint byte count/epoch are invalid")
        if not math.isfinite(self.best_validation_nll):
            raise ModelContractError("Checkpoint validation NLL must be finite")
        names = [name for name, _ in self.framework_versions]
        if not names or names != sorted(set(names)):
            raise ModelContractError("Framework versions must be sorted and unique")
        if any(not name.strip() or not version.strip() for name, version in self.framework_versions):
            raise ModelContractError("Framework version fields cannot be blank")

    @classmethod
    def from_checkpoint(
        cls,
        experiment: SelectedExperimentManifest,
        checkpoint_bytes: bytes,
        *,
        best_epoch: int,
        best_validation_nll: float,
        framework_versions: tuple[tuple[str, str], ...],
    ) -> CheckpointManifest:
        if not checkpoint_bytes:
            raise ModelContractError("Checkpoint bytes cannot be empty")
        try:
            from safetensors import SafetensorError
            from safetensors.torch import load as load_safetensors
        except ImportError as error:  # pragma: no cover - model extra is required here
            raise ModelContractError(
                "The model extra is required to validate a safetensors checkpoint"
            ) from error
        try:
            tensors = load_safetensors(checkpoint_bytes)
        except (SafetensorError, ValueError, RuntimeError) as error:
            raise ModelContractError("Checkpoint bytes are not valid safetensors") from error
        if not tensors or any(not name.strip() for name in tensors):
            raise ModelContractError("Checkpoint safetensors must contain named tensors")
        tensor_manifest = [
            {
                "name": name,
                "dtype": str(tensor.dtype),
                "shape": list(tensor.shape),
                "numel": tensor.numel(),
            }
            for name, tensor in sorted(tensors.items())
        ]
        return cls(
            model_run_id=experiment.model_run_id,
            checkpoint_sha256=hashlib.sha256(checkpoint_bytes).hexdigest(),
            tensor_manifest_sha256=hashlib.sha256(
                _canonical_json(tensor_manifest)
            ).hexdigest(),
            checkpoint_byte_count=len(checkpoint_bytes),
            best_epoch=best_epoch,
            best_validation_nll=best_validation_nll,
            framework_versions=framework_versions,
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "model_run_id": self.model_run_id,
            "checkpoint_sha256": self.checkpoint_sha256,
            "tensor_manifest_sha256": self.tensor_manifest_sha256,
            "checkpoint_byte_count": self.checkpoint_byte_count,
            "best_epoch": self.best_epoch,
            "best_validation_nll": self.best_validation_nll,
            "framework_versions": [list(value) for value in self.framework_versions],
        }
