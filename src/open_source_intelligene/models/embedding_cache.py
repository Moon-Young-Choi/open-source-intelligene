"""Immutable frozen-encoder embeddings for the interview research slice.

The cache deliberately contains no labels, document text, or market rows.  It
binds point-in-time inputs by their dataset/observation identities and stores
only detached encoder tensors plus enough hashes to reproduce the encoder
boundary locally.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable, Mapping

import numpy as np
import torch
from safetensors import SafetensorError
from safetensors.torch import load as load_safetensors
from safetensors.torch import save as save_safetensors
from torch import Tensor, nn

from .contracts import (
    ComponentRevision,
    DocumentModelInput,
    EncoderState,
    MarketModelInput,
    ModelContractError,
    PretrainedWeightRevision,
)
from .kobigbird_adapter import KoBigBirdAdapterConfig, KoBigBirdDocumentEncoder
from .ibm_patchtst_adapter import (
    IBMGranitePatchTSTAdapterConfig,
    IBMGranitePatchTSTMarketEncoder,
)
from .patchtst_adapter import PatchTSTAdapterConfig, PatchTSTMarketEncoder
from .revisions import (
    IBM_PATCHTST_REVISION,
    IBM_PATCHTST_WEIGHT_POLICY_V1,
    IBM_PATCHTST_WEIGHTS,
    KOBIGBIRD_REVISION,
    KOBIGBIRD_WEIGHTS,
    PATCHTST_REVISION,
)


EMBEDDING_CACHE_SCHEMA_VERSION = 1
KOBIGBIRD_WEIGHT_POLICY_V1 = "pinned-pretrained-safetensors-local-only/v1"
PATCHTST_WEIGHT_POLICY_V1 = "deterministic-random-frozen/v1"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_REVISION = re.compile(r"^[0-9a-f]{40,64}$")
_KOBIGBIRD_REQUIRED_FILES = (
    "config.json",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
)
_IBM_PATCHTST_REQUIRED_FILES = (
    "README.md",
    "config.json",
    "generation_config.json",
    "model.safetensors",
)
_CACHE_TENSOR_NAMES = (
    "document_states",
    "document_valid_mask",
    "market_states",
    "market_valid_mask",
)


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
    ).encode("utf-8")


def _canonical_configuration(value: Mapping[str, object]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _require_sha256(name: str, value: str) -> None:
    if not _SHA256.fullmatch(value):
        raise ModelContractError(f"{name} must be a full SHA-256")


def _require_mapping_keys(
    name: str,
    mapping: Mapping[str, object],
    expected: set[str],
) -> None:
    if set(mapping) != expected:
        raise ModelContractError(f"{name} fields differ from schema v1")


def _safe_relative_path(value: str) -> str:
    if not value or "\\" in value:
        raise ModelContractError("Artifact paths must be non-empty POSIX paths")
    path = PurePosixPath(value)
    windows_path = PureWindowsPath(value)
    if (
        path.is_absolute()
        or windows_path.is_absolute()
        or bool(windows_path.drive)
        or ":" in value
        or any(part in ("", ".", "..") for part in path.parts)
        or any(PureWindowsPath(part).is_reserved() for part in path.parts)
    ):
        raise ModelContractError("Artifact paths must remain inside the cache directory")
    return path.as_posix()


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class FileIdentity:
    """Exact bytes for one local input or cache-owned artifact."""

    relative_path: str
    sha256: str
    byte_count: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "relative_path", _safe_relative_path(self.relative_path))
        _require_sha256("file sha256", self.sha256)
        if self.byte_count <= 0:
            raise ModelContractError("Artifact files cannot be empty")

    @classmethod
    def from_path(cls, path: Path, *, relative_path: str) -> FileIdentity:
        try:
            resolved = path.resolve(strict=True)
            byte_count = resolved.stat().st_size
            sha256 = _sha256_file(resolved)
        except OSError as error:
            raise ModelContractError("Encoder identity input is unreadable") from error
        if not resolved.is_file():
            raise ModelContractError("Encoder identity input must be a regular file")
        return cls(
            relative_path=relative_path,
            sha256=sha256,
            byte_count=byte_count,
        )

    @classmethod
    def from_bytes(cls, content: bytes, *, relative_path: str) -> FileIdentity:
        if not content:
            raise ModelContractError("Artifact files cannot be empty")
        return cls(
            relative_path=relative_path,
            sha256=_sha256_bytes(content),
            byte_count=len(content),
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "relative_path": self.relative_path,
            "sha256": self.sha256,
            "byte_count": self.byte_count,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> FileIdentity:
        _require_mapping_keys(
            "File identity",
            value,
            {"relative_path", "sha256", "byte_count"},
        )
        return cls(
            relative_path=str(value["relative_path"]),
            sha256=str(value["sha256"]),
            byte_count=int(value["byte_count"]),
        )


def _component_mapping(value: ComponentRevision) -> dict[str, object]:
    return {
        "component": value.component,
        "repository": value.repository,
        "source_revision": value.source_revision,
        "license_id": value.license_id,
        "adapter_contract_version": value.adapter_contract_version,
    }


def _component_from_mapping(value: Mapping[str, object]) -> ComponentRevision:
    _require_mapping_keys(
        "Component revision",
        value,
        {
            "component",
            "repository",
            "source_revision",
            "license_id",
            "adapter_contract_version",
        },
    )
    return ComponentRevision(
        component=str(value["component"]),
        repository=str(value["repository"]),
        source_revision=str(value["source_revision"]),
        license_id=str(value["license_id"]),
        adapter_contract_version=int(value["adapter_contract_version"]),
    )


@dataclass(frozen=True, slots=True)
class FrozenEncoderIdentity:
    """Source, weight origin, exact state, and configuration for one encoder."""

    component_revision: ComponentRevision
    weight_policy: str
    configuration_json: str
    model_id: str | None
    weight_revision: str | None
    initialization_seed: int | None
    state_sha256: str
    tensor_manifest_sha256: str
    files: tuple[FileIdentity, ...]

    def __post_init__(self) -> None:
        if self.weight_policy not in (
            KOBIGBIRD_WEIGHT_POLICY_V1,
            PATCHTST_WEIGHT_POLICY_V1,
            IBM_PATCHTST_WEIGHT_POLICY_V1,
        ):
            raise ModelContractError("Unsupported frozen encoder weight policy")
        try:
            parsed = json.loads(self.configuration_json)
        except json.JSONDecodeError as error:
            raise ModelContractError("Encoder configuration JSON is invalid") from error
        if not isinstance(parsed, dict) or _canonical_configuration(parsed) != self.configuration_json:
            raise ModelContractError("Encoder configuration JSON must be a canonical object")
        _require_sha256("encoder state sha256", self.state_sha256)
        _require_sha256("encoder tensor manifest sha256", self.tensor_manifest_sha256)
        paths = [value.relative_path for value in self.files]
        if not paths or paths != sorted(set(paths)):
            raise ModelContractError("Encoder files must be non-empty, sorted, and unique")
        if self.weight_policy == KOBIGBIRD_WEIGHT_POLICY_V1:
            if self.model_id is None or not self.model_id.strip():
                raise ModelContractError("KoBigBird requires a pretrained model ID")
            if self.weight_revision is None or not _REVISION.fullmatch(self.weight_revision):
                raise ModelContractError("KoBigBird requires an immutable weight revision")
            if self.initialization_seed is not None:
                raise ModelContractError("Pretrained KoBigBird cannot have a random init seed")
            if "model.safetensors" not in paths or any(path.endswith(".bin") for path in paths):
                raise ModelContractError("KoBigBird identity must require safetensors only")
            model_file = next(
                value for value in self.files if value.relative_path == "model.safetensors"
            )
            if self.state_sha256 != model_file.sha256:
                raise ModelContractError("KoBigBird state hash differs from model.safetensors")
        elif self.weight_policy == PATCHTST_WEIGHT_POLICY_V1:
            if self.model_id is not None:
                raise ModelContractError("Random PatchTST cannot claim a pretrained model ID")
            if self.weight_revision is not None:
                raise ModelContractError("Random PatchTST cannot claim a pretrained revision")
            if self.initialization_seed is None or self.initialization_seed < 0:
                raise ModelContractError("Random PatchTST requires a non-negative init seed")
            if paths != ["s/patchtst.safetensors"]:
                raise ModelContractError("PatchTST initialization must be one local safetensors")
            if self.state_sha256 != self.files[0].sha256:
                raise ModelContractError("PatchTST state hash differs from its safetensors")
        else:
            if self.component_revision != IBM_PATCHTST_REVISION:
                raise ModelContractError("IBM PatchTST component revision differs")
            if self.model_id != IBM_PATCHTST_WEIGHTS.model_id:
                raise ModelContractError("IBM PatchTST model ID differs")
            if self.weight_revision != IBM_PATCHTST_WEIGHTS.revision:
                raise ModelContractError("IBM PatchTST weight revision differs")
            if self.initialization_seed is not None:
                raise ModelContractError("Pretrained IBM PatchTST cannot have an init seed")
            if paths != list(_IBM_PATCHTST_REQUIRED_FILES):
                raise ModelContractError("IBM PatchTST identity file manifest differs")
            model_file = next(
                value for value in self.files if value.relative_path == "model.safetensors"
            )
            if self.state_sha256 != model_file.sha256:
                raise ModelContractError("IBM PatchTST state hash differs from safetensors")

    @property
    def identity_id(self) -> str:
        return _sha256_bytes(_canonical_json(self.to_mapping()))

    def to_mapping(self) -> dict[str, object]:
        return {
            "component_revision": _component_mapping(self.component_revision),
            "weight_policy": self.weight_policy,
            "configuration": json.loads(self.configuration_json),
            "model_id": self.model_id,
            "weight_revision": self.weight_revision,
            "initialization_seed": self.initialization_seed,
            "state_sha256": self.state_sha256,
            "tensor_manifest_sha256": self.tensor_manifest_sha256,
            "files": [value.to_mapping() for value in self.files],
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> FrozenEncoderIdentity:
        _require_mapping_keys(
            "Frozen encoder identity",
            value,
            {
                "component_revision",
                "weight_policy",
                "configuration",
                "model_id",
                "weight_revision",
                "initialization_seed",
                "state_sha256",
                "tensor_manifest_sha256",
                "files",
            },
        )
        component = value["component_revision"]
        configuration = value["configuration"]
        files = value["files"]
        if not isinstance(component, Mapping) or not isinstance(configuration, Mapping):
            raise ModelContractError("Encoder identity objects are malformed")
        if not isinstance(files, list) or any(not isinstance(item, Mapping) for item in files):
            raise ModelContractError("Encoder identity file list is malformed")
        seed_value = value["initialization_seed"]
        model_id_value = value["model_id"]
        revision_value = value["weight_revision"]
        return cls(
            component_revision=_component_from_mapping(component),
            weight_policy=str(value["weight_policy"]),
            configuration_json=_canonical_configuration(configuration),
            model_id=None if model_id_value is None else str(model_id_value),
            weight_revision=None if revision_value is None else str(revision_value),
            initialization_seed=None if seed_value is None else int(seed_value),
            state_sha256=str(value["state_sha256"]),
            tensor_manifest_sha256=str(value["tensor_manifest_sha256"]),
            files=tuple(FileIdentity.from_mapping(item) for item in files),
        )


def _tensor_manifest(tensors: Mapping[str, Tensor]) -> tuple[list[dict[str, object]], str]:
    if not tensors:
        raise ModelContractError("Safetensors artifact must contain named tensors")
    manifest = [
        {
            "name": name,
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
            "numel": tensor.numel(),
        }
        for name, tensor in sorted(tensors.items())
    ]
    return manifest, _sha256_bytes(_canonical_json(manifest))


def _load_safetensors(content: bytes) -> dict[str, Tensor]:
    try:
        tensors = load_safetensors(content)
    except (SafetensorError, ValueError, RuntimeError) as error:
        raise ModelContractError("Artifact bytes are not valid safetensors") from error
    if not tensors or any(not name.strip() for name in tensors):
        raise ModelContractError("Safetensors artifact must contain named tensors")
    return tensors


def _state_bytes(module: nn.Module) -> bytes:
    tensors = {
        name: tensor.detach().cpu().contiguous().clone()
        for name, tensor in sorted(module.state_dict().items())
    }
    return save_safetensors(tensors)


@dataclass(frozen=True, slots=True)
class LocalSupportArtifact:
    identity: FileIdentity
    content: bytes

    def __post_init__(self) -> None:
        if FileIdentity.from_bytes(
            self.content,
            relative_path=self.identity.relative_path,
        ) != self.identity:
            raise ModelContractError("Local encoder support bytes differ from their identity")


@dataclass(frozen=True, slots=True)
class FrozenEncoderRuntime:
    """A frozen module plus cache-owned local state needed to reproduce it."""

    encoder: nn.Module
    identity: FrozenEncoderIdentity
    support_artifacts: tuple[LocalSupportArtifact, ...] = ()

    def __post_init__(self) -> None:
        if self.encoder.training:
            raise ModelContractError("Frozen encoder runtime must be in eval mode")
        if any(parameter.requires_grad for parameter in self.encoder.parameters()):
            raise ModelContractError("Frozen encoder runtime cannot expose trainable parameters")
        paths = [artifact.identity.relative_path for artifact in self.support_artifacts]
        if paths != sorted(set(paths)):
            raise ModelContractError("Encoder support artifacts must be sorted and unique")
        identities = tuple(artifact.identity for artifact in self.support_artifacts)
        if self.identity.weight_policy == PATCHTST_WEIGHT_POLICY_V1:
            if identities != self.identity.files:
                raise ModelContractError("PatchTST runtime must carry its exact init state")
        elif identities:
            raise ModelContractError("Pretrained encoder files remain external to the cache")


def _freeze(module: nn.Module) -> None:
    module.requires_grad_(False)
    module.eval()
    if module.training or any(parameter.requires_grad for parameter in module.parameters()):
        raise ModelContractError("Encoder could not be frozen")


def build_deterministic_patchtst_runtime(
    repo_root: Path,
    *,
    config: PatchTSTAdapterConfig,
    seed: int,
) -> FrozenEncoderRuntime:
    """Create the honest IRVS PatchTST policy: fixed random features, not pretrained."""

    if seed < 0:
        raise ModelContractError("PatchTST initialization seed cannot be negative")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    encoder = PatchTSTMarketEncoder.from_adjacent_fork(repo_root, config=config)
    _freeze(encoder)
    state_bytes = _state_bytes(encoder)
    _, tensor_manifest_sha256 = _tensor_manifest(_load_safetensors(state_bytes))
    state_file = FileIdentity.from_bytes(
        state_bytes,
        relative_path="s/patchtst.safetensors",
    )
    identity = FrozenEncoderIdentity(
        component_revision=PATCHTST_REVISION,
        weight_policy=PATCHTST_WEIGHT_POLICY_V1,
        configuration_json=_canonical_configuration(asdict(config)),
        model_id=None,
        weight_revision=None,
        initialization_seed=seed,
        state_sha256=state_file.sha256,
        tensor_manifest_sha256=tensor_manifest_sha256,
        files=(state_file,),
    )
    return FrozenEncoderRuntime(
        encoder=encoder,
        identity=identity,
        support_artifacts=(LocalSupportArtifact(state_file, state_bytes),),
    )


def build_ibm_patchtst_local_identity(
    snapshot_root: Path,
    *,
    config: IBMGranitePatchTSTAdapterConfig = IBMGranitePatchTSTAdapterConfig(),
) -> FrozenEncoderIdentity:
    """Hash the exact external IBM snapshot without copying it into the cache."""

    try:
        root = snapshot_root.expanduser().resolve(strict=True)
    except OSError as error:
        raise ModelContractError("IBM PatchTST local snapshot is absent") from error
    if not root.is_dir() or root.is_symlink():
        raise ModelContractError("IBM PatchTST snapshot must be a real directory")
    files = tuple(
        FileIdentity.from_path(root / name, relative_path=name)
        for name in _IBM_PATCHTST_REQUIRED_FILES
    )
    model_file = root / "model.safetensors"
    tensors = _load_safetensors(model_file.read_bytes())
    if len(tensors) != 72:
        raise ModelContractError("IBM PatchTST checkpoint tensor count differs")
    _, tensor_manifest_sha256 = _tensor_manifest(tensors)
    state_file = next(item for item in files if item.relative_path == "model.safetensors")
    return FrozenEncoderIdentity(
        component_revision=IBM_PATCHTST_REVISION,
        weight_policy=IBM_PATCHTST_WEIGHT_POLICY_V1,
        configuration_json=_canonical_configuration(asdict(config)),
        model_id=IBM_PATCHTST_WEIGHTS.model_id,
        weight_revision=IBM_PATCHTST_WEIGHTS.revision,
        initialization_seed=None,
        state_sha256=state_file.sha256,
        tensor_manifest_sha256=tensor_manifest_sha256,
        files=files,
    )


def load_local_ibm_patchtst_runtime(
    snapshot_root: Path,
    *,
    config: IBMGranitePatchTSTAdapterConfig = IBMGranitePatchTSTAdapterConfig(),
) -> FrozenEncoderRuntime:
    identity = build_ibm_patchtst_local_identity(snapshot_root, config=config)
    encoder = IBMGranitePatchTSTMarketEncoder.from_local_snapshot(
        snapshot_root,
        config=config,
    )
    _freeze(encoder)
    return FrozenEncoderRuntime(encoder=encoder, identity=identity)


def build_kobigbird_local_identity(
    snapshot_root: Path,
    *,
    config: KoBigBirdAdapterConfig = KoBigBirdAdapterConfig(),
    weights: PretrainedWeightRevision = KOBIGBIRD_WEIGHTS,
) -> FrozenEncoderIdentity:
    """Hash every local file required by the pinned safetensors runtime."""

    try:
        root = snapshot_root.resolve(strict=True)
    except OSError as error:
        raise ModelContractError("KoBigBird local snapshot is absent") from error
    files = tuple(
        FileIdentity.from_path(root / name, relative_path=name)
        for name in _KOBIGBIRD_REQUIRED_FILES
    )
    model_file = root / "model.safetensors"
    model_tensors = _load_safetensors(model_file.read_bytes())
    _, tensor_manifest_sha256 = _tensor_manifest(model_tensors)
    try:
        model_config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ModelContractError("KoBigBird config.json is invalid") from error
    if not isinstance(model_config, dict) or model_config.get("model_type") != "big_bird":
        raise ModelContractError("KoBigBird snapshot has an unexpected model type")
    position_limit = model_config.get("max_position_embeddings")
    if not isinstance(position_limit, int) or position_limit < config.chunk_length:
        raise ModelContractError("KoBigBird snapshot cannot satisfy the chunk length")
    return FrozenEncoderIdentity(
        component_revision=KOBIGBIRD_REVISION,
        weight_policy=KOBIGBIRD_WEIGHT_POLICY_V1,
        configuration_json=_canonical_configuration(asdict(config)),
        model_id=weights.model_id,
        weight_revision=weights.revision,
        initialization_seed=None,
        state_sha256=next(
            value.sha256 for value in files if value.relative_path == "model.safetensors"
        ),
        tensor_manifest_sha256=tensor_manifest_sha256,
        files=files,
    )


def load_local_kobigbird_runtime(
    snapshot_root: Path,
    *,
    config: KoBigBirdAdapterConfig = KoBigBirdAdapterConfig(),
    weights: PretrainedWeightRevision = KOBIGBIRD_WEIGHTS,
    expected_identity: FrozenEncoderIdentity | None = None,
) -> FrozenEncoderRuntime:
    """Load only a pre-hashed local safetensors snapshot; never access the network."""

    identity = build_kobigbird_local_identity(snapshot_root, config=config, weights=weights)
    if expected_identity is not None and identity != expected_identity:
        raise ModelContractError("Local KoBigBird files differ from the expected identity")
    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError as error:  # pragma: no cover - model extra required for IRVS
        raise ModelContractError("Install the model extra before loading KoBigBird") from error
    root = snapshot_root.resolve(strict=True)
    tokenizer = AutoTokenizer.from_pretrained(
        str(root),
        local_files_only=True,
        use_fast=False,
    )
    model = AutoModel.from_pretrained(
        str(root),
        local_files_only=True,
        use_safetensors=True,
    )
    encoder = KoBigBirdDocumentEncoder(
        tokenizer=tokenizer,
        model=model,
        weights=weights,
        config=config,
    )
    _freeze(encoder)
    return FrozenEncoderRuntime(encoder=encoder, identity=identity)


@dataclass(frozen=True, slots=True)
class EmbeddingCacheBuildSpec:
    plan_id: str
    dataset_build_id: str
    dataset_manifest_sha256: str
    fixed_split_id: str
    correction_registry_id: str
    executable_code_sha256: str
    observation_ids: tuple[str, ...]
    document_encoder: FrozenEncoderIdentity
    market_encoder: FrozenEncoderIdentity
    maximum_tensor_bytes_per_observation: int
    encoder_amendment_id: str | None = None
    schema_version: int = EMBEDDING_CACHE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != EMBEDDING_CACHE_SCHEMA_VERSION:
            raise ModelContractError("Unsupported embedding cache schema")
        _require_sha256("plan id", self.plan_id)
        _require_sha256("dataset build id", self.dataset_build_id)
        _require_sha256("dataset manifest sha256", self.dataset_manifest_sha256)
        _require_sha256("fixed split id", self.fixed_split_id)
        _require_sha256("correction registry id", self.correction_registry_id)
        _require_sha256("executable code sha256", self.executable_code_sha256)
        if (
            not self.observation_ids
            or self.observation_ids != tuple(sorted(set(self.observation_ids)))
        ):
            raise ModelContractError("Cache observation IDs must be sorted and unique")
        for observation_id in self.observation_ids:
            _require_sha256("observation id", observation_id)
        if self.maximum_tensor_bytes_per_observation <= 0:
            raise ModelContractError("Cache tensor-byte budget must be positive")
        if self.document_encoder.weight_policy != KOBIGBIRD_WEIGHT_POLICY_V1:
            raise ModelContractError("Document cache encoder must use pinned KoBigBird")
        if self.market_encoder.weight_policy not in {
            PATCHTST_WEIGHT_POLICY_V1,
            IBM_PATCHTST_WEIGHT_POLICY_V1,
        }:
            raise ModelContractError("Market cache encoder uses an unsupported policy")
        if self.market_encoder.weight_policy == IBM_PATCHTST_WEIGHT_POLICY_V1:
            if self.encoder_amendment_id is None:
                raise ModelContractError("IBM cache requires an encoder amendment ID")
            _require_sha256("encoder amendment id", self.encoder_amendment_id)
        elif self.encoder_amendment_id is not None:
            raise ModelContractError("Random PatchTST cache cannot claim an amendment")

    @property
    def spec_id(self) -> str:
        return _sha256_bytes(_canonical_json(self.to_mapping()))

    def to_mapping(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "plan_id": self.plan_id,
            "dataset_build_id": self.dataset_build_id,
            "dataset_manifest_sha256": self.dataset_manifest_sha256,
            "fixed_split_id": self.fixed_split_id,
            "correction_registry_id": self.correction_registry_id,
            "executable_code_sha256": self.executable_code_sha256,
            "observation_ids": list(self.observation_ids),
            "document_encoder": self.document_encoder.to_mapping(),
            "market_encoder": self.market_encoder.to_mapping(),
            "maximum_tensor_bytes_per_observation": (
                self.maximum_tensor_bytes_per_observation
            ),
            "encoder_amendment_id": self.encoder_amendment_id,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> EmbeddingCacheBuildSpec:
        _require_mapping_keys(
            "Embedding cache spec",
            value,
            {
                "schema_version",
                "plan_id",
                "dataset_build_id",
                "dataset_manifest_sha256",
                "fixed_split_id",
                "correction_registry_id",
                "executable_code_sha256",
                "observation_ids",
                "document_encoder",
                "market_encoder",
                "maximum_tensor_bytes_per_observation",
                "encoder_amendment_id",
            },
        )
        observation_ids = value["observation_ids"]
        document = value["document_encoder"]
        market = value["market_encoder"]
        if not isinstance(observation_ids, list):
            raise ModelContractError("Cache observation ID list is malformed")
        if not isinstance(document, Mapping) or not isinstance(market, Mapping):
            raise ModelContractError("Cache encoder identities are malformed")
        return cls(
            schema_version=int(value["schema_version"]),
            plan_id=str(value["plan_id"]),
            dataset_build_id=str(value["dataset_build_id"]),
            dataset_manifest_sha256=str(value["dataset_manifest_sha256"]),
            fixed_split_id=str(value["fixed_split_id"]),
            correction_registry_id=str(value["correction_registry_id"]),
            executable_code_sha256=str(value["executable_code_sha256"]),
            observation_ids=tuple(str(item) for item in observation_ids),
            document_encoder=FrozenEncoderIdentity.from_mapping(document),
            market_encoder=FrozenEncoderIdentity.from_mapping(market),
            maximum_tensor_bytes_per_observation=int(
                value["maximum_tensor_bytes_per_observation"]
            ),
            encoder_amendment_id=(
                None
                if value["encoder_amendment_id"] is None
                else str(value["encoder_amendment_id"])
            ),
        )


@dataclass(frozen=True, slots=True)
class EmbeddingCacheInput:
    observation_id: str
    document: DocumentModelInput
    market: MarketModelInput

    def __post_init__(self) -> None:
        _require_sha256("observation id", self.observation_id)


@dataclass(frozen=True, slots=True)
class EmbeddingCacheEntry:
    observation_id: str
    tensor_file: FileIdentity
    document_input_sha256: str
    document_plan_sha256: str
    market_input_sha256: str
    document_shape: tuple[int, int]
    market_shape: tuple[int, int]
    tensor_byte_count: int

    def __post_init__(self) -> None:
        _require_sha256("observation id", self.observation_id)
        _require_sha256("document input sha256", self.document_input_sha256)
        _require_sha256("document plan sha256", self.document_plan_sha256)
        _require_sha256("market input sha256", self.market_input_sha256)
        if not re.fullmatch(r"t/[0-9]{6}\.safetensors", self.tensor_file.relative_path):
            raise ModelContractError("Cache tensor path differs from schema v1")
        if (
            len(self.document_shape) != 2
            or len(self.market_shape) != 2
            or any(value <= 0 for value in (*self.document_shape, *self.market_shape))
        ):
            raise ModelContractError("Cached encoder states must be positive rank-two tensors")
        if self.tensor_byte_count <= 0:
            raise ModelContractError("Cached tensor byte count must be positive")

    def to_mapping(self) -> dict[str, object]:
        return {
            "observation_id": self.observation_id,
            "tensor_file": self.tensor_file.to_mapping(),
            "document_input_sha256": self.document_input_sha256,
            "document_plan_sha256": self.document_plan_sha256,
            "market_input_sha256": self.market_input_sha256,
            "document_shape": list(self.document_shape),
            "market_shape": list(self.market_shape),
            "tensor_byte_count": self.tensor_byte_count,
            "state_dtype": "float32",
            "mask_dtype": "bool",
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> EmbeddingCacheEntry:
        _require_mapping_keys(
            "Embedding cache entry",
            value,
            {
                "observation_id",
                "tensor_file",
                "document_input_sha256",
                "document_plan_sha256",
                "market_input_sha256",
                "document_shape",
                "market_shape",
                "tensor_byte_count",
                "state_dtype",
                "mask_dtype",
            },
        )
        if value["state_dtype"] != "float32" or value["mask_dtype"] != "bool":
            raise ModelContractError("Unsupported embedding cache tensor dtype")
        tensor_file = value["tensor_file"]
        document_shape = value["document_shape"]
        market_shape = value["market_shape"]
        if not isinstance(tensor_file, Mapping):
            raise ModelContractError("Cache tensor file identity is malformed")
        if not isinstance(document_shape, list) or not isinstance(market_shape, list):
            raise ModelContractError("Cache tensor shapes are malformed")
        return cls(
            observation_id=str(value["observation_id"]),
            tensor_file=FileIdentity.from_mapping(tensor_file),
            document_input_sha256=str(value["document_input_sha256"]),
            document_plan_sha256=str(value["document_plan_sha256"]),
            market_input_sha256=str(value["market_input_sha256"]),
            document_shape=tuple(int(item) for item in document_shape),
            market_shape=tuple(int(item) for item in market_shape),
            tensor_byte_count=int(value["tensor_byte_count"]),
        )


@dataclass(frozen=True, slots=True)
class EmbeddingCacheManifest:
    spec: EmbeddingCacheBuildSpec
    entries: tuple[EmbeddingCacheEntry, ...]
    owned_files: tuple[FileIdentity, ...]
    cache_id: str

    def __post_init__(self) -> None:
        observed = tuple(entry.observation_id for entry in self.entries)
        if observed != self.spec.observation_ids:
            raise ModelContractError("Cache entries differ from planned observation support")
        paths = [value.relative_path for value in self.owned_files]
        if paths != sorted(set(paths)):
            raise ModelContractError("Cache-owned files must be sorted and unique")
        _require_sha256("embedding cache id", self.cache_id)
        if self.cache_id != self.computed_cache_id:
            raise ModelContractError("Embedding cache ID differs from manifest content")

    @property
    def computed_cache_id(self) -> str:
        return _sha256_bytes(_canonical_json(self.content_mapping()))

    def content_mapping(self) -> dict[str, object]:
        return {
            "schema_version": EMBEDDING_CACHE_SCHEMA_VERSION,
            "spec_id": self.spec.spec_id,
            "spec": self.spec.to_mapping(),
            "entries": [entry.to_mapping() for entry in self.entries],
            "owned_files": [value.to_mapping() for value in self.owned_files],
        }

    def to_mapping(self) -> dict[str, object]:
        return {**self.content_mapping(), "cache_id": self.cache_id}

    @classmethod
    def create(
        cls,
        spec: EmbeddingCacheBuildSpec,
        entries: tuple[EmbeddingCacheEntry, ...],
        owned_files: tuple[FileIdentity, ...],
    ) -> EmbeddingCacheManifest:
        placeholder = cls.__new__(cls)
        object.__setattr__(placeholder, "spec", spec)
        object.__setattr__(placeholder, "entries", entries)
        object.__setattr__(placeholder, "owned_files", owned_files)
        cache_id = _sha256_bytes(_canonical_json(placeholder.content_mapping()))
        return cls(spec=spec, entries=entries, owned_files=owned_files, cache_id=cache_id)

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> EmbeddingCacheManifest:
        _require_mapping_keys(
            "Embedding cache manifest",
            value,
            {
                "schema_version",
                "spec_id",
                "spec",
                "entries",
                "owned_files",
                "cache_id",
            },
        )
        if int(value["schema_version"]) != EMBEDDING_CACHE_SCHEMA_VERSION:
            raise ModelContractError("Unsupported embedding cache manifest schema")
        spec_value = value["spec"]
        entries_value = value["entries"]
        files_value = value["owned_files"]
        if not isinstance(spec_value, Mapping):
            raise ModelContractError("Embedding cache spec is malformed")
        if not isinstance(entries_value, list) or any(
            not isinstance(item, Mapping) for item in entries_value
        ):
            raise ModelContractError("Embedding cache entries are malformed")
        if not isinstance(files_value, list) or any(
            not isinstance(item, Mapping) for item in files_value
        ):
            raise ModelContractError("Embedding cache file list is malformed")
        spec = EmbeddingCacheBuildSpec.from_mapping(spec_value)
        if value["spec_id"] != spec.spec_id:
            raise ModelContractError("Embedding cache spec ID differs from the spec")
        return cls(
            spec=spec,
            entries=tuple(EmbeddingCacheEntry.from_mapping(item) for item in entries_value),
            owned_files=tuple(FileIdentity.from_mapping(item) for item in files_value),
            cache_id=str(value["cache_id"]),
        )


@dataclass(frozen=True, slots=True)
class EmbeddingCacheArtifact:
    directory: Path
    manifest: EmbeddingCacheManifest


@dataclass(frozen=True, slots=True)
class CachedEmbedding:
    observation_id: str
    embedding_cache_id: str
    document_states: Tensor
    document_valid_mask: Tensor
    market_states: Tensor
    market_valid_mask: Tensor
    document_revision: ComponentRevision
    market_revision: ComponentRevision

    def __post_init__(self) -> None:
        _require_sha256("observation id", self.observation_id)
        _require_sha256("embedding cache id", self.embedding_cache_id)
        pairs = (
            (self.document_states, self.document_valid_mask),
            (self.market_states, self.market_valid_mask),
        )
        for states, mask in pairs:
            if states.ndim != 2 or mask.ndim != 1 or mask.shape[0] != states.shape[0]:
                raise ModelContractError("Cached state and valid mask shapes differ")
            if states.dtype != torch.float32 or mask.dtype != torch.bool:
                raise ModelContractError("Cached state/mask dtypes differ from schema v1")
            if states.device.type != "cpu" or mask.device.type != "cpu":
                raise ModelContractError("Cached embeddings must remain on CPU")
            if states.requires_grad or states.grad_fn is not None:
                raise ModelContractError("Cached embeddings must be detached")
            if not torch.isfinite(states).all():
                raise ModelContractError("Cached embeddings must be finite")
            if not mask.any():
                raise ModelContractError("Cached embeddings require a valid position")


def _document_input_sha256(value: DocumentModelInput) -> str:
    rows = []
    for block in value.blocks:
        row = asdict(block)
        row["kind"] = block.kind.value
        rows.append(row)
    return _sha256_bytes(_canonical_json(rows))


def _market_input_sha256(value: MarketModelInput) -> str:
    rows = [
        {
            "values": [None if item is None else str(item) for item in session.values],
            "observed_mask": list(session.observed_mask),
        }
        for session in value.sessions
    ]
    return _sha256_bytes(
        _canonical_json(
            {
                "channel_names": list(value.channel_names),
                "channel_schema_version": value.channel_schema_version,
                "sessions": rows,
            }
        )
    )


def _encoder_state_tensors(
    state: EncoderState[Any],
    *,
    expected_revision: ComponentRevision,
    state_name: str,
) -> tuple[Tensor, Tensor]:
    if state.revision != expected_revision:
        raise ModelContractError(f"{state_name} encoder revision differs from cache spec")
    if not isinstance(state.states, Tensor) or not isinstance(state.valid_mask, Tensor):
        raise ModelContractError(f"{state_name} encoder did not return torch tensors")
    if state.states.ndim != 3 or tuple(state.valid_mask.shape) != tuple(state.states.shape[:2]):
        raise ModelContractError(f"{state_name} encoder state shape is invalid")
    if state.states.shape[0] != 1:
        raise ModelContractError("Embedding cache writes one observation at a time")
    if state.states.requires_grad or state.states.grad_fn is not None:
        raise ModelContractError("Frozen encoder unexpectedly produced a gradient graph")
    states = state.states[0].detach().to(device="cpu", dtype=torch.float32).contiguous()
    mask = state.valid_mask[0].detach().to(device="cpu", dtype=torch.bool).contiguous()
    if not torch.isfinite(states).all() or not mask.any():
        raise ModelContractError(f"{state_name} encoder state is non-finite or empty")
    return states, mask


def _tensor_byte_count(tensors: Mapping[str, Tensor]) -> int:
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())


def _write_new(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            handle.write(content)
    except FileExistsError as error:
        raise ModelContractError("Embedding cache attempted to overwrite an artifact") from error


def _document_plan_sha256(
    runtime: FrozenEncoderRuntime,
    source: EmbeddingCacheInput,
) -> str:
    plan_method = getattr(runtime.encoder, "plan", None)
    if callable(plan_method):
        plan = plan_method(source.document)
        value = str(getattr(plan, "plan_sha256", ""))
        _require_sha256("document chunk plan sha256", value)
        return value
    return _document_input_sha256(source.document)


def _validate_reuse_inputs(
    artifact: EmbeddingCacheArtifact,
    inputs: tuple[EmbeddingCacheInput, ...],
    *,
    document_runtime: FrozenEncoderRuntime,
) -> None:
    by_id = {item.observation_id: item for item in inputs}
    entries = {item.observation_id: item for item in artifact.manifest.entries}
    if tuple(sorted(by_id)) != artifact.manifest.spec.observation_ids:
        raise ModelContractError("Existing cache inputs differ from requested support")
    for observation_id in artifact.manifest.spec.observation_ids:
        source = by_id[observation_id]
        entry = entries[observation_id]
        if (
            entry.document_input_sha256 != _document_input_sha256(source.document)
            or entry.document_plan_sha256
            != _document_plan_sha256(document_runtime, source)
            or entry.market_input_sha256 != _market_input_sha256(source.market)
        ):
            raise ModelContractError("Existing cache input hashes differ from current inputs")


class FrozenEmbeddingCacheWriter:
    """Encode exactly one declared support and publish it atomically."""

    def __init__(
        self,
        output_root: Path,
        *,
        progress: Callable[[dict[str, object]], None] | None = None,
    ) -> None:
        self._output_root = output_root
        self._progress = progress or (lambda _event: None)

    def build(
        self,
        spec: EmbeddingCacheBuildSpec,
        inputs: tuple[EmbeddingCacheInput, ...],
        *,
        document_runtime: FrozenEncoderRuntime,
        market_runtime: FrozenEncoderRuntime,
    ) -> EmbeddingCacheArtifact:
        if document_runtime.identity != spec.document_encoder:
            raise ModelContractError("Document runtime differs from the cache spec")
        if market_runtime.identity != spec.market_encoder:
            raise ModelContractError("Market runtime differs from the cache spec")
        observed_ids = tuple(sorted(item.observation_id for item in inputs))
        if observed_ids != spec.observation_ids or len(set(observed_ids)) != len(observed_ids):
            raise ModelContractError("Embedding inputs differ from planned observation support")
        target = self._output_root / f"ec-{spec.spec_id[:12]}"
        if target.exists():
            if target.is_symlink() or not target.is_dir():
                raise ModelContractError("Embedding cache target must be a real directory")
            artifact = FrozenEmbeddingCacheReader(target).read()
            if artifact.manifest.spec != spec:
                raise ModelContractError("Existing embedding cache differs from requested spec")
            _validate_reuse_inputs(
                artifact,
                inputs,
                document_runtime=document_runtime,
            )
            return artifact
        self._output_root.mkdir(parents=True, exist_ok=True)
        output_root = self._output_root.resolve(strict=True)
        staging = self._output_root / f".ec-{spec.spec_id[:12]}"
        if staging.exists():
            if (
                staging.is_symlink()
                or not staging.is_dir()
                or staging.resolve(strict=True).parent != output_root
            ):
                raise ModelContractError("Incomplete cache staging path is unsafe")
            shutil.rmtree(staging)
            self._progress(
                {
                    "stage": "embedding-cache-restart",
                    "discarded_incomplete_staging": True,
                }
            )
        staging.mkdir()
        support_artifacts = tuple(
            sorted(
                (*document_runtime.support_artifacts, *market_runtime.support_artifacts),
                key=lambda value: value.identity.relative_path,
            )
        )
        support_paths = [value.identity.relative_path for value in support_artifacts]
        if len(set(support_paths)) != len(support_paths):
            raise ModelContractError("Encoder support artifact paths collide")
        for artifact in support_artifacts:
            _write_new(staging / artifact.identity.relative_path, artifact.content)

        entries: list[EmbeddingCacheEntry] = []
        by_id = {item.observation_id: item for item in inputs}
        with torch.inference_mode():
            for entry_index, observation_id in enumerate(spec.observation_ids):
                source = by_id[observation_id]
                document_plan_sha256 = _document_plan_sha256(document_runtime, source)
                document_state = document_runtime.encoder.encode((source.document,))
                market_state = market_runtime.encoder.encode((source.market,))
                document_states, document_mask = _encoder_state_tensors(
                    document_state,
                    expected_revision=spec.document_encoder.component_revision,
                    state_name="Document",
                )
                market_states, market_mask = _encoder_state_tensors(
                    market_state,
                    expected_revision=spec.market_encoder.component_revision,
                    state_name="Market",
                )
                tensors = {
                    "document_states": document_states,
                    "document_valid_mask": document_mask,
                    "market_states": market_states,
                    "market_valid_mask": market_mask,
                }
                tensor_byte_count = _tensor_byte_count(tensors)
                if tensor_byte_count > spec.maximum_tensor_bytes_per_observation:
                    raise ModelContractError("One embedding exceeds the declared tensor-byte budget")
                content = save_safetensors(dict(sorted(tensors.items())))
                relative_path = f"t/{entry_index:06d}.safetensors"
                tensor_file = FileIdentity.from_bytes(content, relative_path=relative_path)
                _write_new(staging / relative_path, content)
                entries.append(
                    EmbeddingCacheEntry(
                        observation_id=observation_id,
                        tensor_file=tensor_file,
                        document_input_sha256=_document_input_sha256(source.document),
                        document_plan_sha256=document_plan_sha256,
                        market_input_sha256=_market_input_sha256(source.market),
                        document_shape=tuple(document_states.shape),
                        market_shape=tuple(market_states.shape),
                        tensor_byte_count=tensor_byte_count,
                    )
                )
                self._progress(
                    {
                        "stage": "embedding-cache-progress",
                        "completed": entry_index + 1,
                        "total": len(spec.observation_ids),
                    }
                )

        spec_bytes = _canonical_json(spec.to_mapping())
        entries_bytes = b"".join(_canonical_json(entry.to_mapping()) for entry in entries)
        _write_new(staging / "cache-spec.json", spec_bytes)
        _write_new(staging / "entries.jsonl", entries_bytes)
        owned_files = tuple(
            sorted(
                (
                    FileIdentity.from_bytes(spec_bytes, relative_path="cache-spec.json"),
                    FileIdentity.from_bytes(entries_bytes, relative_path="entries.jsonl"),
                    *(artifact.identity for artifact in support_artifacts),
                ),
                key=lambda value: value.relative_path,
            )
        )
        manifest = EmbeddingCacheManifest.create(spec, tuple(entries), owned_files)
        _write_new(staging / "cache-manifest.json", _canonical_json(manifest.to_mapping()))
        try:
            staging.rename(target)
        except OSError as error:
            raise ModelContractError("Could not publish the immutable embedding cache") from error
        return FrozenEmbeddingCacheReader(target).read()


class FrozenEmbeddingCacheReader:
    """Strictly restore a complete cache without loading source text or labels."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._manifest: EmbeddingCacheManifest | None = None

    def read(self) -> EmbeddingCacheArtifact:
        if self._directory.is_symlink():
            raise ModelContractError("Embedding cache directory cannot be a symlink")
        try:
            root = self._directory.resolve(strict=True)
        except OSError as error:
            raise ModelContractError("Embedding cache directory is absent") from error
        manifest_path = root / "cache-manifest.json"
        try:
            content = manifest_path.read_bytes()
            raw = json.loads(content)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ModelContractError("Embedding cache manifest is unreadable") from error
        if not isinstance(raw, Mapping):
            raise ModelContractError("Embedding cache manifest must be a JSON object")
        manifest = EmbeddingCacheManifest.from_mapping(raw)
        if content != _canonical_json(manifest.to_mapping()):
            raise ModelContractError("Embedding cache manifest is not canonical")
        expected_files = {"cache-manifest.json"}
        expected_files.update(value.relative_path for value in manifest.owned_files)
        expected_files.update(entry.tensor_file.relative_path for entry in manifest.entries)
        tree = tuple(root.rglob("*"))
        if any(path.is_symlink() for path in tree):
            raise ModelContractError("Embedding cache cannot contain symlinks")
        observed_files = {
            path.relative_to(root).as_posix() for path in tree if path.is_file()
        }
        expected_directories = {
            parent.as_posix()
            for name in expected_files
            for parent in PurePosixPath(name).parents
            if parent.as_posix() != "."
        }
        observed_directories = {
            path.relative_to(root).as_posix() for path in tree if path.is_dir()
        }
        if observed_files != expected_files:
            raise ModelContractError("Embedding cache contains missing or unexpected files")
        if observed_directories != expected_directories:
            raise ModelContractError("Embedding cache contains unexpected directories")
        for identity in (
            *manifest.owned_files,
            *(entry.tensor_file for entry in manifest.entries),
        ):
            path = root / identity.relative_path
            if (
                path.is_symlink()
                or not path.is_file()
                or root not in path.resolve(strict=True).parents
                or path.stat().st_size != identity.byte_count
                or _sha256_file(path) != identity.sha256
            ):
                raise ModelContractError("Embedding cache artifact bytes differ from manifest")
        if manifest.spec.market_encoder.weight_policy == PATCHTST_WEIGHT_POLICY_V1:
            patch_state_path = root / manifest.spec.market_encoder.files[0].relative_path
            _, patch_tensor_manifest = _tensor_manifest(
                _load_safetensors(patch_state_path.read_bytes())
            )
            if patch_tensor_manifest != manifest.spec.market_encoder.tensor_manifest_sha256:
                raise ModelContractError("PatchTST init tensor manifest differs from cache spec")
        spec_bytes = (root / "cache-spec.json").read_bytes()
        if spec_bytes != _canonical_json(manifest.spec.to_mapping()):
            raise ModelContractError("Embedding cache spec bytes differ from manifest")
        entries_bytes = (root / "entries.jsonl").read_bytes()
        expected_entries = b"".join(
            _canonical_json(entry.to_mapping()) for entry in manifest.entries
        )
        if entries_bytes != expected_entries:
            raise ModelContractError("Embedding cache entry index differs from manifest")
        for entry in manifest.entries:
            self._load_entry(root, manifest, entry)
        self._manifest = manifest
        return EmbeddingCacheArtifact(directory=root, manifest=manifest)

    def load_entry(self, observation_id: str) -> CachedEmbedding:
        _require_sha256("observation id", observation_id)
        artifact = self.read() if self._manifest is None else EmbeddingCacheArtifact(
            self._directory.resolve(strict=True),
            self._manifest,
        )
        entries = {
            entry.observation_id: entry for entry in artifact.manifest.entries
        }
        try:
            entry = entries[observation_id]
        except KeyError as error:
            raise ModelContractError("Observation is absent from the embedding cache") from error
        return self._load_entry(artifact.directory, artifact.manifest, entry)

    @staticmethod
    def _load_entry(
        root: Path,
        manifest: EmbeddingCacheManifest,
        entry: EmbeddingCacheEntry,
    ) -> CachedEmbedding:
        tensors = _load_safetensors((root / entry.tensor_file.relative_path).read_bytes())
        if tuple(sorted(tensors)) != tuple(sorted(_CACHE_TENSOR_NAMES)):
            raise ModelContractError("Cached embedding tensor names differ from schema v1")
        document_states = tensors["document_states"]
        document_mask = tensors["document_valid_mask"]
        market_states = tensors["market_states"]
        market_mask = tensors["market_valid_mask"]
        if tuple(document_states.shape) != entry.document_shape:
            raise ModelContractError("Cached document tensor shape differs from manifest")
        if tuple(market_states.shape) != entry.market_shape:
            raise ModelContractError("Cached market tensor shape differs from manifest")
        if _tensor_byte_count(tensors) != entry.tensor_byte_count:
            raise ModelContractError("Cached tensor byte count differs from manifest")
        if entry.tensor_byte_count > manifest.spec.maximum_tensor_bytes_per_observation:
            raise ModelContractError("Cached tensor exceeds its declared byte budget")
        return CachedEmbedding(
            observation_id=entry.observation_id,
            embedding_cache_id=manifest.cache_id,
            document_states=document_states,
            document_valid_mask=document_mask,
            market_states=market_states,
            market_valid_mask=market_mask,
            document_revision=manifest.spec.document_encoder.component_revision,
            market_revision=manifest.spec.market_encoder.component_revision,
        )
