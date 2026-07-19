"""Decoder-independent compatibility receipt for one immutable embedding cache."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from .code_lock import ModelCodeFile, ModelCodeLock
from .contracts import ModelContractError
from .embedding_cache import (
    EMBEDDING_CACHE_SCHEMA_VERSION,
    EmbeddingCacheArtifact,
    FrozenEncoderIdentity,
)


EMBEDDING_CACHE_COMPATIBILITY_SCHEMA_VERSION = 1
EMBEDDING_CACHE_COMPATIBILITY_POLICY_V1 = (
    "immutable-encoder-output-decoder-independent/v1"
)
ENCODER_CACHE_CODE_PATHS = (
    "configs/interview-ibm-patchtst-amendment.json",
    "configs/interview-research-slice.json",
    "src/open_source_intelligene/interview/encoder_amendment.py",
    "src/open_source_intelligene/interview/preflight.py",
    "src/open_source_intelligene/models/contracts.py",
    "src/open_source_intelligene/models/document_chunks.py",
    "src/open_source_intelligene/models/embedding_cache.py",
    "src/open_source_intelligene/models/ibm_patchtst_adapter.py",
    "src/open_source_intelligene/models/input_adapter.py",
    "src/open_source_intelligene/models/kobigbird_adapter.py",
    "src/open_source_intelligene/models/revisions.py",
)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _require_sha256(name: str, value: str) -> None:
    if not _SHA256.fullmatch(value):
        raise ModelContractError(f"{name} must be a full SHA-256")


def _encoder_identity_sha256(identity: FrozenEncoderIdentity) -> str:
    return _sha256(_canonical_json(identity.to_mapping()))


def _embedding_support_sha256(observation_ids: tuple[str, ...]) -> str:
    return _sha256(_canonical_json(list(observation_ids)))


def build_encoder_cache_code_lock(repository_root: Path) -> ModelCodeLock:
    """Hash only code/configuration that determines the persisted encoder outputs."""

    root = repository_root.expanduser().resolve(strict=True)
    records: list[ModelCodeFile] = []
    for relative_path in ENCODER_CACHE_CODE_PATHS:
        candidate = root / relative_path
        if candidate.is_symlink():
            raise ModelContractError("Encoder cache code path is invalid")
        path = candidate.resolve(strict=True)
        if root not in path.parents or not path.is_file():
            raise ModelContractError("Encoder cache code path is invalid")
        content = path.read_bytes()
        records.append(
            ModelCodeFile(
                relative_path=relative_path,
                sha256=_sha256(content),
                byte_count=len(content),
            )
        )
    return ModelCodeLock(files=tuple(records))


@dataclass(frozen=True, slots=True)
class EmbeddingCacheCompatibilityReceiptV1:
    """Bridge a legacy global code lock to a decoder-independent cache contract."""

    cache_id: str
    cache_manifest_sha256: str
    cache_spec_id: str
    legacy_executable_code_sha256: str
    plan_id: str
    dataset_build_id: str
    dataset_manifest_sha256: str
    fixed_split_id: str
    correction_registry_id: str
    encoder_amendment_id: str | None
    preflight_id: str
    embedding_support_sha256: str
    observation_count: int
    document_encoder_identity_sha256: str
    market_encoder_identity_sha256: str
    encoder_code_lock: ModelCodeLock
    policy_id: str = EMBEDDING_CACHE_COMPATIBILITY_POLICY_V1
    cache_schema_version: int = EMBEDDING_CACHE_SCHEMA_VERSION
    schema_version: int = EMBEDDING_CACHE_COMPATIBILITY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name, value in (
            ("cache ID", self.cache_id),
            ("cache manifest SHA-256", self.cache_manifest_sha256),
            ("cache spec ID", self.cache_spec_id),
            ("legacy executable code SHA-256", self.legacy_executable_code_sha256),
            ("plan ID", self.plan_id),
            ("dataset build ID", self.dataset_build_id),
            ("dataset manifest SHA-256", self.dataset_manifest_sha256),
            ("fixed split ID", self.fixed_split_id),
            ("correction registry ID", self.correction_registry_id),
            ("preflight ID", self.preflight_id),
            ("embedding support SHA-256", self.embedding_support_sha256),
            ("document encoder identity SHA-256", self.document_encoder_identity_sha256),
            ("market encoder identity SHA-256", self.market_encoder_identity_sha256),
        ):
            _require_sha256(name, value)
        if self.encoder_amendment_id is not None:
            _require_sha256("encoder amendment ID", self.encoder_amendment_id)
        if type(self.observation_count) is not int or self.observation_count <= 0:
            raise ModelContractError("Cache compatibility support count must be positive")
        if self.policy_id != EMBEDDING_CACHE_COMPATIBILITY_POLICY_V1:
            raise ModelContractError("Unknown embedding cache compatibility policy")
        if self.cache_schema_version != EMBEDDING_CACHE_SCHEMA_VERSION:
            raise ModelContractError("Cache compatibility schema target differs")
        if self.schema_version != EMBEDDING_CACHE_COMPATIBILITY_SCHEMA_VERSION:
            raise ModelContractError("Unsupported cache compatibility receipt schema")

    @property
    def encoder_code_sha256(self) -> str:
        return self.encoder_code_lock.tree_sha256

    @property
    def compatibility_id(self) -> str:
        return _sha256(self.canonical_bytes(include_compatibility_id=False))

    def to_mapping(self, *, include_compatibility_id: bool = True) -> dict[str, object]:
        mapping: dict[str, object] = {
            "schema_version": self.schema_version,
            "stage": "embedding-cache-compatibility",
            "policy_id": self.policy_id,
            "cache_schema_version": self.cache_schema_version,
            "cache_id": self.cache_id,
            "cache_manifest_sha256": self.cache_manifest_sha256,
            "cache_spec_id": self.cache_spec_id,
            "legacy_executable_code_sha256": self.legacy_executable_code_sha256,
            "plan_id": self.plan_id,
            "dataset_build_id": self.dataset_build_id,
            "dataset_manifest_sha256": self.dataset_manifest_sha256,
            "fixed_split_id": self.fixed_split_id,
            "correction_registry_id": self.correction_registry_id,
            "encoder_amendment_id": self.encoder_amendment_id,
            "preflight_id": self.preflight_id,
            "embedding_support_sha256": self.embedding_support_sha256,
            "observation_count": self.observation_count,
            "document_encoder_identity_sha256": (
                self.document_encoder_identity_sha256
            ),
            "market_encoder_identity_sha256": self.market_encoder_identity_sha256,
            "encoder_code": {
                "tree_sha256": self.encoder_code_sha256,
                "files": self.encoder_code_lock.to_mapping()["files"],
            },
        }
        if include_compatibility_id:
            mapping["compatibility_id"] = self.compatibility_id
        return mapping

    def canonical_bytes(self, *, include_compatibility_id: bool = True) -> bytes:
        return _canonical_json(
            self.to_mapping(include_compatibility_id=include_compatibility_id)
        )

    @classmethod
    def create(
        cls,
        artifact: EmbeddingCacheArtifact,
        *,
        preflight_id: str,
        encoder_code_lock: ModelCodeLock,
    ) -> EmbeddingCacheCompatibilityReceiptV1:
        manifest = artifact.manifest
        spec = manifest.spec
        manifest_path = artifact.directory / "cache-manifest.json"
        return cls(
            cache_id=manifest.cache_id,
            cache_manifest_sha256=_sha256(manifest_path.read_bytes()),
            cache_spec_id=spec.spec_id,
            legacy_executable_code_sha256=spec.executable_code_sha256,
            plan_id=spec.plan_id,
            dataset_build_id=spec.dataset_build_id,
            dataset_manifest_sha256=spec.dataset_manifest_sha256,
            fixed_split_id=spec.fixed_split_id,
            correction_registry_id=spec.correction_registry_id,
            encoder_amendment_id=spec.encoder_amendment_id,
            preflight_id=preflight_id,
            embedding_support_sha256=_embedding_support_sha256(spec.observation_ids),
            observation_count=len(spec.observation_ids),
            document_encoder_identity_sha256=_encoder_identity_sha256(
                spec.document_encoder
            ),
            market_encoder_identity_sha256=_encoder_identity_sha256(
                spec.market_encoder
            ),
            encoder_code_lock=encoder_code_lock,
        )

    @classmethod
    def from_bytes(cls, content: bytes) -> EmbeddingCacheCompatibilityReceiptV1:
        try:
            value = json.loads(content)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ModelContractError("Cache compatibility receipt is invalid JSON") from error
        expected = {
            "schema_version",
            "stage",
            "policy_id",
            "cache_schema_version",
            "cache_id",
            "cache_manifest_sha256",
            "cache_spec_id",
            "legacy_executable_code_sha256",
            "plan_id",
            "dataset_build_id",
            "dataset_manifest_sha256",
            "fixed_split_id",
            "correction_registry_id",
            "encoder_amendment_id",
            "preflight_id",
            "embedding_support_sha256",
            "observation_count",
            "document_encoder_identity_sha256",
            "market_encoder_identity_sha256",
            "encoder_code",
            "compatibility_id",
        }
        if not isinstance(value, Mapping) or set(value) != expected:
            raise ModelContractError("Cache compatibility receipt fields differ")
        if value["stage"] != "embedding-cache-compatibility":
            raise ModelContractError("Cache compatibility receipt stage differs")
        code = value["encoder_code"]
        if not isinstance(code, Mapping) or set(code) != {"tree_sha256", "files"}:
            raise ModelContractError("Cache compatibility code lock is malformed")
        files = code["files"]
        if not isinstance(files, list) or any(
            not isinstance(item, Mapping) for item in files
        ):
            raise ModelContractError("Cache compatibility code files are malformed")
        records: list[ModelCodeFile] = []
        for item in files:
            if set(item) != {"relative_path", "sha256", "byte_count"}:
                raise ModelContractError("Cache compatibility code file fields differ")
            records.append(
                ModelCodeFile(
                    relative_path=str(item["relative_path"]),
                    sha256=str(item["sha256"]),
                    byte_count=int(item["byte_count"]),
                )
            )
        code_lock = ModelCodeLock(files=tuple(records))
        if value["encoder_code"]["tree_sha256"] != code_lock.tree_sha256:
            raise ModelContractError("Cache compatibility code tree differs")
        result = cls(
            schema_version=int(value["schema_version"]),
            policy_id=str(value["policy_id"]),
            cache_schema_version=int(value["cache_schema_version"]),
            cache_id=str(value["cache_id"]),
            cache_manifest_sha256=str(value["cache_manifest_sha256"]),
            cache_spec_id=str(value["cache_spec_id"]),
            legacy_executable_code_sha256=str(
                value["legacy_executable_code_sha256"]
            ),
            plan_id=str(value["plan_id"]),
            dataset_build_id=str(value["dataset_build_id"]),
            dataset_manifest_sha256=str(value["dataset_manifest_sha256"]),
            fixed_split_id=str(value["fixed_split_id"]),
            correction_registry_id=str(value["correction_registry_id"]),
            encoder_amendment_id=(
                None
                if value["encoder_amendment_id"] is None
                else str(value["encoder_amendment_id"])
            ),
            preflight_id=str(value["preflight_id"]),
            embedding_support_sha256=str(value["embedding_support_sha256"]),
            observation_count=int(value["observation_count"]),
            document_encoder_identity_sha256=str(
                value["document_encoder_identity_sha256"]
            ),
            market_encoder_identity_sha256=str(
                value["market_encoder_identity_sha256"]
            ),
            encoder_code_lock=code_lock,
        )
        if value["compatibility_id"] != result.compatibility_id:
            raise ModelContractError("Cache compatibility ID differs")
        if result.canonical_bytes() != content:
            raise ModelContractError("Cache compatibility receipt is not canonical JSON")
        return result


def read_embedding_cache_compatibility(
    path: Path,
) -> EmbeddingCacheCompatibilityReceiptV1:
    candidate = path.expanduser()
    if candidate.is_symlink():
        raise ModelContractError("Cache compatibility receipt cannot be a symlink")
    try:
        target = candidate.resolve(strict=True)
        if not target.is_file():
            raise ModelContractError("Cache compatibility receipt must be a file")
        content = target.read_bytes()
    except OSError as error:
        raise ModelContractError("Cache compatibility receipt is unreadable") from error
    return EmbeddingCacheCompatibilityReceiptV1.from_bytes(content)


def write_embedding_cache_compatibility(
    path: Path,
    receipt: EmbeddingCacheCompatibilityReceiptV1,
) -> None:
    target = path.expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.parent.is_symlink() or not target.parent.is_dir():
        raise ModelContractError("Cache compatibility parent must be a real directory")
    content = receipt.canonical_bytes()
    if target.exists():
        if target.is_symlink() or not target.is_file() or target.read_bytes() != content:
            raise ModelContractError("Existing cache compatibility receipt differs")
        return
    try:
        with target.open("xb") as output:
            output.write(content)
    except OSError as error:
        raise ModelContractError("Cache compatibility receipt cannot be written") from error


def verify_embedding_cache_compatibility(
    receipt: EmbeddingCacheCompatibilityReceiptV1,
    artifact: EmbeddingCacheArtifact,
    *,
    current_encoder_code_lock: ModelCodeLock,
) -> str:
    """Verify cache content and encoder semantics without binding decoder code."""

    if current_encoder_code_lock != receipt.encoder_code_lock:
        raise ModelContractError(
            "Encoder/cache code boundary differs from compatibility receipt"
        )
    manifest_path = artifact.directory / "cache-manifest.json"
    if _sha256(manifest_path.read_bytes()) != receipt.cache_manifest_sha256:
        raise ModelContractError("Embedding cache manifest differs from compatibility receipt")
    manifest = artifact.manifest
    spec = manifest.spec
    observed = (
        manifest.cache_id,
        spec.spec_id,
        spec.executable_code_sha256,
        spec.plan_id,
        spec.dataset_build_id,
        spec.dataset_manifest_sha256,
        spec.fixed_split_id,
        spec.correction_registry_id,
        spec.encoder_amendment_id,
        _embedding_support_sha256(spec.observation_ids),
        len(spec.observation_ids),
        _encoder_identity_sha256(spec.document_encoder),
        _encoder_identity_sha256(spec.market_encoder),
    )
    expected = (
        receipt.cache_id,
        receipt.cache_spec_id,
        receipt.legacy_executable_code_sha256,
        receipt.plan_id,
        receipt.dataset_build_id,
        receipt.dataset_manifest_sha256,
        receipt.fixed_split_id,
        receipt.correction_registry_id,
        receipt.encoder_amendment_id,
        receipt.embedding_support_sha256,
        receipt.observation_count,
        receipt.document_encoder_identity_sha256,
        receipt.market_encoder_identity_sha256,
    )
    if observed != expected:
        raise ModelContractError("Embedding cache differs from compatibility receipt")
    return receipt.compatibility_id
