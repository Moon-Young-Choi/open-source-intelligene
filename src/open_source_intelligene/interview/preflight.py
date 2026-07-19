"""Immutable readiness receipt required before frozen embedding extraction."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from ..evaluation import FIXED_ENTRY_SPLIT_POLICY_ID, FixedSplitExclusionReason
from .contracts import InterviewPlanError


EMBEDDING_PREFLIGHT_SCHEMA_VERSION = 2
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_PARTITIONS = ("train", "validation", "test")
_EXCLUSION_REASONS = tuple(sorted(reason.value for reason in FixedSplitExclusionReason))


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


def _require_sha256(name: str, value: str) -> None:
    if not _SHA256.fullmatch(value):
        raise InterviewPlanError(f"{name} must be a full SHA-256")


def _require_observation_ids(name: str, values: tuple[str, ...]) -> None:
    if not values or values != tuple(sorted(set(values))):
        raise InterviewPlanError(f"{name} support must be non-empty, sorted, and unique")
    for value in values:
        _require_sha256(f"{name} observation ID", value)


@dataclass(frozen=True, slots=True)
class EmbeddingPreflightManifestV1:
    """Code- and support-bound receipt proving that encoder inputs may start."""

    plan_id: str
    corpus_source_lock_id: str
    dataset_build_id: str
    dataset_manifest_sha256: str
    lineage_lock_id: str
    correction_registry_id: str
    fixed_split_id: str
    executable_code_sha256: str
    encoder_amendment_id: str
    train_observation_ids: tuple[str, ...]
    validation_observation_ids: tuple[str, ...]
    test_observation_ids: tuple[str, ...]
    fixed_split_exclusion_counts: tuple[tuple[str, int], ...]
    fixed_split_policy_id: str = FIXED_ENTRY_SPLIT_POLICY_ID

    def __post_init__(self) -> None:
        for name, value in (
            ("plan ID", self.plan_id),
            ("corpus source-lock ID", self.corpus_source_lock_id),
            ("dataset build ID", self.dataset_build_id),
            ("dataset manifest SHA-256", self.dataset_manifest_sha256),
            ("lineage lock ID", self.lineage_lock_id),
            ("correction registry ID", self.correction_registry_id),
            ("fixed split ID", self.fixed_split_id),
            ("executable code SHA-256", self.executable_code_sha256),
            ("encoder amendment ID", self.encoder_amendment_id),
        ):
            _require_sha256(name, value)
        if self.fixed_split_policy_id != FIXED_ENTRY_SPLIT_POLICY_ID:
            raise InterviewPlanError("Embedding preflight uses an unknown split policy")
        supports = (
            self.train_observation_ids,
            self.validation_observation_ids,
            self.test_observation_ids,
        )
        for name, values in zip(_PARTITIONS, supports, strict=True):
            _require_observation_ids(name, values)
        combined = tuple(value for values in supports for value in values)
        if len(set(combined)) != len(combined):
            raise InterviewPlanError("Embedding preflight repeats support across partitions")
        expected_counts = tuple(
            (reason, dict(self.fixed_split_exclusion_counts).get(reason, -1))
            for reason in _EXCLUSION_REASONS
        )
        if self.fixed_split_exclusion_counts != expected_counts or any(
            type(count) is not int or count < 0
            for _, count in self.fixed_split_exclusion_counts
        ):
            raise InterviewPlanError(
                "Embedding preflight exclusion counts are incomplete or non-canonical"
            )

    @property
    def observation_ids(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                self.train_observation_ids
                + self.validation_observation_ids
                + self.test_observation_ids
            )
        )

    @property
    def embedding_support_sha256(self) -> str:
        return hashlib.sha256(_canonical_json(list(self.observation_ids))).hexdigest()

    @property
    def preflight_id(self) -> str:
        return hashlib.sha256(self.canonical_bytes(include_preflight_id=False)).hexdigest()

    def to_mapping(self, *, include_preflight_id: bool = True) -> dict[str, object]:
        mapping: dict[str, object] = {
            "schema_version": EMBEDDING_PREFLIGHT_SCHEMA_VERSION,
            "stage": "embedding-preflight-ready",
            "plan_id": self.plan_id,
            "corpus_source_lock_id": self.corpus_source_lock_id,
            "dataset_build_id": self.dataset_build_id,
            "dataset_manifest_sha256": self.dataset_manifest_sha256,
            "lineage_lock_id": self.lineage_lock_id,
            "correction_registry_id": self.correction_registry_id,
            "fixed_split_id": self.fixed_split_id,
            "fixed_split_policy_id": self.fixed_split_policy_id,
            "executable_code_sha256": self.executable_code_sha256,
            "encoder_amendment_id": self.encoder_amendment_id,
            "partition_observation_ids": {
                "train": list(self.train_observation_ids),
                "validation": list(self.validation_observation_ids),
                "test": list(self.test_observation_ids),
            },
            "fixed_split_exclusion_counts": dict(self.fixed_split_exclusion_counts),
            "embedding_support_sha256": self.embedding_support_sha256,
        }
        if include_preflight_id:
            mapping["preflight_id"] = self.preflight_id
        return mapping

    def canonical_bytes(self, *, include_preflight_id: bool = True) -> bytes:
        return _canonical_json(self.to_mapping(include_preflight_id=include_preflight_id))

    @classmethod
    def from_bytes(cls, content: bytes) -> EmbeddingPreflightManifestV1:
        try:
            value = json.loads(content)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise InterviewPlanError("Embedding preflight manifest is invalid JSON") from error
        expected = {
            "schema_version",
            "stage",
            "plan_id",
            "corpus_source_lock_id",
            "dataset_build_id",
            "dataset_manifest_sha256",
            "lineage_lock_id",
            "correction_registry_id",
            "fixed_split_id",
            "fixed_split_policy_id",
            "executable_code_sha256",
            "encoder_amendment_id",
            "partition_observation_ids",
            "fixed_split_exclusion_counts",
            "embedding_support_sha256",
            "preflight_id",
        }
        if not isinstance(value, Mapping) or set(value) != expected:
            raise InterviewPlanError("Embedding preflight manifest fields differ")
        if (
            value["schema_version"] != EMBEDDING_PREFLIGHT_SCHEMA_VERSION
            or value["stage"] != "embedding-preflight-ready"
        ):
            raise InterviewPlanError("Unsupported embedding preflight manifest")
        partitions = value["partition_observation_ids"]
        exclusions = value["fixed_split_exclusion_counts"]
        if not isinstance(partitions, Mapping) or set(partitions) != set(_PARTITIONS):
            raise InterviewPlanError("Embedding preflight partition fields differ")
        if not isinstance(exclusions, Mapping) or set(exclusions) != set(
            _EXCLUSION_REASONS
        ):
            raise InterviewPlanError("Embedding preflight exclusion fields differ")
        if any(not isinstance(partitions[name], list) for name in _PARTITIONS):
            raise InterviewPlanError("Embedding preflight partition support is malformed")
        manifest = cls(
            plan_id=str(value["plan_id"]),
            corpus_source_lock_id=str(value["corpus_source_lock_id"]),
            dataset_build_id=str(value["dataset_build_id"]),
            dataset_manifest_sha256=str(value["dataset_manifest_sha256"]),
            lineage_lock_id=str(value["lineage_lock_id"]),
            correction_registry_id=str(value["correction_registry_id"]),
            fixed_split_id=str(value["fixed_split_id"]),
            fixed_split_policy_id=str(value["fixed_split_policy_id"]),
            executable_code_sha256=str(value["executable_code_sha256"]),
            encoder_amendment_id=str(value["encoder_amendment_id"]),
            train_observation_ids=tuple(str(item) for item in partitions["train"]),
            validation_observation_ids=tuple(
                str(item) for item in partitions["validation"]
            ),
            test_observation_ids=tuple(str(item) for item in partitions["test"]),
            fixed_split_exclusion_counts=tuple(
                (reason, exclusions[reason]) for reason in _EXCLUSION_REASONS
            ),
        )
        if value["embedding_support_sha256"] != manifest.embedding_support_sha256:
            raise InterviewPlanError("Embedding preflight support digest differs")
        if value["preflight_id"] != manifest.preflight_id:
            raise InterviewPlanError("Embedding preflight ID differs")
        if manifest.canonical_bytes() != content:
            raise InterviewPlanError("Embedding preflight manifest is not canonical JSON")
        return manifest


def read_embedding_preflight(path: Path) -> EmbeddingPreflightManifestV1:
    candidate = path.expanduser()
    if candidate.is_symlink():
        raise InterviewPlanError("Embedding preflight manifest cannot be a symlink")
    try:
        target = candidate.resolve(strict=True)
        if not target.is_file():
            raise InterviewPlanError("Embedding preflight manifest is not a regular file")
        content = target.read_bytes()
    except OSError as error:
        raise InterviewPlanError("Embedding preflight manifest is unreadable") from error
    return EmbeddingPreflightManifestV1.from_bytes(content)


def write_embedding_preflight(
    path: Path,
    manifest: EmbeddingPreflightManifestV1,
) -> None:
    target = path.expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.parent.is_symlink() or not target.parent.is_dir():
        raise InterviewPlanError("Embedding preflight parent must be a real directory")
    content = manifest.canonical_bytes()
    if target.exists():
        if target.is_symlink() or not target.is_file() or target.read_bytes() != content:
            raise InterviewPlanError("Existing embedding preflight manifest differs")
        return
    try:
        with target.open("xb") as output:
            output.write(content)
    except OSError as error:
        raise InterviewPlanError("Embedding preflight manifest cannot be written") from error
