"""Typed contracts for exact, immutable persisted-artifact references."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Mapping


_SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ArtifactContractError(Exception):
    """Base class for persisted-artifact contract failures."""


class ArtifactReferenceContractError(ArtifactContractError):
    """An artifact reference is incomplete, unsafe, or malformed."""


class ArtifactRegistryContractError(ArtifactContractError):
    """A provider/collection/zone combination has no unique storage contract."""


class ArtifactNotFoundContractError(ArtifactContractError):
    """An exactly referenced manifest or content artifact does not exist."""


class ArtifactManifestContractError(ArtifactContractError):
    """A manifest does not conform to persisted manifest schema v1."""


class ArtifactIntegrityContractError(ArtifactContractError):
    """Persisted bytes do not match their exact reference or manifest."""


class ArtifactJsonContractError(ArtifactContractError):
    """JSON input is not accepted by the deterministic artifact parser."""


class ArtifactDuplicateJsonKeyError(ArtifactJsonContractError):
    """A JSON object contains a duplicate key."""


class ArtifactFloatJsonValueError(ArtifactJsonContractError):
    """JSON contains a binary-floating-point value or non-finite constant."""


def _require_safe_component(name: str, value: object) -> str:
    if not isinstance(value, str) or not _SAFE_COMPONENT.fullmatch(value):
        raise ArtifactReferenceContractError(f"{name} is not a safe artifact component")
    return value


def _require_sha256(name: str, value: object) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ArtifactReferenceContractError(f"{name} must be a full lowercase SHA-256")
    return value


@dataclass(frozen=True, slots=True)
class ArtifactRef:
    """An exact manifest/content pair; it never means "latest" or "best"."""

    zone: str
    provider: str
    collection: str
    identity: str
    artifact_sha256: str
    manifest_sha256: str

    def __post_init__(self) -> None:
        _require_safe_component("zone", self.zone)
        _require_safe_component("provider", self.provider)
        _require_safe_component("collection", self.collection)
        _require_safe_component("identity", self.identity)
        _require_sha256("artifact_sha256", self.artifact_sha256)
        _require_sha256("manifest_sha256", self.manifest_sha256)


@dataclass(frozen=True, slots=True)
class ArtifactManifestV1:
    """Validated in-memory form of the immutable manifest schema v1."""

    schema_version: int
    provider: str
    collection: str
    identity: str
    sha256: str
    byte_count: int
    source_url: str
    fetched_at: datetime
    metadata: Mapping[str, object]

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ArtifactManifestContractError("Only artifact manifest schema_version 1 is supported")
        try:
            _require_safe_component("provider", self.provider)
            _require_safe_component("collection", self.collection)
            _require_safe_component("identity", self.identity)
            _require_sha256("sha256", self.sha256)
        except ArtifactReferenceContractError as error:
            raise ArtifactManifestContractError(str(error)) from error
        if type(self.byte_count) is not int or self.byte_count < 0:
            raise ArtifactManifestContractError("byte_count must be a non-negative integer")
        if not isinstance(self.source_url, str) or not self.source_url:
            raise ArtifactManifestContractError("source_url must be a non-empty string")
        if not isinstance(self.fetched_at, datetime):
            raise ArtifactManifestContractError("fetched_at must be a datetime")
        if self.fetched_at.tzinfo is None or self.fetched_at.utcoffset() is None:
            raise ArtifactManifestContractError("fetched_at must include an explicit UTC offset")
        if not isinstance(self.metadata, Mapping):
            raise ArtifactManifestContractError("metadata must be a JSON object")
        object.__setattr__(self, "metadata", dict(self.metadata))

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> ArtifactManifestV1:
        """Restore exactly manifest schema v1 without accepting silent field drift."""

        expected_keys = {
            "schema_version",
            "provider",
            "collection",
            "identity",
            "sha256",
            "byte_count",
            "source_url",
            "fetched_at",
            "metadata",
        }
        actual_keys = set(value)
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            unexpected = sorted(actual_keys - expected_keys)
            raise ArtifactManifestContractError(
                f"Manifest v1 fields differ (missing={missing}, unexpected={unexpected})"
            )

        fetched_at_value = value["fetched_at"]
        if not isinstance(fetched_at_value, str):
            raise ArtifactManifestContractError("fetched_at must be an ISO-8601 string")
        try:
            fetched_at = datetime.fromisoformat(fetched_at_value)
        except ValueError as error:
            raise ArtifactManifestContractError("fetched_at is not valid ISO-8601") from error

        metadata = value["metadata"]
        if not isinstance(metadata, Mapping):
            raise ArtifactManifestContractError("metadata must be a JSON object")

        return cls(
            schema_version=value["schema_version"],  # type: ignore[arg-type]
            provider=value["provider"],  # type: ignore[arg-type]
            collection=value["collection"],  # type: ignore[arg-type]
            identity=value["identity"],  # type: ignore[arg-type]
            sha256=value["sha256"],  # type: ignore[arg-type]
            byte_count=value["byte_count"],  # type: ignore[arg-type]
            source_url=value["source_url"],  # type: ignore[arg-type]
            fetched_at=fetched_at,
            metadata=dict(metadata),
        )


@dataclass(frozen=True, slots=True)
class VerifiedArtifact:
    """Paths and contracts returned only after both exact files are verified."""

    reference: ArtifactRef
    manifest: ArtifactManifestV1
    content_path: Path
    manifest_path: Path
    suffix: str
