"""Exact persisted-artifact resolution and deterministic JSON restoration."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from urllib.parse import parse_qsl, urlsplit

from .contracts import (
    ArtifactDuplicateJsonKeyError,
    ArtifactFloatJsonValueError,
    ArtifactIntegrityContractError,
    ArtifactJsonContractError,
    ArtifactManifestContractError,
    ArtifactNotFoundContractError,
    ArtifactRef,
    ArtifactReferenceContractError,
    ArtifactRegistryContractError,
    ArtifactManifestV1,
    VerifiedArtifact,
)


_SENSITIVE_QUERY_KEYS = {"crtfc_key", "api_key", "auth_key", "servicekey"}


@dataclass(frozen=True, slots=True)
class _CollectionLayout:
    provider: str
    zone: str
    suffix: str


# Collection is the first lookup key deliberately: every accepted collection
# has an explicit provider/zone/suffix contract. Adding a new persisted shape
# therefore requires a reviewed registry change rather than a filesystem scan.
_COLLECTION_LAYOUTS: Mapping[str, tuple[_CollectionLayout, ...]] = MappingProxyType(
    {
        "corp_codes": (
            _CollectionLayout("dart", "raw", ".zip"),
            _CollectionLayout("dart", "bronze", ".jsonl"),
        ),
        "disclosure_index": (
            _CollectionLayout("dart", "raw", ".json"),
            _CollectionLayout("dart", "bronze", ".jsonl"),
        ),
        "correction_families": (
            _CollectionLayout("dart", "raw", ".html"),
            _CollectionLayout("dart", "bronze", ".jsonl"),
        ),
        "documents": (_CollectionLayout("dart", "raw", ".zip"),),
        "document_entries": (_CollectionLayout("dart", "silver", ".jsonl"),),
        "document_blocks": (_CollectionLayout("dart", "silver", ".jsonl"),),
        "stock_price_pages": (_CollectionLayout("fsc", "raw", ".json"),),
        "market_bars": (_CollectionLayout("fsc", "bronze", ".jsonl"),),
        "instrument_observations": (
            _CollectionLayout("fsc", "bronze", ".jsonl"),
        ),
    }
)


def _reject_float(_value: str) -> object:
    raise ArtifactFloatJsonValueError("Floating-point JSON values are not accepted")


def _reject_constant(_value: str) -> object:
    raise ArtifactFloatJsonValueError("Non-finite JSON constants are not accepted")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ArtifactDuplicateJsonKeyError("Duplicate JSON object key")
        result[key] = value
    return result


def parse_strict_json(content: bytes | str) -> object:
    """Parse UTF-8 JSON while rejecting duplicate keys and all float tokens."""

    if isinstance(content, bytes):
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ArtifactJsonContractError("Artifact JSON is not valid UTF-8") from error
    elif isinstance(content, str):
        text = content
    else:
        raise TypeError("content must be bytes or str")

    try:
        return json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_float=_reject_float,
            parse_constant=_reject_constant,
        )
    except ArtifactJsonContractError:
        raise
    except (json.JSONDecodeError, RecursionError) as error:
        raise ArtifactJsonContractError("Artifact JSON is malformed") from error


def parse_strict_json_lines(content: bytes | str) -> tuple[Mapping[str, object], ...]:
    """Parse canonical JSONL object rows without tolerating blank or loose rows."""

    if isinstance(content, bytes):
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ArtifactJsonContractError("Artifact JSONL is not valid UTF-8") from error
    elif isinstance(content, str):
        text = content
    else:
        raise TypeError("content must be bytes or str")

    if text == "":
        return ()

    rows: list[Mapping[str, object]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            raise ArtifactJsonContractError(f"Artifact JSONL has a blank row at line {line_number}")
        try:
            row = parse_strict_json(line)
        except (ArtifactDuplicateJsonKeyError, ArtifactFloatJsonValueError):
            raise
        except ArtifactJsonContractError as error:
            raise ArtifactJsonContractError(
                f"Artifact JSONL row {line_number} violates the JSON contract"
            ) from error
        if not isinstance(row, Mapping):
            raise ArtifactJsonContractError(
                f"Artifact JSONL row {line_number} must be a JSON object"
            )
        rows.append(row)
    return tuple(rows)


class PersistedArtifactReader:
    """Resolve one exact artifact reference without scanning for newer files."""

    def __init__(self, data_root: Path) -> None:
        self.data_root = data_root.expanduser().resolve()

    def resolve(self, reference: ArtifactRef) -> VerifiedArtifact:
        """Verify the exact manifest and content named by ``reference``."""

        layout = self._layout_for(reference)
        directory = self.data_root.joinpath(
            reference.zone, reference.provider, reference.collection
        )
        manifest_key = hashlib.sha256(
            f"{reference.identity}\0{reference.artifact_sha256}".encode("utf-8")
        ).hexdigest()[:20]
        manifest_path = directory / f"{manifest_key}.manifest.json"
        manifest_bytes = self._read_regular_file(manifest_path, kind="manifest")
        if hashlib.sha256(manifest_bytes).hexdigest() != reference.manifest_sha256:
            raise ArtifactIntegrityContractError(
                "Exact manifest bytes do not match manifest_sha256"
            )

        parsed_manifest = parse_strict_json(manifest_bytes)
        if not isinstance(parsed_manifest, Mapping):
            raise ArtifactManifestContractError("Artifact manifest root must be a JSON object")
        manifest = ArtifactManifestV1.from_mapping(parsed_manifest)
        self._validate_manifest_reference(manifest, reference)
        self._validate_redacted_source_url(manifest.source_url)

        content_path = directory / f"{reference.artifact_sha256[:20]}{layout.suffix}"
        content = self._read_regular_file(content_path, kind="content")
        self._validate_content(content, manifest, reference)
        return VerifiedArtifact(
            reference=reference,
            manifest=manifest,
            content_path=content_path,
            manifest_path=manifest_path,
            suffix=layout.suffix,
        )

    def reference_from_manifest_path(self, manifest_path: Path) -> ArtifactRef:
        """Create an exact ref from one explicitly selected manifest path.

        This helper never enumerates a directory or selects by modification
        time. The caller must provide the one manifest intended for the lock.
        """

        candidate = manifest_path.expanduser()
        if candidate.is_symlink():
            raise ArtifactReferenceContractError(
                "An explicit manifest path cannot be a symbolic link"
            )
        try:
            resolved_path = candidate.resolve(strict=True)
        except OSError as error:
            raise ArtifactNotFoundContractError(
                "Explicit artifact manifest path is unavailable"
            ) from error
        try:
            relative = resolved_path.relative_to(self.data_root)
        except ValueError as error:
            raise ArtifactReferenceContractError(
                "Explicit manifest path must remain inside the configured data root"
            ) from error
        if len(relative.parts) != 4:
            raise ArtifactReferenceContractError(
                "Explicit manifest path does not match zone/provider/collection layout"
            )
        zone, provider, collection, filename = relative.parts
        if not filename.endswith(".manifest.json"):
            raise ArtifactReferenceContractError(
                "Explicit path must name an artifact manifest"
            )

        manifest_bytes = self._read_regular_file(resolved_path, kind="manifest")
        parsed = parse_strict_json(manifest_bytes)
        if not isinstance(parsed, Mapping):
            raise ArtifactManifestContractError("Artifact manifest root must be a JSON object")
        manifest = ArtifactManifestV1.from_mapping(parsed)
        reference = ArtifactRef(
            zone=zone,
            provider=provider,
            collection=collection,
            identity=manifest.identity,
            artifact_sha256=manifest.sha256,
            manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        )
        manifest_key = hashlib.sha256(
            f"{reference.identity}\0{reference.artifact_sha256}".encode("utf-8")
        ).hexdigest()[:20]
        if filename != f"{manifest_key}.manifest.json":
            raise ArtifactIntegrityContractError(
                "Explicit manifest filename does not match identity/content hash"
            )
        self.resolve(reference)
        return reference

    def read_bytes(self, artifact: VerifiedArtifact) -> bytes:
        """Re-read and re-verify exact content to prevent stale resolved handles."""

        content = self._read_regular_file(artifact.content_path, kind="content")
        self._validate_content(content, artifact.manifest, artifact.reference)
        return content

    def read_json(self, artifact: VerifiedArtifact) -> object:
        """Read one verified ``.json`` artifact with deterministic primitives."""

        if artifact.suffix != ".json":
            raise ArtifactJsonContractError("Verified artifact is not registered as JSON")
        return parse_strict_json(self.read_bytes(artifact))

    def read_json_lines(
        self, artifact: VerifiedArtifact
    ) -> tuple[Mapping[str, object], ...]:
        """Read one verified ``.jsonl`` artifact with deterministic primitives."""

        if artifact.suffix != ".jsonl":
            raise ArtifactJsonContractError("Verified artifact is not registered as JSONL")
        return parse_strict_json_lines(self.read_bytes(artifact))

    @staticmethod
    def _layout_for(reference: ArtifactRef) -> _CollectionLayout:
        layouts = _COLLECTION_LAYOUTS.get(reference.collection, ())
        matches = tuple(
            layout
            for layout in layouts
            if layout.provider == reference.provider and layout.zone == reference.zone
        )
        if len(matches) != 1:
            raise ArtifactRegistryContractError(
                "Artifact provider/collection/zone has no unique registered layout"
            )
        return matches[0]

    @staticmethod
    def _read_regular_file(path: Path, *, kind: str) -> bytes:
        if not path.is_file() or path.is_symlink():
            raise ArtifactNotFoundContractError(f"Exact artifact {kind} file is unavailable")
        try:
            return path.read_bytes()
        except OSError as error:
            raise ArtifactNotFoundContractError(
                f"Exact artifact {kind} file could not be read"
            ) from error

    @staticmethod
    def _validate_manifest_reference(
        manifest: ArtifactManifestV1, reference: ArtifactRef
    ) -> None:
        if manifest.provider != reference.provider:
            raise ArtifactIntegrityContractError("Manifest provider does not match ArtifactRef")
        if manifest.collection != reference.collection:
            raise ArtifactIntegrityContractError("Manifest collection does not match ArtifactRef")
        if manifest.identity != reference.identity:
            raise ArtifactIntegrityContractError("Manifest identity does not match ArtifactRef")
        if manifest.sha256 != reference.artifact_sha256:
            raise ArtifactIntegrityContractError("Manifest content hash does not match ArtifactRef")

    @staticmethod
    def _validate_content(
        content: bytes, manifest: ArtifactManifestV1, reference: ArtifactRef
    ) -> None:
        if len(content) != manifest.byte_count:
            raise ArtifactIntegrityContractError("Artifact byte_count does not match manifest")
        content_sha256 = hashlib.sha256(content).hexdigest()
        if content_sha256 != reference.artifact_sha256 or content_sha256 != manifest.sha256:
            raise ArtifactIntegrityContractError("Artifact bytes do not match the exact SHA-256")

    @staticmethod
    def _validate_redacted_source_url(source_url: str) -> None:
        try:
            parts = urlsplit(source_url)
        except ValueError as error:
            raise ArtifactManifestContractError("source_url is malformed") from error
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            raise ArtifactManifestContractError("source_url must be an absolute HTTP(S) URL")
        if parts.username is not None or parts.password is not None:
            raise ArtifactManifestContractError("source_url must not contain user credentials")
        try:
            query = parse_qsl(parts.query, keep_blank_values=True, strict_parsing=True)
        except ValueError as error:
            raise ArtifactManifestContractError("source_url query is malformed") from error
        for key, value in query:
            if key.lower() in _SENSITIVE_QUERY_KEYS and value != "***":
                raise ArtifactManifestContractError(
                    "source_url contains a sensitive query value that is not redacted"
                )
