"""Deterministic, immutable output artifacts for one offline dataset build."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass, fields, is_dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Mapping

from ..artifacts import CorpusSourceLockV1, ExactSourceLock, SourceLockV1
from .contracts import DatasetBuildResult, DatasetContractError, ExclusionReason


DATASET_OUTPUT_MANIFEST_SCHEMA_VERSION = 1
_EXPECTED_OUTPUT_NAMES = frozenset(
    {
        "source-lock.json",
        "build-spec.json",
        "examples.jsonl",
        "exclusions.jsonl",
        "quality-summary.json",
        "build-manifest.json",
    }
)


class DatasetOutputContractError(DatasetContractError):
    """A deterministic dataset output is corrupt, ambiguous, or inconsistent."""


@dataclass(frozen=True, slots=True)
class DatasetOutputArtifact:
    """One immutable emitted file and its exact content digest."""

    name: str
    path: Path
    sha256: str
    byte_count: int
    row_count: int | None = None


@dataclass(frozen=True, slots=True)
class PersistedDatasetBuild:
    """Paths and hashes emitted for one deterministic build ID."""

    build_id: str
    directory: Path
    artifacts: tuple[DatasetOutputArtifact, ...]
    manifest: DatasetOutputArtifact


def _canonical_json_bytes(value: object) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def _canonical_json_lines(values: tuple[object, ...]) -> bytes:
    return b"".join(_canonical_json_bytes(value) for value in values)


def _json_value(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: _json_value(getattr(value, item.name))
            for item in fields(value)
        }
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, Enum):
        return _json_value(value.value)
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise DatasetOutputContractError("Dataset JSON mappings require string keys")
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if value is None or isinstance(value, (str, int, bool)):
        return value
    raise DatasetOutputContractError(
        f"Unsupported deterministic dataset value: {type(value)!r}"
    )


def _artifact_record(
    name: str,
    content: bytes,
    *,
    row_count: int | None = None,
) -> dict[str, object]:
    record: dict[str, object] = {
        "name": name,
        "sha256": hashlib.sha256(content).hexdigest(),
        "byte_count": len(content),
    }
    if row_count is not None:
        record["row_count"] = row_count
    return record


class DatasetArtifactWriter:
    """Write a source-locked dataset without timestamps or implicit inputs."""

    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root.expanduser().resolve()

    def write(
        self,
        source_lock: ExactSourceLock,
        result: DatasetBuildResult,
    ) -> PersistedDatasetBuild:
        if not isinstance(source_lock, (SourceLockV1, CorpusSourceLockV1)):
            raise DatasetOutputContractError("Dataset output requires an exact source lock")
        if not isinstance(result, DatasetBuildResult):
            raise DatasetOutputContractError("Dataset output requires DatasetBuildResult")
        if source_lock.lock_id != result.source_lock_id:
            raise DatasetOutputContractError(
                "Dataset result and source lock do not share an exact lock ID"
            )

        build_directory = self.output_root / f"build-{result.build_id[:20]}"
        build_directory.mkdir(parents=True, exist_ok=True)
        unexpected = {
            path.name for path in build_directory.iterdir()
        } - _EXPECTED_OUTPUT_NAMES
        if unexpected:
            raise DatasetOutputContractError(
                f"Dataset build directory contains unexpected files: {sorted(unexpected)}"
            )

        source_lock_bytes = source_lock.canonical_bytes()
        build_spec_bytes = _canonical_json_bytes(result.build_spec.to_mapping())
        example_values = tuple(_json_value(example) for example in result.examples)
        exclusion_values = tuple(_json_value(exclusion) for exclusion in result.exclusions)
        examples_bytes = _canonical_json_lines(example_values)
        exclusions_bytes = _canonical_json_lines(exclusion_values)

        exclusion_counts = Counter(exclusion.reason for exclusion in result.exclusions)
        quality_summary = {
            "schema_version": 1,
            "build_id": result.build_id,
            "source_lock_id": result.source_lock_id,
            "build_spec_id": result.spec_id,
            "calendar_fingerprint": result.calendar_fingerprint,
            "disclosure_count": result.disclosure_count,
            "example_count": len(result.examples),
            "exclusion_count": len(result.exclusions),
            "exclusion_counts": {
                reason.value: exclusion_counts.get(reason, 0)
                for reason in ExclusionReason
            },
        }
        quality_summary_bytes = _canonical_json_bytes(quality_summary)

        payloads = (
            ("source-lock.json", source_lock_bytes, None),
            ("build-spec.json", build_spec_bytes, None),
            ("examples.jsonl", examples_bytes, len(result.examples)),
            ("exclusions.jsonl", exclusions_bytes, len(result.exclusions)),
            ("quality-summary.json", quality_summary_bytes, None),
        )
        output_records = tuple(
            _artifact_record(name, content, row_count=row_count)
            for name, content, row_count in payloads
        )
        manifest_value = {
            "schema_version": DATASET_OUTPUT_MANIFEST_SCHEMA_VERSION,
            "build_id": result.build_id,
            "source_lock_id": result.source_lock_id,
            "build_spec_id": result.spec_id,
            "calendar_fingerprint": result.calendar_fingerprint,
            "outputs": output_records,
        }
        manifest_bytes = _canonical_json_bytes(manifest_value)

        artifacts = tuple(
            self._persist(
                build_directory,
                name,
                content,
                row_count=row_count,
            )
            for name, content, row_count in payloads
        )
        manifest = self._persist(
            build_directory,
            "build-manifest.json",
            manifest_bytes,
        )
        actual_names = {path.name for path in build_directory.iterdir()}
        if actual_names != _EXPECTED_OUTPUT_NAMES:
            raise DatasetOutputContractError(
                "Dataset build directory does not contain the exact output set"
            )
        return PersistedDatasetBuild(
            build_id=result.build_id,
            directory=build_directory,
            artifacts=artifacts,
            manifest=manifest,
        )

    @staticmethod
    def _persist(
        directory: Path,
        name: str,
        content: bytes,
        *,
        row_count: int | None = None,
    ) -> DatasetOutputArtifact:
        path = directory / name
        if path.exists():
            if not path.is_file() or path.is_symlink() or path.read_bytes() != content:
                raise DatasetOutputContractError(
                    f"Immutable dataset output differs on disk: {path}"
                )
        else:
            try:
                with path.open("xb") as output:
                    output.write(content)
                    output.flush()
                    os.fsync(output.fileno())
            except FileExistsError:
                if not path.is_file() or path.is_symlink() or path.read_bytes() != content:
                    raise DatasetOutputContractError(
                        f"Concurrent dataset output differs on disk: {path}"
                    ) from None
        return DatasetOutputArtifact(
            name=name,
            path=path,
            sha256=hashlib.sha256(content).hexdigest(),
            byte_count=len(content),
            row_count=row_count,
        )
