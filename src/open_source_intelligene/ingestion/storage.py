"""Immutable local storage for raw API snapshots and normalized companion rows."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, is_dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Iterable, Mapping

from .errors import ImmutableArtifactConflict
from .http import redact_url


_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


@dataclass(frozen=True, slots=True)
class StoredArtifact:
    """A content-addressed artifact and its adjacent provenance manifest."""

    path: Path
    manifest_path: Path
    sha256: str
    byte_count: int


def _json_default(value: object) -> object:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return asdict(value)
    raise TypeError(f"Cannot serialize {type(value)!r} to JSON")


class SnapshotStore:
    """Persist source bytes once; never overwrite a path with different content."""

    def __init__(self, data_root: Path) -> None:
        self.data_root = data_root.expanduser().resolve()

    def put_raw(
        self,
        *,
        provider: str,
        collection: str,
        identity: str,
        content: bytes,
        suffix: str,
        source_url: str,
        fetched_at: datetime,
        metadata: Mapping[str, object] | None = None,
    ) -> StoredArtifact:
        """Store exact source bytes with a content hash and safe source URL."""

        return self._put(
            zone="raw",
            provider=provider,
            collection=collection,
            identity=identity,
            content=content,
            suffix=suffix,
            source_url=source_url,
            fetched_at=fetched_at,
            metadata=metadata,
        )

    def put_json_lines(
        self,
        *,
        provider: str,
        collection: str,
        identity: str,
        rows: Iterable[object],
        source_url: str,
        fetched_at: datetime,
        metadata: Mapping[str, object] | None = None,
        zone: str = "bronze",
    ) -> StoredArtifact:
        """Store a deterministic derived JSONL file under ``data/<zone>``."""

        lines = [
            json.dumps(row, ensure_ascii=False, sort_keys=True, default=_json_default)
            for row in rows
        ]
        content = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
        return self._put(
            zone=zone,
            provider=provider,
            collection=collection,
            identity=identity,
            content=content,
            suffix=".jsonl",
            source_url=source_url,
            fetched_at=fetched_at,
            metadata=metadata,
        )

    def _put(
        self,
        *,
        zone: str,
        provider: str,
        collection: str,
        identity: str,
        content: bytes,
        suffix: str,
        source_url: str,
        fetched_at: datetime,
        metadata: Mapping[str, object] | None,
    ) -> StoredArtifact:
        safe_parts = (zone, provider, collection, identity)
        if any(not _SAFE_ID.fullmatch(part) for part in safe_parts):
            raise ValueError(f"Unsafe snapshot path components: {safe_parts!r}")
        if not suffix.startswith("."):
            raise ValueError("Artifact suffix must start with a period")
        if fetched_at.tzinfo is None or fetched_at.utcoffset() is None:
            raise ValueError("Artifact fetched_at must be timezone-aware")

        digest = hashlib.sha256(content).hexdigest()
        directory = self.data_root.joinpath(zone, provider, collection)
        # Keep on-disk names compact: the Windows workspace path can already be
        # long, while identity and provenance remain complete in the manifest.
        filename = f"{digest[:20]}{suffix}"
        path = directory / filename
        manifest_key = hashlib.sha256(f"{identity}\0{digest}".encode("utf-8")).hexdigest()[:20]
        manifest_path = directory / f"{manifest_key}.manifest.json"
        directory.mkdir(parents=True, exist_ok=True)

        self._write_immutable(path, content)
        manifest = {
            "schema_version": 1,
            "provider": provider,
            "collection": collection,
            "identity": identity,
            "sha256": digest,
            "byte_count": len(content),
            "source_url": redact_url(source_url),
            "fetched_at": fetched_at.isoformat(),
            "metadata": dict(metadata or {}),
        }
        self._write_manifest_once(
            manifest_path,
            (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8"),
        )
        return StoredArtifact(path=path, manifest_path=manifest_path, sha256=digest, byte_count=len(content))

    @staticmethod
    def _write_immutable(path: Path, content: bytes) -> None:
        if path.exists():
            if path.read_bytes() != content:
                raise ImmutableArtifactConflict(f"Immutable artifact differs on disk: {path}")
            return

        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            temporary.write(content)
            temporary_path = Path(temporary.name)
        try:
            os.replace(temporary_path, path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    @staticmethod
    def _write_manifest_once(path: Path, content: bytes) -> None:
        """Keep the first retrieval provenance for a content-addressed object.

        Re-fetching identical source bytes is normal.  Its later ``fetched_at``
        must not make an immutable content record look corrupt or overwrite its
        original provenance.
        """

        if path.exists():
            try:
                existing_manifest = json.loads(path.read_text(encoding="utf-8"))
                candidate_manifest = json.loads(content.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ImmutableArtifactConflict(
                    f"Immutable artifact manifest is not valid JSON: {path}"
                ) from error
            if not isinstance(existing_manifest, dict) or not isinstance(
                candidate_manifest, dict
            ):
                raise ImmutableArtifactConflict(
                    f"Immutable artifact manifest is not a JSON object: {path}"
                )
            existing_fetched_at = existing_manifest.pop("fetched_at", None)
            candidate_fetched_at = candidate_manifest.pop("fetched_at", None)
            if (
                existing_fetched_at is None
                or candidate_fetched_at is None
                or existing_manifest != candidate_manifest
            ):
                raise ImmutableArtifactConflict(
                    f"Immutable artifact manifest contract differs on disk: {path}"
                )
            return
        SnapshotStore._write_immutable(path, content)
