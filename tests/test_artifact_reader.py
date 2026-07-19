from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from open_source_intelligene.artifacts import (
    ArtifactDuplicateJsonKeyError,
    ArtifactFloatJsonValueError,
    ArtifactIntegrityContractError,
    ArtifactJsonContractError,
    ArtifactManifestContractError,
    ArtifactNotFoundContractError,
    ArtifactRef,
    ArtifactReferenceContractError,
    ArtifactRegistryContractError,
    PersistedArtifactReader,
    parse_strict_json,
    parse_strict_json_lines,
)
from open_source_intelligene.ingestion.storage import SnapshotStore, StoredArtifact


def _artifact_ref(
    artifact: StoredArtifact,
    *,
    zone: str,
    provider: str,
    collection: str,
    identity: str,
) -> ArtifactRef:
    return ArtifactRef(
        zone=zone,
        provider=provider,
        collection=collection,
        identity=identity,
        artifact_sha256=artifact.sha256,
        manifest_sha256=hashlib.sha256(artifact.manifest_path.read_bytes()).hexdigest(),
    )


def _write_manual_artifact(
    root: Path,
    *,
    content: bytes = b'{"page":1}',
    identity: str = "kospi-20240102-schema-v1.0-page-0001",
    manifest_changes: dict[str, object] | None = None,
) -> ArtifactRef:
    artifact_sha256 = hashlib.sha256(content).hexdigest()
    directory = root / "raw" / "fsc" / "stock_price_pages"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{artifact_sha256[:20]}.json").write_bytes(content)
    manifest: dict[str, object] = {
        "schema_version": 1,
        "provider": "fsc",
        "collection": "stock_price_pages",
        "identity": identity,
        "sha256": artifact_sha256,
        "byte_count": len(content),
        "source_url": "https://example.test/prices?serviceKey=%2A%2A%2A&pageNo=1",
        "fetched_at": "2024-01-03T04:00:00+00:00",
        "metadata": {"page_number": 1},
    }
    manifest.update(manifest_changes or {})
    manifest_bytes = (
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")
    manifest_key = hashlib.sha256(f"{identity}\0{artifact_sha256}".encode()).hexdigest()[:20]
    (directory / f"{manifest_key}.manifest.json").write_bytes(manifest_bytes)
    return ArtifactRef(
        zone="raw",
        provider="fsc",
        collection="stock_price_pages",
        identity=identity,
        artifact_sha256=artifact_sha256,
        manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
    )


@pytest.mark.parametrize(
    "identity",
    ["kospi-20240102-page-0001", "kospi-20240102-schema-v1.0-page-0001"],
)
def test_reader_resolves_old_and_schema_versioned_v1_identities_exactly(
    tmp_path: Path, identity: str
) -> None:
    stored = SnapshotStore(tmp_path).put_raw(
        provider="fsc",
        collection="stock_price_pages",
        identity=identity,
        content=b'{"page":1}',
        suffix=".json",
        source_url="https://example.test/prices?serviceKey=synthetic-key&pageNo=1",
        fetched_at=datetime(2024, 1, 3, 4, tzinfo=timezone.utc),
    )
    reference = _artifact_ref(
        stored,
        zone="raw",
        provider="fsc",
        collection="stock_price_pages",
        identity=identity,
    )

    reader = PersistedArtifactReader(tmp_path)
    resolved = reader.resolve(reference)

    assert resolved.reference == reference
    assert resolved.manifest.schema_version == 1
    assert resolved.manifest.fetched_at.utcoffset() is not None
    assert reader.read_json(resolved) == {"page": 1}
    assert "synthetic-key" not in resolved.manifest.source_url


def test_reader_builds_reference_only_from_an_explicit_manifest_path(tmp_path: Path) -> None:
    identity = "kospi-20240102-schema-v1.0-page-0001"
    stored = SnapshotStore(tmp_path).put_raw(
        provider="fsc",
        collection="stock_price_pages",
        identity=identity,
        content=b'{"page":1}',
        suffix=".json",
        source_url="https://example.test/prices?serviceKey=synthetic-key",
        fetched_at=datetime(2024, 1, 3, 4, tzinfo=timezone.utc),
    )

    reference = PersistedArtifactReader(tmp_path).reference_from_manifest_path(
        stored.manifest_path
    )

    assert reference == _artifact_ref(
        stored,
        zone="raw",
        provider="fsc",
        collection="stock_price_pages",
        identity=identity,
    )


def test_reader_rejects_an_explicit_manifest_outside_data_root(
    tmp_path: Path,
) -> None:
    outside = tmp_path.parent / "outside.manifest.json"
    outside.write_text("{}", encoding="utf-8")

    with pytest.raises(ArtifactReferenceContractError, match="inside"):
        PersistedArtifactReader(tmp_path).reference_from_manifest_path(outside)


def test_reader_restores_registered_jsonl_object_rows(tmp_path: Path) -> None:
    identity = "kospi-20240102-schema-v1.0-provenance"
    stored = SnapshotStore(tmp_path).put_json_lines(
        provider="fsc",
        collection="market_bars",
        identity=identity,
        rows=({"ticker": "000001", "close": "100"}, {"ticker": "000002", "close": "200"}),
        source_url="https://example.test/prices?serviceKey=synthetic-key",
        fetched_at=datetime(2024, 1, 3, 4, tzinfo=timezone.utc),
    )
    reference = _artifact_ref(
        stored,
        zone="bronze",
        provider="fsc",
        collection="market_bars",
        identity=identity,
    )

    rows = PersistedArtifactReader(tmp_path).read_json_lines(
        PersistedArtifactReader(tmp_path).resolve(reference)
    )

    assert tuple(row["ticker"] for row in rows) == ("000001", "000002")


def test_reader_never_substitutes_an_existing_newer_identity(tmp_path: Path) -> None:
    identity = "kospi-20240102-schema-v1.0-page-0001"
    stored = SnapshotStore(tmp_path).put_raw(
        provider="fsc",
        collection="stock_price_pages",
        identity=identity,
        content=b'{"page":1}',
        suffix=".json",
        source_url="https://example.test/prices?serviceKey=synthetic-key",
        fetched_at=datetime(2024, 1, 3, 4, tzinfo=timezone.utc),
    )
    exact = _artifact_ref(
        stored,
        zone="raw",
        provider="fsc",
        collection="stock_price_pages",
        identity=identity,
    )
    missing_old_identity = ArtifactRef(
        zone=exact.zone,
        provider=exact.provider,
        collection=exact.collection,
        identity="kospi-20240102-page-0001",
        artifact_sha256=exact.artifact_sha256,
        manifest_sha256=exact.manifest_sha256,
    )

    with pytest.raises(ArtifactNotFoundContractError):
        PersistedArtifactReader(tmp_path).resolve(missing_old_identity)


def test_reader_does_not_guess_an_alternate_content_suffix(tmp_path: Path) -> None:
    reference = _write_manual_artifact(tmp_path)
    expected = (
        tmp_path
        / "raw"
        / "fsc"
        / "stock_price_pages"
        / f"{reference.artifact_sha256[:20]}.json"
    )
    alternate = expected.with_suffix(".jsonl")
    expected.replace(alternate)

    with pytest.raises(ArtifactNotFoundContractError):
        PersistedArtifactReader(tmp_path).resolve(reference)


def test_reader_rejects_wrong_exact_manifest_hash(tmp_path: Path) -> None:
    reference = _write_manual_artifact(tmp_path)
    wrong_hash = "0" * 64 if reference.manifest_sha256 != "0" * 64 else "1" * 64
    mismatched = ArtifactRef(
        zone=reference.zone,
        provider=reference.provider,
        collection=reference.collection,
        identity=reference.identity,
        artifact_sha256=reference.artifact_sha256,
        manifest_sha256=wrong_hash,
    )

    with pytest.raises(ArtifactIntegrityContractError):
        PersistedArtifactReader(tmp_path).resolve(mismatched)


def test_reader_rejects_content_corruption_even_when_length_is_unchanged(tmp_path: Path) -> None:
    reference = _write_manual_artifact(tmp_path)
    content_path = (
        tmp_path
        / "raw"
        / "fsc"
        / "stock_price_pages"
        / f"{reference.artifact_sha256[:20]}.json"
    )
    content_path.write_bytes(b'{"page":2}')

    with pytest.raises(ArtifactIntegrityContractError):
        PersistedArtifactReader(tmp_path).resolve(reference)


def test_reader_rechecks_content_after_resolution(tmp_path: Path) -> None:
    reference = _write_manual_artifact(tmp_path)
    reader = PersistedArtifactReader(tmp_path)
    resolved = reader.resolve(reference)
    resolved.content_path.write_bytes(b'{"page":2}')

    with pytest.raises(ArtifactIntegrityContractError):
        reader.read_bytes(resolved)


@pytest.mark.parametrize(
    ("manifest_changes", "error_type"),
    [
        ({"schema_version": 2}, ArtifactManifestContractError),
        ({"fetched_at": "2024-01-03T04:00:00"}, ArtifactManifestContractError),
        (
            {"source_url": "https://example.test/prices?serviceKey=unredacted"},
            ArtifactManifestContractError,
        ),
        ({"byte_count": 999}, ArtifactIntegrityContractError),
        ({"provider": "dart"}, ArtifactIntegrityContractError),
    ],
)
def test_reader_fails_closed_on_manifest_contract_drift(
    tmp_path: Path,
    manifest_changes: dict[str, object],
    error_type: type[Exception],
) -> None:
    reference = _write_manual_artifact(tmp_path, manifest_changes=manifest_changes)

    with pytest.raises(error_type):
        PersistedArtifactReader(tmp_path).resolve(reference)


def test_reader_rejects_unregistered_provider_collection_zone(tmp_path: Path) -> None:
    reference = ArtifactRef(
        zone="bronze",
        provider="fsc",
        collection="stock_price_pages",
        identity="kospi-20240102-page-0001",
        artifact_sha256="0" * 64,
        manifest_sha256="1" * 64,
    )

    with pytest.raises(ArtifactRegistryContractError):
        PersistedArtifactReader(tmp_path).resolve(reference)


@pytest.mark.parametrize(
    "changes",
    [
        {"zone": "../raw"},
        {"identity": "../../latest"},
        {"artifact_sha256": "abc123"},
        {"manifest_sha256": "A" * 64},
    ],
)
def test_artifact_ref_requires_safe_components_and_full_hashes(changes: dict[str, str]) -> None:
    values = {
        "zone": "raw",
        "provider": "fsc",
        "collection": "stock_price_pages",
        "identity": "kospi-20240102-page-0001",
        "artifact_sha256": "0" * 64,
        "manifest_sha256": "1" * 64,
    }
    values.update(changes)

    with pytest.raises(ArtifactReferenceContractError):
        ArtifactRef(**values)


@pytest.mark.parametrize(
    "content",
    [
        '{"outer":{"field":1,"field":2}}',
        '{"value":1.0}',
        '{"value":1e2}',
        '{"value":NaN}',
    ],
)
def test_strict_json_rejects_duplicate_keys_floats_and_constants(content: str) -> None:
    with pytest.raises((ArtifactDuplicateJsonKeyError, ArtifactFloatJsonValueError)):
        parse_strict_json(content)


def test_strict_json_accepts_integers_and_decimal_strings() -> None:
    assert parse_strict_json('{"count":1,"price":"1.25"}') == {
        "count": 1,
        "price": "1.25",
    }


@pytest.mark.parametrize(
    ("content", "error_type"),
    [
        ('{"ticker":"000001","ticker":"000002"}\n', ArtifactDuplicateJsonKeyError),
        ('{"price":1.25}\n', ArtifactFloatJsonValueError),
        ('{"ticker":"000001"}\n\n', ArtifactJsonContractError),
        ('["not-an-object"]\n', ArtifactJsonContractError),
    ],
)
def test_strict_json_lines_rejects_ambiguous_or_non_object_rows(
    content: str, error_type: type[Exception]
) -> None:
    with pytest.raises(error_type):
        parse_strict_json_lines(content)
