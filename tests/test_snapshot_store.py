from __future__ import annotations

from datetime import datetime, timezone

import pytest

from open_source_intelligene.ingestion.errors import ImmutableArtifactConflict
from open_source_intelligene.ingestion.storage import SnapshotStore


def test_identical_retrieval_reuses_immutable_artifact_and_first_manifest(tmp_path) -> None:
    store = SnapshotStore(tmp_path)
    first = store.put_raw(
        provider="dart",
        collection="documents",
        identity="20240102000001",
        content=b"immutable source bytes",
        suffix=".zip",
        source_url="https://example.test/document.xml?crtfc_key=secret",
        fetched_at=datetime(2024, 1, 2, tzinfo=timezone.utc),
    )
    second = store.put_raw(
        provider="dart",
        collection="documents",
        identity="20240102000001",
        content=b"immutable source bytes",
        suffix=".zip",
        source_url="https://example.test/document.xml?crtfc_key=secret",
        fetched_at=datetime(2024, 1, 3, tzinfo=timezone.utc),
    )

    assert first.path == second.path
    manifest = first.manifest_path.read_text(encoding="utf-8")
    assert "secret" not in manifest
    assert "2024-01-02" in manifest
    assert "2024-01-03" not in manifest


def test_same_identity_and_content_rejects_manifest_contract_drift(tmp_path) -> None:
    store = SnapshotStore(tmp_path)
    common = {
        "provider": "dart",
        "collection": "documents",
        "identity": "20240102000001",
        "content": b"immutable source bytes",
        "suffix": ".zip",
        "source_url": "https://example.test/document.xml?crtfc_key=secret",
        "fetched_at": datetime(2024, 1, 2, tzinfo=timezone.utc),
    }
    store.put_raw(**common, metadata={"source_schema_version": "1.0"})

    with pytest.raises(ImmutableArtifactConflict, match="manifest contract differs"):
        store.put_raw(**common, metadata={"source_schema_version": "2.0"})


def test_store_rejects_timezone_naive_retrieval_time(tmp_path) -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        SnapshotStore(tmp_path).put_raw(
            provider="dart",
            collection="documents",
            identity="20240102000001",
            content=b"immutable source bytes",
            suffix=".zip",
            source_url="https://example.test/document.xml",
            fetched_at=datetime(2024, 1, 2),
        )
