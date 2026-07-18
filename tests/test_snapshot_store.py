from __future__ import annotations

from datetime import datetime, timezone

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
