from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime, timezone

from open_source_intelligene.document import DartDocumentNormalizer
from open_source_intelligene.ingestion.dart import (
    DART_DOCUMENT_ROW_SCHEMA_VERSION,
    DocumentArchive,
)
from open_source_intelligene.ingestion.pipeline import IngestionPipeline
from open_source_intelligene.ingestion.storage import SnapshotStore


def _zip_bytes(name: str, content: bytes) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr(name, content)
    return output.getvalue()


def test_pipeline_links_silver_rows_to_the_exact_immutable_raw_archive(tmp_path) -> None:
    archive_bytes = _zip_bytes("main.xml", b"<html><body><p>source text</p></body></html>")
    document = DocumentArchive(
        rcept_no="20240102000001",
        archive=archive_bytes,
        member_names=("main.xml",),
        source_url="https://opendart.fss.or.kr/api/document.xml",
        fetched_at=datetime(2024, 1, 2, tzinfo=timezone.utc),
    )
    bundle = DartDocumentNormalizer().normalize(
        rcept_no=document.rcept_no,
        archive_bytes=document.archive,
    )

    store = SnapshotStore(tmp_path)
    old_raw = store.put_raw(
        provider="dart",
        collection="documents",
        identity=document.rcept_no,
        content=document.archive,
        suffix=".zip",
        source_url=document.source_url,
        fetched_at=document.fetched_at,
    )
    result = IngestionPipeline(store).persist_normalized_document(document, bundle)

    assert "silver" in result.entries.path.parts
    assert "silver" in result.blocks.path.parts
    assert result.reference.archive_sha256 == result.raw.sha256
    assert result.raw.manifest_path != old_raw.manifest_path
    raw_manifest = json.loads(result.raw.manifest_path.read_text(encoding="utf-8"))
    entries_manifest = json.loads(result.entries.manifest_path.read_text(encoding="utf-8"))
    assert f"row-schema-v{DART_DOCUMENT_ROW_SCHEMA_VERSION}" in raw_manifest["identity"]
    assert raw_manifest["metadata"]["query_parameters"] == {
        "rcept_no": document.rcept_no
    }
    assert entries_manifest["metadata"]["raw_sha256"] == result.raw.sha256
    assert (
        entries_manifest["metadata"]["query_fingerprint"]
        == raw_manifest["metadata"]["query_fingerprint"]
    )
    first_block = json.loads(result.blocks.path.read_text(encoding="utf-8").splitlines()[0])
    assert first_block["rcept_no"] == document.rcept_no
    assert first_block["archive_sha256"] == result.raw.sha256
    assert first_block["normalizer_version"] == bundle.normalizer_version
    assert first_block["row_schema_version"] == DART_DOCUMENT_ROW_SCHEMA_VERSION
