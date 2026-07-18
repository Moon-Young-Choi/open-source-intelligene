from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime, timezone

from open_source_intelligene.document import DartDocumentNormalizer
from open_source_intelligene.ingestion.dart import DocumentArchive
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

    result = IngestionPipeline(SnapshotStore(tmp_path)).persist_normalized_document(document, bundle)

    assert "silver" in result.entries.path.parts
    assert "silver" in result.blocks.path.parts
    assert result.reference.archive_sha256 == result.raw.sha256
    first_block = json.loads(result.blocks.path.read_text(encoding="utf-8").splitlines()[0])
    assert first_block["rcept_no"] == document.rcept_no
    assert first_block["archive_sha256"] == result.raw.sha256
    assert first_block["normalizer_version"] == bundle.normalizer_version
