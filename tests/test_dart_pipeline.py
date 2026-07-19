from __future__ import annotations

import json
from datetime import date, datetime, timezone

from open_source_intelligene.ingestion.dart import (
    DART_CORP_CODE_ROW_SCHEMA_VERSION,
    DART_DISCLOSURE_INDEX_ROW_SCHEMA_VERSION,
    CorpCodeSnapshot,
    DisclosurePage,
)
from open_source_intelligene.ingestion.models import CorpCode, DisclosureRecord
from open_source_intelligene.ingestion.pipeline import IngestionPipeline
from open_source_intelligene.ingestion.storage import SnapshotStore


FETCHED_AT = datetime(2024, 1, 3, tzinfo=timezone.utc)
SOURCE_URL = "https://opendart.fss.or.kr/api/list.json"


def _manifest(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _disclosure_page(corporate_class: str, *, secret: str) -> DisclosurePage:
    return DisclosurePage(
        records=(
            DisclosureRecord(
                rcept_no="20240102000001",
                receipt_date=date(2024, 1, 2),
                corp_code="00126380",
                corp_name="Issuer",
                stock_code="005930",
                report_name="Filing",
                corporate_class=corporate_class,
                filer_name="Issuer",
                remarks=None,
            ),
        ),
        page_number=1,
        total_pages=1,
        query_parameters={
            "crtfc_key": secret,
            "bgn_de": "20240101",
            "end_de": "20240102",
            "last_reprt_at": "N",
            "corp_code": "00126380",
            "corp_cls": corporate_class,
            "pblntf_ty": "A",
            "sort": "date",
            "sort_mth": "asc",
            "page_no": 1,
            "page_count": 100,
        },
        raw_response=b'{"status":"000","list":[]}',
        source_url=SOURCE_URL,
        fetched_at=FETCHED_AT,
    )


def test_corp_code_raw_and_bronze_share_schema_query_and_raw_provenance(tmp_path) -> None:
    snapshot = CorpCodeSnapshot(
        records=(
            CorpCode(
                corp_code="00126380",
                corp_name="Issuer",
                stock_code="005930",
                modify_date=date(2024, 1, 2),
            ),
        ),
        archive=b"canonical-corp-code-archive",
        source_url="https://opendart.fss.or.kr/api/corpCode.xml",
        fetched_at=FETCHED_AT,
        query_parameters={"crtfc_key": "must-not-persist"},
    )

    result = IngestionPipeline(SnapshotStore(tmp_path)).persist_corp_codes(snapshot)

    raw_manifest = _manifest(result.raw.manifest_path)
    assert result.normalized is not None
    bronze_manifest = _manifest(result.normalized.manifest_path)
    assert f"row-schema-v{DART_CORP_CODE_ROW_SCHEMA_VERSION}" in raw_manifest["identity"]
    assert raw_manifest["metadata"]["row_schema_version"] == "1.0"
    assert raw_manifest["metadata"]["query_parameters"] == {}
    assert (
        bronze_manifest["metadata"]["query_fingerprint"]
        == raw_manifest["metadata"]["query_fingerprint"]
    )
    assert bronze_manifest["metadata"]["raw_sha256"] == result.raw.sha256
    assert raw_manifest["metadata"]["raw_response_sha256"] == result.raw.sha256
    first_row = json.loads(result.normalized.path.read_text(encoding="utf-8").splitlines()[0])
    assert first_row["row_schema_version"] == DART_CORP_CODE_ROW_SCHEMA_VERSION
    assert "must-not-persist" not in result.raw.manifest_path.read_text(encoding="utf-8")


def test_disclosure_identity_fingerprints_every_filter_and_links_companions(tmp_path) -> None:
    pipeline = IngestionPipeline(SnapshotStore(tmp_path))
    kospi = pipeline.persist_disclosure_page(
        _disclosure_page("Y", secret="must-not-persist")
    )
    kosdaq = pipeline.persist_disclosure_page(
        _disclosure_page("K", secret="different-secret")
    )

    kospi_raw = _manifest(kospi.raw.manifest_path)
    kosdaq_raw = _manifest(kosdaq.raw.manifest_path)
    assert kospi.raw.path == kosdaq.raw.path
    assert kospi.raw.manifest_path != kosdaq.raw.manifest_path
    assert kospi_raw["identity"] != kosdaq_raw["identity"]
    assert "20240101-20240102-page-0001" in kospi_raw["identity"]
    assert f"row-schema-v{DART_DISCLOSURE_INDEX_ROW_SCHEMA_VERSION}" in kospi_raw["identity"]
    assert kospi_raw["metadata"]["query_parameters"]["corp_cls"] == "Y"
    assert kosdaq_raw["metadata"]["query_parameters"]["corp_cls"] == "K"
    assert kospi_raw["metadata"]["query_parameters"]["corp_code"] == "00126380"
    assert kospi_raw["metadata"]["query_parameters"]["pblntf_ty"] == "A"
    assert "crtfc_key" not in kospi_raw["metadata"]["query_parameters"]

    assert kospi.normalized is not None
    kospi_bronze = _manifest(kospi.normalized.manifest_path)
    assert kospi_bronze["metadata"]["raw_sha256"] == kospi.raw.sha256
    assert (
        kospi_bronze["metadata"]["query_fingerprint"]
        == kospi_raw["metadata"]["query_fingerprint"]
    )
    first_row = json.loads(kospi.normalized.path.read_text(encoding="utf-8").splitlines()[0])
    assert first_row["row_schema_version"] == DART_DISCLOSURE_INDEX_ROW_SCHEMA_VERSION
    assert "must-not-persist" not in kospi.raw.manifest_path.read_text(encoding="utf-8")
