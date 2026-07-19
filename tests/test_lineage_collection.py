from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import pytest

from open_source_intelligene.artifacts import (
    ArtifactRef,
    CorpusSourceLockV1,
    DartDisclosurePageLock,
    DartDocumentLock,
    DartQueryBatchLock,
    FscSnapshotLock,
    PersistedArtifactReader,
    canonical_query_fingerprint,
)
from open_source_intelligene.evaluation import (
    CorrectionFamilyAssignment,
    CorrectionFamilyRegistry,
    CorrectionLineageCollector,
    CorrectionLineageLockV1,
    EvaluationContractError,
)
from open_source_intelligene.evaluation.lineage_cli import main as lineage_main
from open_source_intelligene.ingestion.dart_lineage import DartCorrectionFamilyClient
from open_source_intelligene.ingestion.http import HttpResponse
from open_source_intelligene.ingestion.models import DisclosureRecord
from open_source_intelligene.ingestion.pipeline import IngestionPipeline
from open_source_intelligene.ingestion.storage import SnapshotStore


ORIGINAL = "20240105800001"
CORRECTION = "20240105800002"
UNSELECTED_CORRECTION = "20240105800003"
MISSING_INDEX = "20240105800004"
DISCLOSURE_DATE = date(2024, 1, 5)


def _digest(marker: str) -> str:
    return hashlib.sha256(marker.encode()).hexdigest()


def _ref(
    zone: str,
    provider: str,
    collection: str,
    identity: str,
    marker: str,
) -> ArtifactRef:
    return ArtifactRef(
        zone=zone,
        provider=provider,
        collection=collection,
        identity=identity,
        artifact_sha256=_digest(f"artifact-{marker}"),
        manifest_sha256=_digest(f"manifest-{marker}"),
    )


def _query_batch(corporate_class: str) -> DartQueryBatchLock:
    query = {
        "bgn_de": "20240105",
        "end_de": "20240105",
        "corp_cls": corporate_class,
        "page_count": 100,
    }
    fingerprint = canonical_query_fingerprint(query)
    identity = (
        f"index-20240105-20240105-{corporate_class.lower()}-"
        f"q{fingerprint[:16]}-page-0001-schema-v1.0"
    )
    page = DartDisclosurePageLock(
        page_number=1,
        total_pages=1,
        query_fingerprint=fingerprint,
        raw=_ref(
            "raw",
            "dart",
            "disclosure_index",
            identity,
            f"{corporate_class}-raw",
        ),
        normalized=_ref(
            "bronze",
            "dart",
            "disclosure_index",
            identity,
            f"{corporate_class}-normalized",
        ),
    )
    return DartQueryBatchLock(
        start_date=DISCLOSURE_DATE,
        end_date=DISCLOSURE_DATE,
        corporate_class=corporate_class,
        query_fingerprint=fingerprint,
        pages=(page,),
    )


def _document(rcept_no: str) -> DartDocumentLock:
    silver_identity = f"{rcept_no}-{'a' * 16}-v0.2-schema-v1.0"
    return DartDocumentLock(
        rcept_no=rcept_no,
        raw=_ref(
            "raw",
            "dart",
            "documents",
            f"{rcept_no}-schema-v1.0",
            f"{rcept_no}-raw",
        ),
        entries=_ref(
            "silver",
            "dart",
            "document_entries",
            silver_identity,
            f"{rcept_no}-entries",
        ),
        blocks=_ref(
            "silver",
            "dart",
            "document_blocks",
            silver_identity,
            f"{rcept_no}-blocks",
        ),
    )


def _fsc_snapshot(market: str, trade_date: date) -> FscSnapshotLock:
    prefix = f"{market.lower()}-{trade_date:%Y%m%d}-schema-v1.0"
    identity = f"{prefix}-{_digest(f'{market}-{trade_date}')[:16]}"
    return FscSnapshotLock(
        trade_date=trade_date,
        market=market,
        row_count=1,
        source_schema_version="1.0",
        price_basis="provider_reported_unadjusted_nominal_ohlc",
        raw_pages=(
            _ref(
                "raw",
                "fsc",
                "stock_price_pages",
                f"{prefix}-page-0001",
                f"{market}-{trade_date}-raw",
            ),
        ),
        market_bars=_ref(
            "bronze",
            "fsc",
            "market_bars",
            identity,
            f"{market}-{trade_date}-bars",
        ),
        instrument_observations=_ref(
            "bronze",
            "fsc",
            "instrument_observations",
            identity,
            f"{market}-{trade_date}-instruments",
        ),
    )


def _corpus_lock(*, include_missing_index_document: bool = False) -> CorpusSourceLockV1:
    documents = [_document(ORIGINAL), _document(CORRECTION)]
    if include_missing_index_document:
        documents.append(_document(MISSING_INDEX))
    market_dates = (date(2024, 1, 5), date(2024, 1, 8))
    return CorpusSourceLockV1(
        corpus_plan_id="c" * 64,
        disclosure_start=DISCLOSURE_DATE,
        disclosure_end=DISCLOSURE_DATE,
        market_start=market_dates[0],
        market_end=market_dates[-1],
        dart_query_batches=(_query_batch("Y"), _query_batch("K")),
        dart_documents=tuple(documents),
        fsc_snapshots=tuple(
            _fsc_snapshot(market, trade_date)
            for trade_date in market_dates
            for market in ("KOSPI", "KOSDAQ")
        ),
    )


def _disclosure(rcept_no: str, *, correction: bool) -> DisclosureRecord:
    return DisclosureRecord(
        rcept_no=rcept_no,
        receipt_date=DISCLOSURE_DATE,
        corp_code="00146232",
        corp_name="ANONYMISED_ISSUER",
        stock_code="000001",
        report_name="[\uae30\uc7ac\uc815\uc815] filing" if correction else "filing",
        corporate_class="Y",
        filer_name="ANONYMISED_ISSUER",
        remarks="\uc815" if correction else None,
    )


def _full_index_disclosures() -> tuple[DisclosureRecord, ...]:
    return (
        _disclosure(ORIGINAL, correction=False),
        _disclosure(CORRECTION, correction=True),
        _disclosure(UNSELECTED_CORRECTION, correction=True),
    )


def _family_html() -> bytes:
    return f"""
    <html><body><select id="family">
      <option value="rcpNo={ORIGINAL}">untrusted original</option>
      <option value="rcpNo={CORRECTION}">untrusted correction</option>
    </select></body></html>
    """.encode()


class _Transport:
    def __init__(self, body: bytes) -> None:
        self.body = body
        self.calls: list[Mapping[str, str | int | None]] = []

    def get(self, url: str, *, params=None, headers=None, timeout_seconds=30.0):
        self.calls.append(dict(params or {}))
        return HttpResponse(url, 200, {}, self.body)


class _SourceLoader:
    def __init__(self, disclosures: tuple[DisclosureRecord, ...]) -> None:
        self._disclosures = disclosures

    def load_corpus(self, _source_lock: CorpusSourceLockV1):
        return SimpleNamespace(disclosures=self._disclosures)


def _collector(
    tmp_path,
    transport: _Transport,
    *,
    disclosures: tuple[DisclosureRecord, ...] | None = None,
) -> CorrectionLineageCollector:
    reader = PersistedArtifactReader(tmp_path)
    collector = CorrectionLineageCollector(
        client=DartCorrectionFamilyClient(transport=transport),
        pipeline=IngestionPipeline(SnapshotStore(tmp_path)),
        reader=reader,
    )
    collector._source_loader = _SourceLoader(  # noqa: SLF001 - isolate scope logic
        disclosures or _full_index_disclosures()
    )
    return collector


def test_collector_calls_viewer_only_for_marked_retained_receipts(tmp_path) -> None:
    transport = _Transport(_family_html())
    result = _collector(tmp_path, transport).collect(
        _corpus_lock(),
        retained_rcept_nos=(ORIGINAL, CORRECTION),
        maximum_requests=1,
        maximum_raw_bytes=10_000,
    )

    assert transport.calls == [{"rcpNo": CORRECTION}]
    assert tuple(item.rcept_no for item in result.registry.assignments) == (
        ORIGINAL,
        CORRECTION,
    )
    assert result.registry.family_for(ORIGINAL) == result.registry.family_for(CORRECTION)
    assert result.external_requests_this_run == 1


@pytest.mark.parametrize(
    ("scope", "message"),
    [
        ((), "non-empty"),
        ((CORRECTION, ORIGINAL), "uniquely sorted"),
        ((ORIGINAL, ORIGINAL), "uniquely sorted"),
        (("invalid",), "invalid"),
    ],
)
def test_collector_rejects_noncanonical_retained_scope_before_viewer(
    tmp_path,
    scope: tuple[str, ...],
    message: str,
) -> None:
    transport = _Transport(_family_html())

    with pytest.raises(EvaluationContractError, match=message):
        _collector(tmp_path, transport).collect(
            _corpus_lock(),
            retained_rcept_nos=scope,
            maximum_requests=10,
            maximum_raw_bytes=10_000,
        )

    assert transport.calls == []


def test_collector_rejects_scope_without_successful_document_before_viewer(
    tmp_path,
) -> None:
    transport = _Transport(_family_html())

    with pytest.raises(EvaluationContractError, match="successful document"):
        _collector(tmp_path, transport).collect(
            _corpus_lock(),
            retained_rcept_nos=(UNSELECTED_CORRECTION,),
            maximum_requests=1,
            maximum_raw_bytes=10_000,
        )

    assert transport.calls == []


def test_collector_rejects_successful_document_absent_from_locked_index(
    tmp_path,
) -> None:
    transport = _Transport(_family_html())

    with pytest.raises(EvaluationContractError, match="exact locked DART index"):
        _collector(tmp_path, transport).collect(
            _corpus_lock(include_missing_index_document=True),
            retained_rcept_nos=(MISSING_INDEX,),
            maximum_requests=1,
            maximum_raw_bytes=10_000,
        )

    assert transport.calls == []


def test_collector_reuses_exact_scoped_lock_without_viewer_call(tmp_path) -> None:
    initial = _collector(tmp_path, _Transport(_family_html())).collect(
        _corpus_lock(),
        retained_rcept_nos=(ORIGINAL, CORRECTION),
        maximum_requests=1,
        maximum_raw_bytes=10_000,
    )
    reuse_transport = _Transport(b"must not be read")

    reused = _collector(tmp_path, reuse_transport).collect(
        _corpus_lock(),
        retained_rcept_nos=(ORIGINAL, CORRECTION),
        maximum_requests=1,
        maximum_raw_bytes=10_000,
        existing_lock=initial.source_lock,
    )

    assert reuse_transport.calls == []
    assert reused.registry.registry_id == initial.registry.registry_id
    assert reused.external_requests_this_run == 0


def test_collector_applies_raw_byte_budget_to_existing_lock(tmp_path) -> None:
    initial = _collector(tmp_path, _Transport(_family_html())).collect(
        _corpus_lock(),
        retained_rcept_nos=(ORIGINAL, CORRECTION),
        maximum_requests=1,
        maximum_raw_bytes=10_000,
    )
    reuse_transport = _Transport(b"must not be read")

    with pytest.raises(EvaluationContractError, match="admitted-byte budget"):
        _collector(tmp_path, reuse_transport).collect(
            _corpus_lock(),
            retained_rcept_nos=(ORIGINAL, CORRECTION),
            maximum_requests=1,
            maximum_raw_bytes=1,
            existing_lock=initial.source_lock,
        )

    assert reuse_transport.calls == []


def test_lineage_cli_derives_scope_from_strict_dataset_and_checks_source_lock(
    tmp_path,
    monkeypatch,
) -> None:
    source_lock = _corpus_lock()
    build_id = "a" * 64
    manifest_sha256 = "b" * 64
    restored = SimpleNamespace(
        source_lock=source_lock,
        result=SimpleNamespace(
            examples=(
                SimpleNamespace(rcept_no=CORRECTION),
                SimpleNamespace(rcept_no=ORIGINAL),
            )
        ),
        build_id=build_id,
        manifest_sha256=manifest_sha256,
    )
    reader_calls = []

    class _DatasetReader:
        def __init__(self, output_root) -> None:
            reader_calls.append(output_root)

        def read(self, **kwargs):
            reader_calls.append(kwargs)
            return restored

    collected = {}

    class _Collector:
        def __init__(self, **_kwargs) -> None:
            pass

        def collect(self, supplied_source_lock, **kwargs):
            collected["source_lock"] = supplied_source_lock
            collected.update(kwargs)
            lineage_lock = CorrectionLineageLockV1(source_lock.lock_id, ())
            registry = CorrectionFamilyRegistry(
                lineage_source_sha256=lineage_lock.lock_id,
                derivation_policy_id=(
                    "official-dart-family-select-plus-corpus-singletons/v1"
                ),
                assignments=(
                    CorrectionFamilyAssignment(ORIGINAL, "d" * 64),
                    CorrectionFamilyAssignment(CORRECTION, "d" * 64),
                ),
            )
            return SimpleNamespace(
                source_lock=lineage_lock,
                registry=registry,
                summary={"schema_version": 1},
                external_requests_this_run=0,
            )

    monkeypatch.setattr(
        "open_source_intelligene.evaluation.lineage_cli.DatasetArtifactReader",
        _DatasetReader,
    )
    monkeypatch.setattr(
        "open_source_intelligene.evaluation.lineage_cli.CorrectionLineageCollector",
        _Collector,
    )
    source_lock_path = tmp_path / "source-lock.json"
    source_lock_path.write_bytes(source_lock.canonical_bytes())
    lineage_output = tmp_path / "lineage-lock.json"
    summary_output = tmp_path / "summary.json"

    lineage_main(
        [
            "--source-lock",
            str(source_lock_path),
            "--data-root",
            str(tmp_path / "data"),
            "--dataset-output-root",
            str(tmp_path / "processed"),
            "--dataset-build-id",
            build_id,
            "--dataset-manifest-sha256",
            manifest_sha256,
            "--maximum-requests",
            "1",
            "--maximum-raw-bytes",
            "10000",
            "--lineage-lock-output",
            str(lineage_output),
            "--summary-output",
            str(summary_output),
        ]
    )

    assert reader_calls[-1] == {
        "expected_build_id": build_id,
        "expected_manifest_sha256": manifest_sha256,
    }
    assert collected["source_lock"] == source_lock
    assert collected["retained_rcept_nos"] == (ORIGINAL, CORRECTION)
    assert summary_output.read_text(encoding="utf-8").endswith("\n")

    mismatched_path = tmp_path / "mismatched-source-lock.json"
    mismatched_path.write_bytes(
        replace(source_lock, corpus_plan_id="e" * 64).canonical_bytes()
    )
    with pytest.raises(EvaluationContractError, match="differs"):
        lineage_main(
            [
                "--source-lock",
                str(mismatched_path),
                "--data-root",
                str(tmp_path / "other-data"),
                "--dataset-output-root",
                str(tmp_path / "processed"),
                "--dataset-build-id",
                build_id,
                "--dataset-manifest-sha256",
                manifest_sha256,
                "--maximum-requests",
                "1",
                "--maximum-raw-bytes",
                "10000",
                "--lineage-lock-output",
                str(tmp_path / "other-lineage.json"),
                "--summary-output",
                str(tmp_path / "other-summary.json"),
            ]
        )
