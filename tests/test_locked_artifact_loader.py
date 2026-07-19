from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timezone
from decimal import Decimal

import pytest

from open_source_intelligene.artifacts import ArtifactRef, PersistedArtifactReader
from open_source_intelligene.artifacts.domain_reader import (
    ArtifactDomainContractError,
    LockedArtifactLoader,
)
from open_source_intelligene.artifacts.source_lock import (
    CorpusSourceLockV1,
    DartDisclosurePageLock,
    DartDocumentLock,
    DartQueryBatchLock,
    FscSnapshotLock,
    SourceLockV1,
)
from open_source_intelligene.dataset.cli import main as dataset_main
from open_source_intelligene.document import (
    BlockKind,
    DocumentBlock,
    DocumentEntry,
    NormalizedDocumentBundle,
)
from open_source_intelligene.ingestion.dart import DisclosurePage, DocumentArchive
from open_source_intelligene.ingestion.fsc_stock_price import (
    FscDailySnapshot,
    FscMarket,
    FscRawPage,
)
from open_source_intelligene.ingestion.models import (
    DisclosureRecord,
    InstrumentSnapshot,
    MarketBar,
)
from open_source_intelligene.ingestion.pipeline import IngestionPipeline
from open_source_intelligene.ingestion.storage import SnapshotStore, StoredArtifact


TRADE_DATE = date(2024, 1, 2)
RECEIPT = "20240102800001"
FETCHED_AT = datetime(2024, 1, 3, tzinfo=timezone.utc)


def _artifact_ref(
    artifact: StoredArtifact,
    *,
    zone: str,
    provider: str,
    collection: str,
) -> ArtifactRef:
    manifest_bytes = artifact.manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    return ArtifactRef(
        zone=zone,
        provider=provider,
        collection=collection,
        identity=manifest["identity"],
        artifact_sha256=artifact.sha256,
        manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
    )


def _disclosure() -> DisclosureRecord:
    return DisclosureRecord(
        rcept_no=RECEIPT,
        receipt_date=TRADE_DATE,
        corp_code="00126380",
        corp_name="ANONYMISED_ISSUER",
        stock_code="000001",
        report_name="Synthetic filing",
        corporate_class="Y",
        filer_name="ANONYMISED_ISSUER",
        remarks=None,
    )


def _fsc_snapshot(
    market: FscMarket,
    *,
    observed_on: date = TRADE_DATE,
    identity_name_mismatch: bool = False,
):
    ticker = "000001" if market is FscMarket.KOSPI else "000002"
    isin = "KR7000000001" if market is FscMarket.KOSPI else "KR7000000002"
    name = f"ANONYMISED_{market.value}"
    bar = MarketBar(
        trade_date=observed_on,
        market=market.value,
        ticker=ticker,
        name=name,
        open_price=Decimal("100"),
        high_price=Decimal("110"),
        low_price=Decimal("90"),
        close_price=Decimal("105"),
        volume=1000,
        turnover_krw=Decimal("105000"),
        market_cap_krw=Decimal("1000000"),
        listed_shares=10000,
    )
    instrument = InstrumentSnapshot(
        as_of_date=observed_on,
        market=market.value,
        isin=isin,
        ticker=ticker,
        name=f"{name}_DIFFERENT" if identity_name_mismatch else name,
        listing_date=None,
        security_group=None,
        listed_shares=10000,
    )
    raw = (
        f'{{"date":"{observed_on.isoformat()}",'
        f'"market":"{market.value}","synthetic":true}}'
    ).encode()
    return FscDailySnapshot(
        market=market,
        as_of_date=observed_on,
        bars=(bar,),
        instruments=(instrument,),
        pages=(
            FscRawPage(
                page_number=1,
                num_rows=1000,
                total_count=1,
                raw_response=raw,
                source_url="https://example.test/getStockPriceInfo",
                query_parameters={
                    "basDt": observed_on.strftime("%Y%m%d"),
                    "mrktCls": market.value,
                    "pageNo": 1,
                },
                fetched_at=FETCHED_AT,
            ),
        ),
    )


def _persist_fsc_lock(
    pipeline: IngestionPipeline,
    market: FscMarket,
    *,
    observed_on: date = TRADE_DATE,
    identity_name_mismatch: bool = False,
) -> FscSnapshotLock:
    snapshot = _fsc_snapshot(
        market,
        observed_on=observed_on,
        identity_name_mismatch=identity_name_mismatch,
    )
    persisted = pipeline.persist_fsc_stock_prices(snapshot)
    return FscSnapshotLock(
        trade_date=observed_on,
        market=market.value,
        row_count=1,
        source_schema_version=snapshot.source_schema_version,
        price_basis=snapshot.price_basis,
        raw_pages=tuple(
            _artifact_ref(
                artifact,
                zone="raw",
                provider="fsc",
                collection="stock_price_pages",
            )
            for artifact in persisted.raw_pages
        ),
        market_bars=_artifact_ref(
            persisted.market_bars,
            zone="bronze",
            provider="fsc",
            collection="market_bars",
        ),
        instrument_observations=_artifact_ref(
            persisted.instrument_observations,
            zone="bronze",
            provider="fsc",
            collection="instrument_observations",
        ),
    )


def _build_lock(tmp_path, *, identity_name_mismatch: bool = False) -> SourceLockV1:
    pipeline = IngestionPipeline(SnapshotStore(tmp_path))
    disclosure_page = DisclosurePage(
        records=(_disclosure(),),
        page_number=1,
        total_pages=1,
        query_parameters={
            "bgn_de": "20240102",
            "end_de": "20240102",
            "corp_cls": "Y",
            "page_no": 1,
            "page_count": 100,
        },
        raw_response=b'{"status":"000","synthetic":true}',
        source_url="https://example.test/list.json",
        fetched_at=FETCHED_AT,
    )
    persisted_page = pipeline.persist_disclosure_page(disclosure_page)
    assert persisted_page.normalized is not None
    page_lock = DartDisclosurePageLock(
        page_number=1,
        total_pages=1,
        query_fingerprint=disclosure_page.query_fingerprint,
        raw=_artifact_ref(
            persisted_page.raw,
            zone="raw",
            provider="dart",
            collection="disclosure_index",
        ),
        normalized=_artifact_ref(
            persisted_page.normalized,
            zone="bronze",
            provider="dart",
            collection="disclosure_index",
        ),
    )

    archive = b"synthetic document archive bytes"
    archive_sha = hashlib.sha256(archive).hexdigest()
    document = DocumentArchive(
        rcept_no=RECEIPT,
        archive=archive,
        member_names=("document.html",),
        source_url="https://example.test/document.xml",
        fetched_at=FETCHED_AT,
    )
    bundle = NormalizedDocumentBundle(
        rcept_no=RECEIPT,
        archive_sha256=archive_sha,
        normalizer_version="0.2",
        entries=(
            DocumentEntry(
                name="document.html",
                entry_index=0,
                sha256=hashlib.sha256(b"<p>Synthetic</p>").hexdigest(),
                byte_count=16,
                parsed_as_text=True,
                markup_kind="html",
                declared_encoding="utf-8",
                detected_encoding="utf-8",
                parser="html5lib",
                parse_status="parsed",
                parse_error=None,
            ),
        ),
        blocks=(
            DocumentBlock(
                source_entry="document.html",
                entry_index=0,
                block_index=0,
                kind=BlockKind.PARAGRAPH,
                text="Synthetic",
                dom_path="/html/body/p[1]",
                path_namespace="html",
            ),
        ),
    )
    persisted_document = pipeline.persist_normalized_document(document, bundle)
    document_lock = DartDocumentLock(
        rcept_no=RECEIPT,
        raw=_artifact_ref(
            persisted_document.raw,
            zone="raw",
            provider="dart",
            collection="documents",
        ),
        entries=_artifact_ref(
            persisted_document.entries,
            zone="silver",
            provider="dart",
            collection="document_entries",
        ),
        blocks=_artifact_ref(
            persisted_document.blocks,
            zone="silver",
            provider="dart",
            collection="document_blocks",
        ),
    )

    fsc_locks = [
        _persist_fsc_lock(
            pipeline,
            market,
            identity_name_mismatch=(
                identity_name_mismatch and market is FscMarket.KOSPI
            ),
        )
        for market in FscMarket
    ]

    return SourceLockV1(
        pilot_start=TRADE_DATE,
        pilot_end=TRADE_DATE,
        dart_query_fingerprint=disclosure_page.query_fingerprint,
        dart_disclosure_pages=(page_lock,),
        dart_documents=(document_lock,),
        fsc_snapshots=tuple(fsc_locks),
    )


def test_locked_loader_round_trip(tmp_path) -> None:
    source_lock = _build_lock(tmp_path)

    loaded = LockedArtifactLoader(PersistedArtifactReader(tmp_path)).load(source_lock)

    assert loaded.source_lock.lock_id == source_lock.lock_id
    assert loaded.disclosures == (_disclosure(),)
    assert loaded.documents[0].reference.rcept_no == RECEIPT
    assert loaded.documents[0].entries[0].name == "document.html"
    assert loaded.documents[0].blocks[0].kind is BlockKind.PARAGRAPH
    assert [snapshot.lock.market for snapshot in loaded.fsc_snapshots] == [
        "KOSDAQ",
        "KOSPI",
    ]
    assert all(
        len(snapshot.bars) == len(snapshot.instruments) == 1
        for snapshot in loaded.fsc_snapshots
    )


def test_locked_loader_rejects_row_mismatch(tmp_path) -> None:
    source_lock = _build_lock(tmp_path, identity_name_mismatch=True)

    with pytest.raises(ArtifactDomainContractError, match="same-row identity"):
        LockedArtifactLoader(PersistedArtifactReader(tmp_path)).load(source_lock)


def test_offline_dataset_cli_is_deterministic_and_needs_no_credentials(
    tmp_path, monkeypatch, capsys
) -> None:
    initial_lock = _build_lock(tmp_path)
    pipeline = IngestionPipeline(SnapshotStore(tmp_path))
    following_session = date(2024, 1, 3)
    source_lock = SourceLockV1(
        pilot_start=initial_lock.pilot_start,
        pilot_end=initial_lock.pilot_end,
        dart_query_fingerprint=initial_lock.dart_query_fingerprint,
        dart_disclosure_pages=initial_lock.dart_disclosure_pages,
        dart_documents=initial_lock.dart_documents,
        fsc_snapshots=(
            *initial_lock.fsc_snapshots,
            *(
                _persist_fsc_lock(
                    pipeline,
                    market,
                    observed_on=following_session,
                )
                for market in FscMarket
            ),
        ),
    )
    source_lock_path = tmp_path / "source-lock.json"
    source_lock_path.write_bytes(source_lock.canonical_bytes())
    output_root = tmp_path / "processed"
    monkeypatch.delenv("DART_API_KEY", raising=False)
    monkeypatch.delenv("FSC_STOCK_PRICE_SERVICE_KEY", raising=False)
    arguments = [
        "build",
        "--source-lock",
        str(source_lock_path),
        "--data-root",
        str(tmp_path),
        "--output-root",
        str(output_root),
        "--lookback-sessions",
        "1",
        "--horizons",
        "1",
    ]

    dataset_main(arguments)
    first = json.loads(capsys.readouterr().out)
    first_directory = output_root / f"build-{first['build_id'][:20]}"
    first_bytes = {path.name: path.read_bytes() for path in first_directory.iterdir()}
    dataset_main(arguments)
    second = json.loads(capsys.readouterr().out)
    second_bytes = {path.name: path.read_bytes() for path in first_directory.iterdir()}

    assert first == second
    assert first["examples"] == 0
    assert first["exclusions"] == 1
    assert first_bytes == second_bytes
    quality = json.loads(first_bytes["quality-summary.json"])
    assert quality["exclusion_counts"]["insufficient_context"] == 1


def test_corpus_lock_loader_and_offline_dataset_cli_support_multiple_queries(
    tmp_path, capsys
) -> None:
    initial = _build_lock(tmp_path)
    pipeline = IngestionPipeline(SnapshotStore(tmp_path))
    empty_k_page = DisclosurePage(
        records=(),
        page_number=1,
        total_pages=1,
        query_parameters={
            "bgn_de": "20240102",
            "end_de": "20240102",
            "corp_cls": "K",
            "page_no": 1,
            "page_count": 100,
        },
        raw_response=b'{"status":"000","synthetic":true,"list":[]}',
        source_url="https://example.test/list.json",
        fetched_at=FETCHED_AT,
    )
    persisted_k = pipeline.persist_disclosure_page(empty_k_page)
    assert persisted_k.normalized is not None
    k_page_lock = DartDisclosurePageLock(
        page_number=1,
        total_pages=1,
        query_fingerprint=empty_k_page.query_fingerprint,
        raw=_artifact_ref(
            persisted_k.raw,
            zone="raw",
            provider="dart",
            collection="disclosure_index",
        ),
        normalized=_artifact_ref(
            persisted_k.normalized,
            zone="bronze",
            provider="dart",
            collection="disclosure_index",
        ),
    )
    following_session = date(2024, 1, 3)
    corpus = CorpusSourceLockV1(
        corpus_plan_id="f" * 64,
        disclosure_start=TRADE_DATE,
        disclosure_end=TRADE_DATE,
        market_start=TRADE_DATE,
        market_end=following_session,
        dart_query_batches=(
            DartQueryBatchLock(
                start_date=TRADE_DATE,
                end_date=TRADE_DATE,
                corporate_class="Y",
                query_fingerprint=initial.dart_query_fingerprint,
                pages=initial.dart_disclosure_pages,
            ),
            DartQueryBatchLock(
                start_date=TRADE_DATE,
                end_date=TRADE_DATE,
                corporate_class="K",
                query_fingerprint=empty_k_page.query_fingerprint,
                pages=(k_page_lock,),
            ),
        ),
        dart_documents=initial.dart_documents,
        fsc_snapshots=(
            *initial.fsc_snapshots,
            *tuple(
                _persist_fsc_lock(pipeline, market, observed_on=following_session)
                for market in FscMarket
            ),
        ),
    )

    loaded = LockedArtifactLoader(PersistedArtifactReader(tmp_path)).load_corpus(corpus)
    assert loaded.disclosures == (_disclosure(),)
    assert len(loaded.disclosure_pages) == 2

    lock_path = tmp_path / "corpus-source-lock.json"
    lock_path.write_bytes(corpus.canonical_bytes())
    output_root = tmp_path / "corpus-processed"
    dataset_main(
        [
            "build",
            "--source-lock",
            str(lock_path),
            "--data-root",
            str(tmp_path),
            "--output-root",
            str(output_root),
            "--lookback-sessions",
            "1",
            "--horizons",
            "1",
        ]
    )
    result = json.loads(capsys.readouterr().out)
    assert result["source_lock_id"] == corpus.lock_id
    assert result["examples"] == 0
    assert result["exclusions"] == 1
