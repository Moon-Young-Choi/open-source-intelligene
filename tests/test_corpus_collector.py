from __future__ import annotations

import io
import zipfile
from dataclasses import replace
from datetime import date, datetime, timezone
from decimal import Decimal

import pytest

from open_source_intelligene.artifacts import LockedArtifactLoader, PersistedArtifactReader
from open_source_intelligene.corpus import (
    CollectionBudgetV1,
    CollectionLedgerError,
    CollectionLedgerV1,
    CorpusCollector,
    CorpusPlanV1,
    CorpusSplitPeriod,
)
from open_source_intelligene.corpus.contracts import CorpusSplitName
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
from open_source_intelligene.ingestion.storage import SnapshotStore


FETCHED_AT = datetime(2024, 1, 6, tzinfo=timezone.utc)
RECEIPT = "20240102000001"


def _plan() -> CorpusPlanV1:
    return CorpusPlanV1(
        train=CorpusSplitPeriod(
            CorpusSplitName.TRAIN, date(2024, 1, 2), date(2024, 1, 2)
        ),
        validation=CorpusSplitPeriod(
            CorpusSplitName.VALIDATION, date(2024, 1, 3), date(2024, 1, 3)
        ),
        sealed_test=CorpusSplitPeriod(
            CorpusSplitName.SEALED_TEST, date(2024, 1, 4), date(2024, 1, 4)
        ),
        market_start=date(2024, 1, 1),
        market_end=date(2024, 1, 5),
        budget=CollectionBudgetV1(
            maximum_dart_index_pages=10,
            maximum_disclosures=5,
            maximum_document_requests=5,
            maximum_fsc_weekdays=5,
            maximum_external_requests=25,
            maximum_raw_bytes=1_000_000,
        ),
        minimum_train_examples=1,
        minimum_validation_examples=1,
        minimum_test_examples=1,
    )


def _archive() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "document.html",
            "<html><body><h1>Title</h1><p>Synthetic filing</p></body></html>",
        )
    return buffer.getvalue()


class _DartClient:
    def __init__(self) -> None:
        self.index_calls = 0
        self.document_calls = 0

    def iter_disclosure_pages(
        self,
        *,
        start_date: date,
        end_date: date,
        corporate_class: str,
        before_request,
    ):
        before_request()
        self.index_calls += 1
        records = ()
        if corporate_class == "Y":
            records = (
                DisclosureRecord(
                    rcept_no=RECEIPT,
                    receipt_date=date(2024, 1, 2),
                    corp_code="00146232",
                    corp_name="ANONYMISED_ISSUER",
                    stock_code="000001",
                    report_name="Synthetic filing",
                    corporate_class="Y",
                    filer_name="ANONYMISED_ISSUER",
                    remarks=None,
                ),
            )
        yield DisclosurePage(
            records=records,
            page_number=1,
            total_pages=1,
            query_parameters={
                "bgn_de": start_date.strftime("%Y%m%d"),
                "end_de": end_date.strftime("%Y%m%d"),
                "last_reprt_at": "N",
                "corp_cls": corporate_class,
                "sort": "date",
                "sort_mth": "asc",
                "page_no": 1,
                "page_count": 100,
            },
            raw_response=(f'{{"class":"{corporate_class}","synthetic":true}}').encode(),
            source_url="https://example.test/list.json",
            fetched_at=FETCHED_AT,
        )

    def fetch_document_archive(self, rcept_no: str) -> DocumentArchive:
        self.document_calls += 1
        return DocumentArchive(
            rcept_no=rcept_no,
            archive=_archive(),
            member_names=("document.html",),
            source_url="https://example.test/document.xml",
            fetched_at=FETCHED_AT,
        )


class _FscClient:
    def __init__(self) -> None:
        self.calls = 0

    def fetch_daily_snapshot(
        self,
        market: FscMarket,
        observed_on: date,
        *,
        before_request,
    ) -> FscDailySnapshot:
        before_request()
        self.calls += 1
        ticker = "000001" if market is FscMarket.KOSPI else "000002"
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
            volume=100,
            turnover_krw=Decimal("10000"),
            market_cap_krw=Decimal("100000"),
            listed_shares=100,
        )
        instrument = InstrumentSnapshot(
            as_of_date=observed_on,
            market=market.value,
            isin="KR7000000001" if market is FscMarket.KOSPI else "KR7000000002",
            ticker=ticker,
            name=name,
            listing_date=None,
            security_group=None,
            listed_shares=100,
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


def test_corpus_collector_finalizes_and_resumes_without_network(tmp_path) -> None:
    plan = _plan()
    dart = _DartClient()
    fsc = _FscClient()
    collector = CorpusCollector(
        dart_client=dart,  # type: ignore[arg-type]
        fsc_client=fsc,  # type: ignore[arg-type]
        pipeline=IngestionPipeline(SnapshotStore(tmp_path)),
        data_root=tmp_path,
        ledger_path=tmp_path / "collection-ledger.json",
    )

    first = collector.collect(plan)
    calls = (dart.index_calls, dart.document_calls, fsc.calls)
    second = collector.collect(plan)

    assert calls == (2, 1, 10)
    assert (dart.index_calls, dart.document_calls, fsc.calls) == calls
    assert second.source_lock.lock_id == first.source_lock.lock_id
    assert first.summary["disclosure_count"] == 1
    assert first.summary["fsc_snapshot_count"] == 10
    assert first.ledger.usage.external_requests == 13
    restored = CollectionLedgerV1.from_bytes(
        (tmp_path / "collection-ledger.json").read_bytes()
    )
    assert restored == first.ledger
    loaded = LockedArtifactLoader(PersistedArtifactReader(tmp_path)).load_corpus(
        first.source_lock
    )
    assert len(loaded.disclosures) == 1


def test_corpus_collector_reserves_request_then_aborts_before_raw_budget(tmp_path) -> None:
    plan = _plan()
    plan = replace(
        plan,
        budget=replace(plan.budget, maximum_raw_bytes=1),
    )
    dart = _DartClient()
    collector = CorpusCollector(
        dart_client=dart,  # type: ignore[arg-type]
        fsc_client=_FscClient(),  # type: ignore[arg-type]
        pipeline=IngestionPipeline(SnapshotStore(tmp_path)),
        data_root=tmp_path,
        ledger_path=tmp_path / "collection-ledger.json",
    )

    with pytest.raises(CollectionLedgerError, match="raw byte budget"):
        collector.collect(plan)

    ledger = CollectionLedgerV1.from_bytes(
        (tmp_path / "collection-ledger.json").read_bytes()
    )
    assert dart.index_calls == 1
    assert ledger.usage.external_requests == 1
    assert ledger.usage.dart_index_pages == 1
    assert ledger.usage.raw_bytes == 0
    assert ledger.dart_query_batches == ()
