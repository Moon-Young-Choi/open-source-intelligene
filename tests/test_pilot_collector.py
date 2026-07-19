from __future__ import annotations

import io
import zipfile
from datetime import date, datetime, timezone
from decimal import Decimal

from open_source_intelligene.artifacts import LockedArtifactLoader, PersistedArtifactReader
from open_source_intelligene.dataset import DatasetBuildSpecV1, PersistedDatasetBuilder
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
from open_source_intelligene.pilot import (
    PilotCollector,
    PilotWindow,
    build_pilot_quality_report,
)


FETCHED_AT = datetime(2024, 1, 4, tzinfo=timezone.utc)
RECEIPT = "20240102000001"


def _archive() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "document.html",
            "<html><body><h1>제목</h1><p>Synthetic filing</p></body></html>",
        )
    return buffer.getvalue()


def _disclosure() -> DisclosureRecord:
    return DisclosureRecord(
        rcept_no=RECEIPT,
        receipt_date=date(2024, 1, 2),
        corp_code="00146232",
        corp_name="ANONYMISED_ISSUER",
        stock_code="000001",
        report_name="Synthetic filing",
        corporate_class="Y",
        filer_name="ANONYMISED_ISSUER",
        remarks=None,
    )


class _DartClient:
    def iter_disclosure_pages(self, **_kwargs):
        yield DisclosurePage(
            records=(_disclosure(),),
            page_number=1,
            total_pages=1,
            query_parameters={
                "bgn_de": "20240102",
                "end_de": "20240102",
                "corp_code": "00146232",
                "corp_cls": "Y",
                "page_no": 1,
                "page_count": 100,
            },
            raw_response=b'{"status":"000","synthetic":true}',
            source_url="https://example.test/list.json",
            fetched_at=FETCHED_AT,
        )

    def fetch_document_archive(self, rcept_no: str) -> DocumentArchive:
        archive = _archive()
        return DocumentArchive(
            rcept_no=rcept_no,
            archive=archive,
            member_names=("document.html",),
            source_url="https://example.test/document.xml",
            fetched_at=FETCHED_AT,
        )


class _FscClient:
    def fetch_daily_snapshot(
        self,
        market: FscMarket,
        observed_on: date,
    ) -> FscDailySnapshot:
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
            volume=100,
            turnover_krw=Decimal("10000"),
            market_cap_krw=Decimal("100000"),
            listed_shares=100,
        )
        instrument = InstrumentSnapshot(
            as_of_date=observed_on,
            market=market.value,
            isin=isin,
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


def test_pilot_collector_locks_only_directly_returned_artifacts(tmp_path) -> None:
    progress: list[dict[str, object]] = []
    collector = PilotCollector(
        dart_client=_DartClient(),  # type: ignore[arg-type]
        fsc_client=_FscClient(),  # type: ignore[arg-type]
        pipeline=IngestionPipeline(SnapshotStore(tmp_path)),
        data_root=tmp_path,
        progress=progress.append,
    )

    result = collector.collect(
        PilotWindow(
            dart_start=date(2024, 1, 2),
            dart_end=date(2024, 1, 2),
            fsc_start=date(2024, 1, 2),
            fsc_end=date(2024, 1, 3),
            corp_code="00146232",
            corporate_class="Y",
        )
    )

    assert result.summary["disclosure_count"] == 1
    assert result.summary["document_count"] == 1
    assert result.summary["fsc_weekday_count"] == 2
    assert result.summary["fsc_snapshot_count"] == 4
    assert len(result.source_lock.dart_disclosure_pages) == 1
    assert len(result.source_lock.dart_documents) == 1
    assert len(result.source_lock.fsc_snapshots) == 4
    assert {event["stage"] for event in progress} == {
        "dart_documents",
        "fsc_dates",
    }

    loaded = LockedArtifactLoader(PersistedArtifactReader(tmp_path)).load(
        result.source_lock
    )
    dataset = PersistedDatasetBuilder(
        DatasetBuildSpecV1(lookback_sessions=1, horizons=(1,))
    ).build(loaded)
    report = build_pilot_quality_report(loaded, dataset)
    assert report["source"]["document_block_count"] == 2
    assert report["source"]["fsc_open_date_count"] == 2
    assert report["dataset"]["example_count"] == 0
    assert report["dataset"]["exclusion_count"] == 1
