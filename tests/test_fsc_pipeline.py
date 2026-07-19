from __future__ import annotations

import json
from datetime import date, datetime, timezone
from decimal import Decimal

from open_source_intelligene.ingestion.fsc_stock_price import (
    FscDailySnapshot,
    FscMarket,
    FscRawPage,
)
from open_source_intelligene.ingestion.models import InstrumentSnapshot, MarketBar
from open_source_intelligene.ingestion.pipeline import IngestionPipeline
from open_source_intelligene.ingestion.storage import SnapshotStore


def _bar(ticker: str, name: str) -> MarketBar:
    return MarketBar(
        trade_date=date(2024, 1, 2),
        market="KOSPI",
        ticker=ticker,
        name=name,
        open_price=Decimal("100"),
        high_price=Decimal("110"),
        low_price=Decimal("95"),
        close_price=Decimal("105"),
        volume=1_000,
        turnover_krw=Decimal("105000"),
        market_cap_krw=Decimal("1000000000"),
        listed_shares=10_000_000,
    )


def _instrument(ticker: str, isin: str, name: str) -> InstrumentSnapshot:
    return InstrumentSnapshot(
        as_of_date=date(2024, 1, 2),
        market="KOSPI",
        isin=isin,
        ticker=ticker,
        name=name,
        listing_date=None,
        security_group=None,
        listed_shares=10_000_000,
    )


def test_fsc_pipeline_persists_every_page_and_links_bronze_provenance(tmp_path) -> None:
    fetched_at = datetime(2024, 1, 3, 4, 5, tzinfo=timezone.utc)
    source_url = "https://example.test/getStockPriceInfo?serviceKey=local-secret"
    pages = (
        FscRawPage(
            page_number=1,
            num_rows=1,
            total_count=2,
            raw_response=b'{"page":1}',
            source_url=source_url,
            query_parameters={"pageNo": 1, "numOfRows": 1, "basDt": "20240102"},
            fetched_at=fetched_at,
        ),
        FscRawPage(
            page_number=2,
            num_rows=1,
            total_count=2,
            raw_response=b'{"page":2}',
            source_url=source_url,
            query_parameters={"pageNo": 2, "numOfRows": 1, "basDt": "20240102"},
            fetched_at=fetched_at,
        ),
    )
    snapshot = FscDailySnapshot(
        market=FscMarket.KOSPI,
        as_of_date=date(2024, 1, 2),
        bars=(_bar("005930", "Issuer A"), _bar("000660", "Issuer B")),
        instruments=(
            _instrument("005930", "KR7005930003", "Issuer A"),
            _instrument("000660", "KR7000660001", "Issuer B"),
        ),
        pages=pages,
    )

    result = IngestionPipeline(SnapshotStore(tmp_path)).persist_fsc_stock_prices(snapshot)

    assert len(result.raw_pages) == 2
    assert all(artifact.path.is_file() for artifact in result.raw_pages)
    raw_hashes = [artifact.sha256 for artifact in result.raw_pages]

    bar_manifest = json.loads(result.market_bars.manifest_path.read_text(encoding="utf-8"))
    identity_manifest = json.loads(
        result.instrument_observations.manifest_path.read_text(encoding="utf-8")
    )
    assert bar_manifest["provider"] == "fsc"
    assert bar_manifest["collection"] == "market_bars"
    assert "schema-v1.0" in bar_manifest["identity"]
    assert bar_manifest["metadata"]["page_count"] == 2
    assert bar_manifest["metadata"]["total_count"] == 2
    assert bar_manifest["metadata"]["source_schema_version"] == "1.0"
    assert (
        bar_manifest["metadata"]["price_basis"]
        == "provider_reported_unadjusted_nominal_ohlc"
    )
    assert bar_manifest["metadata"]["raw_page_sha256s"] == raw_hashes
    assert identity_manifest["metadata"]["raw_page_sha256s"] == raw_hashes

    manifests = [
        *(artifact.manifest_path for artifact in result.raw_pages),
        result.market_bars.manifest_path,
        result.instrument_observations.manifest_path,
    ]
    assert all("local-secret" not in path.read_text(encoding="utf-8") for path in manifests)
    assert len(result.market_bars.path.read_text(encoding="utf-8").splitlines()) == 2
    assert len(result.instrument_observations.path.read_text(encoding="utf-8").splitlines()) == 2
