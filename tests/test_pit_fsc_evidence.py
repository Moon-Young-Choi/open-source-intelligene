from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pytest

from open_source_intelligene.ingestion.fsc_stock_price import (
    FscDailySnapshot,
    FscMarket,
    FscRawPage,
)
from open_source_intelligene.ingestion.models import InstrumentSnapshot, MarketBar
from open_source_intelligene.ingestion.pipeline import IngestionPipeline
from open_source_intelligene.ingestion.storage import SnapshotStore
from open_source_intelligene.pit.calendar import CalendarEvidenceError, MarketDayKind
from open_source_intelligene.pit.fsc_evidence import (
    FSC_ZERO_ROW_CLOSURE_BASIS,
    WEEKEND_CLOSURE_BASIS,
    fsc_market_day_evidence,
    weekend_market_day_evidence,
)


TRADE_DATE = date(2024, 1, 2)
KST = timezone(timedelta(hours=9), "Asia/Seoul")


def _snapshot(market: FscMarket, *, non_empty: bool) -> FscDailySnapshot:
    ticker = "000001" if market is FscMarket.KOSPI else "000002"
    isin = "KR7000000001" if market is FscMarket.KOSPI else "KR7000000002"
    bars = (
        MarketBar(
            trade_date=TRADE_DATE,
            market=market.value,
            ticker=ticker,
            name=f"ANONYMISED_{market.value}",
            open_price=Decimal("100"),
            high_price=Decimal("110"),
            low_price=Decimal("90"),
            close_price=Decimal("105"),
            volume=1000,
            turnover_krw=Decimal("105000"),
            market_cap_krw=Decimal("1000000"),
            listed_shares=10000,
        ),
    ) if non_empty else ()
    instruments = (
        InstrumentSnapshot(
            as_of_date=TRADE_DATE,
            market=market.value,
            isin=isin,
            ticker=ticker,
            name=f"ANONYMISED_{market.value}",
            listing_date=None,
            security_group=None,
            listed_shares=10000,
        ),
    ) if non_empty else ()
    raw = (f'{{"market":"{market.value}","synthetic":true}}').encode()
    return FscDailySnapshot(
        market=market,
        as_of_date=TRADE_DATE,
        bars=bars,
        instruments=instruments,
        pages=(
            FscRawPage(
                page_number=1,
                num_rows=1000,
                total_count=len(bars),
                raw_response=raw,
                source_url="https://example.test/getStockPriceInfo",
                query_parameters={
                    "basDt": "20240102",
                    "mrktCls": market.value,
                    "pageNo": 1,
                },
                fetched_at=datetime(2024, 1, 3, tzinfo=timezone.utc),
            ),
        ),
    )


def _persisted_pair(tmp_path, market: FscMarket, *, non_empty: bool):
    snapshot = _snapshot(market, non_empty=non_empty)
    persisted = IngestionPipeline(SnapshotStore(tmp_path)).persist_fsc_stock_prices(
        snapshot
    )
    return snapshot, persisted


def test_two_non_empty_fsc_markets_create_open_day_evidence(tmp_path) -> None:
    pairs = tuple(
        _persisted_pair(tmp_path, market, non_empty=True) for market in FscMarket
    )
    opens_at = datetime(2024, 1, 2, 9, tzinfo=KST)

    evidence = fsc_market_day_evidence(pairs, opens_at=opens_at)

    assert evidence.kind is MarketDayKind.OPEN_COMPLETE
    assert evidence.opens_at == opens_at
    assert [snapshot.market for snapshot in evidence.snapshots] == ["KOSDAQ", "KOSPI"]
    assert all(snapshot.row_count == 1 for snapshot in evidence.snapshots)


def test_two_complete_zero_row_markets_create_verified_closure(tmp_path) -> None:
    pairs = tuple(
        _persisted_pair(tmp_path, market, non_empty=False) for market in FscMarket
    )

    evidence = fsc_market_day_evidence(pairs, opens_at=None)

    assert evidence.kind is MarketDayKind.CLOSED_VERIFIED
    assert evidence.closure_basis == FSC_ZERO_ROW_CLOSURE_BASIS
    assert all(snapshot.row_count == 0 for snapshot in evidence.snapshots)


def test_mixed_empty_and_non_empty_fsc_pair_fails_closed(tmp_path) -> None:
    pairs = (
        _persisted_pair(tmp_path, FscMarket.KOSPI, non_empty=True),
        _persisted_pair(tmp_path, FscMarket.KOSDAQ, non_empty=False),
    )

    with pytest.raises(CalendarEvidenceError, match="Mixed empty and non-empty"):
        fsc_market_day_evidence(pairs, opens_at=None)


def test_one_market_cannot_create_day_evidence(tmp_path) -> None:
    kospi = _persisted_pair(tmp_path, FscMarket.KOSPI, non_empty=True)

    with pytest.raises(CalendarEvidenceError, match="exactly KOSPI and KOSDAQ"):
        fsc_market_day_evidence((kospi,), opens_at=datetime.now(timezone.utc))


def test_weekend_rule_cannot_classify_a_weekday() -> None:
    saturday = weekend_market_day_evidence(date(2024, 1, 6))

    assert saturday.kind is MarketDayKind.CLOSED_VERIFIED
    assert saturday.closure_basis == WEEKEND_CLOSURE_BASIS
    with pytest.raises(CalendarEvidenceError, match="Saturday or Sunday"):
        weekend_market_day_evidence(date(2024, 1, 8))
