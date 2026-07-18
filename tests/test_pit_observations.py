from __future__ import annotations

from datetime import date
from decimal import Decimal

from open_source_intelligene.ingestion.models import DisclosureRecord, InstrumentSnapshot, MarketBar
from open_source_intelligene.pit import DailyObservationBuilder, ObservedSessionCalendar


def _bar(session: date) -> MarketBar:
    return MarketBar(
        trade_date=session,
        market="KOSPI",
        ticker="005930",
        name="삼성전자",
        open_price=Decimal("70000"),
        high_price=Decimal("71000"),
        low_price=Decimal("69500"),
        close_price=Decimal("70500"),
        volume=1_000_000,
        turnover_krw=Decimal("70000000000"),
        market_cap_krw=Decimal("420000000000000"),
        listed_shares=5_969_782_550,
    )


def test_builder_joins_only_pre_receipt_market_context() -> None:
    sessions = [
        date(2024, 1, 2),
        date(2024, 1, 3),
        date(2024, 1, 4),
        date(2024, 1, 5),
        date(2024, 1, 8),
    ]
    calendar = ObservedSessionCalendar(sessions)
    disclosure = DisclosureRecord(
        rcept_no="20240105000001",
        receipt_date=date(2024, 1, 5),
        corp_code="00126380",
        corp_name="삼성전자",
        stock_code="005930",
        report_name="사업보고서",
        corporate_class="Y",
        filer_name="삼성전자",
        remarks=None,
    )
    instrument = InstrumentSnapshot(
        as_of_date=date(2024, 1, 4),
        market="KOSPI",
        isin="KR7005930003",
        ticker="005930",
        name="삼성전자",
        listing_date=date(1975, 6, 11),
        security_group="주권",
        listed_shares=5_969_782_550,
    )

    observation = DailyObservationBuilder(calendar, lookback_sessions=3).build(
        disclosure,
        instruments=[instrument],
        market_bars=[_bar(session) for session in sessions],
    )

    assert [bar.trade_date for bar in observation.market_context] == [
        date(2024, 1, 2),
        date(2024, 1, 3),
        date(2024, 1, 4),
    ]
    assert observation.window.first_execution_session == date(2024, 1, 8)


def test_builder_rejects_a_future_instrument_mapping() -> None:
    sessions = [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4), date(2024, 1, 5)]
    calendar = ObservedSessionCalendar(sessions)
    disclosure = DisclosureRecord(
        rcept_no="20240104000001",
        receipt_date=date(2024, 1, 4),
        corp_code="00126380",
        corp_name="삼성전자",
        stock_code="005930",
        report_name="사업보고서",
        corporate_class="Y",
        filer_name="삼성전자",
        remarks=None,
    )
    future_master = InstrumentSnapshot(
        as_of_date=date(2024, 1, 4),
        market="KOSPI",
        isin="KR7005930003",
        ticker="005930",
        name="삼성전자",
        listing_date=date(1975, 6, 11),
        security_group="주권",
        listed_shares=5_969_782_550,
    )

    try:
        DailyObservationBuilder(calendar, lookback_sessions=2).build(
            disclosure,
            instruments=[future_master],
            market_bars=[_bar(session) for session in sessions],
        )
    except ValueError as error:
        assert "instrument-master" in str(error)
    else:
        raise AssertionError("A master snapshot after the cutoff must not resolve a historical ticker")


def test_builder_rejects_ambiguous_same_day_instrument_snapshots() -> None:
    sessions = [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4), date(2024, 1, 5)]
    calendar = ObservedSessionCalendar(sessions)
    disclosure = DisclosureRecord(
        rcept_no="20240104000001",
        receipt_date=date(2024, 1, 4),
        corp_code="00126380",
        corp_name="ì‚¼ì„±ì „ìž",
        stock_code="005930",
        report_name="ì‚¬ì—…ë³´ê³ ì„œ",
        corporate_class="Y",
        filer_name="ì‚¼ì„±ì „ìž",
        remarks=None,
    )
    first_master = InstrumentSnapshot(
        as_of_date=date(2024, 1, 3),
        market="KOSPI",
        isin="KR7005930003",
        ticker="005930",
        name="ì‚¼ì„±ì „ìž",
        listing_date=date(1975, 6, 11),
        security_group="ì£¼ê¶Œ",
        listed_shares=5_969_782_550,
    )
    conflicting_master = InstrumentSnapshot(
        as_of_date=date(2024, 1, 3),
        market="KOSPI",
        isin="KR7999990000",
        ticker="005930",
        name="ì¶©ëŒì¢…ëª©",
        listing_date=date(1975, 6, 11),
        security_group="ì£¼ê¶Œ",
        listed_shares=5_969_782_550,
    )

    try:
        DailyObservationBuilder(calendar, lookback_sessions=2).build(
            disclosure,
            instruments=[first_master, conflicting_master],
            market_bars=[_bar(session) for session in sessions],
        )
    except ValueError as error:
        assert "Ambiguous" in str(error)
    else:
        raise AssertionError("A conflicting same-day instrument snapshot must be rejected")
