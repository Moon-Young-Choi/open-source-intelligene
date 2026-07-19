from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal

import pytest

from open_source_intelligene.document import DocumentBundleRef
from open_source_intelligene.ingestion.models import (
    DisclosureRecord,
    InstrumentSnapshot,
    MarketBar,
)
from open_source_intelligene.pit import (
    CompleteSnapshotRef,
    DailyDatasetExampleBuilder,
    MarketDayEvidence,
    MarketDayKind,
    NextCompleteBusinessSessionAtTimeResolver,
    ObservedSessionCalendar,
)


KST = timezone(timedelta(hours=9), name="KST")
SESSIONS = (
    date(2024, 1, 2),
    date(2024, 1, 3),
    date(2024, 1, 4),
    date(2024, 1, 5),
    date(2024, 1, 8),
    date(2024, 1, 9),
    date(2024, 1, 10),
    date(2024, 1, 11),
    date(2024, 1, 12),
)


def _snapshot(session: date, market: str) -> CompleteSnapshotRef:
    marker = "a" if market == "KOSPI" else "b"
    return CompleteSnapshotRef(
        observed_on=session,
        market=market,
        row_count=2,
        market_bars_sha256=marker * 64,
        instrument_observations_sha256=("c" if market == "KOSPI" else "d") * 64,
        raw_page_sha256s=(("e" if market == "KOSPI" else "f") * 64,),
    )


def _calendar() -> ObservedSessionCalendar:
    days: list[MarketDayEvidence] = []
    session_set = frozenset(SESSIONS)
    current = date(2024, 1, 1)
    coverage_end = date(2024, 1, 12)
    while current <= coverage_end:
        if current in session_set:
            days.append(
                MarketDayEvidence(
                    calendar_date=current,
                    kind=MarketDayKind.OPEN_COMPLETE,
                    snapshots=(
                        _snapshot(current, "KOSPI"),
                        _snapshot(current, "KOSDAQ"),
                    ),
                    opens_at=datetime.combine(current, time(9), tzinfo=KST),
                )
            )
        else:
            days.append(
                MarketDayEvidence(
                    calendar_date=current,
                    kind=MarketDayKind.CLOSED_VERIFIED,
                    closure_basis="synthetic-fixture",
                )
            )
        current += timedelta(days=1)
    return ObservedSessionCalendar.from_day_evidence(
        days,
        required_markets=("KOSPI", "KOSDAQ"),
        coverage_start=date(2024, 1, 1),
        coverage_end=coverage_end,
    )


def _disclosure() -> DisclosureRecord:
    return DisclosureRecord(
        rcept_no="20240105000001",
        receipt_date=date(2024, 1, 5),
        corp_code="00126380",
        corp_name="Issuer",
        stock_code="005930",
        report_name="Filing",
        corporate_class="Y",
        filer_name="Issuer",
        remarks=None,
    )


def _document(rcept_no: str = "20240105000001") -> DocumentBundleRef:
    return DocumentBundleRef(
        rcept_no=rcept_no,
        archive_sha256="a" * 64,
        normalizer_version="0.2",
        entries_artifact_sha256="b" * 64,
        blocks_artifact_sha256="c" * 64,
    )


def _instrument(
    as_of_date: date = date(2024, 1, 4),
    *,
    ticker: str = "005930",
) -> InstrumentSnapshot:
    return InstrumentSnapshot(
        as_of_date=as_of_date,
        market="KOSPI",
        isin="KR7005930003",
        ticker=ticker,
        name="Issuer",
        listing_date=date(1975, 6, 11),
        security_group="equity",
        listed_shares=5_969_782_550,
    )


def _bar(
    session: date,
    *,
    open_price: Decimal | None = Decimal("100"),
    ticker: str = "005930",
) -> MarketBar:
    close_price = Decimal("100") + Decimal(SESSIONS.index(session) + 1)
    return MarketBar(
        trade_date=session,
        market="KOSPI",
        ticker=ticker,
        name="Issuer",
        open_price=open_price,
        high_price=close_price + Decimal("1"),
        low_price=Decimal("99"),
        close_price=close_price,
        volume=1_000_000,
        turnover_krw=Decimal("100000000"),
        market_cap_krw=Decimal("420000000000000"),
        listed_shares=5_969_782_550,
    )


def _builder() -> DailyDatasetExampleBuilder:
    calendar = _calendar()
    resolver = NextCompleteBusinessSessionAtTimeResolver(calendar)
    return DailyDatasetExampleBuilder(
        calendar,
        resolver,
        lookback_sessions=3,
        horizons=(1, 3, 5),
    )


def test_builder_binds_document_to_gated_input_and_separate_future_path() -> None:
    example = _builder().build(
        _disclosure(),
        document=_document(),
        instruments=[_instrument(session) for session in SESSIONS],
        market_bars=[_bar(session) for session in SESSIONS],
    )

    assert example.document.rcept_no == example.disclosure.rcept_no
    assert [bar.trade_date for bar in example.observation.market_context] == [
        date(2024, 1, 2),
        date(2024, 1, 3),
        date(2024, 1, 4),
    ]
    assert example.observation.first_execution_at == datetime(2024, 1, 8, 9, tzinfo=KST)
    assert example.label.entry_at == example.observation.first_execution_at
    assert example.label.entry_session == date(2024, 1, 8)
    assert [bar.trade_date for bar in example.label.bars] == list(SESSIONS[4:])
    assert not (
        {bar.trade_date for bar in example.observation.market_context}
        & {bar.trade_date for bar in example.label.bars}
    )
    assert example.label.target_for(1).exit_session == date(2024, 1, 8)
    assert example.label.target_for(3).exit_session == date(2024, 1, 10)
    assert example.label.target_for(5).open_to_close_return == Decimal("0.09")


def test_builder_rejects_document_from_a_different_receipt() -> None:
    with pytest.raises(ValueError, match="Document bundle receipt number"):
        _builder().build(
            _disclosure(),
            document=_document("20240105000002"),
            instruments=[_instrument(session) for session in SESSIONS],
            market_bars=[_bar(session) for session in SESSIONS],
        )


def test_builder_rejects_missing_execution_open_price() -> None:
    bars = [
        _bar(session, open_price=None if session == date(2024, 1, 8) else Decimal("100"))
        for session in SESSIONS
    ]

    with pytest.raises(ValueError, match="no open price"):
        _builder().build(
            _disclosure(),
            document=_document(),
            instruments=[_instrument(session) for session in SESSIONS],
            market_bars=bars,
        )


def test_builder_rejects_missing_future_session_instead_of_padding() -> None:
    bars = [_bar(session) for session in SESSIONS if session != date(2024, 1, 10)]

    with pytest.raises(ValueError, match="post-execution market history"):
        _builder().build(
            _disclosure(),
            document=_document(),
            instruments=[_instrument(session) for session in SESSIONS],
            market_bars=bars,
        )


def test_builder_joins_daily_bars_by_same_isin_across_ticker_changes() -> None:
    tickers = {
        session: (
            "005929"
            if session < date(2024, 1, 4)
            else "005931"
            if session >= date(2024, 1, 10)
            else "005930"
        )
        for session in SESSIONS
    }

    example = _builder().build(
        _disclosure(),
        document=_document(),
        instruments=[
            _instrument(session, ticker=tickers[session]) for session in SESSIONS
        ],
        market_bars=[_bar(session, ticker=tickers[session]) for session in SESSIONS],
    )

    assert [bar.ticker for bar in example.observation.market_context] == [
        "005929",
        "005929",
        "005930",
    ]
    assert [bar.ticker for bar in example.label.bars] == [
        "005930",
        "005930",
        "005931",
        "005931",
        "005931",
    ]
    assert {
        instrument.isin
        for instrument in (
            *example.observation.market_context_instruments,
            *example.label.instruments,
        )
    } == {"KR7005930003"}
