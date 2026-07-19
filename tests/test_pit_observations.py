from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal

import pytest

from open_source_intelligene.ingestion.models import (
    DisclosureRecord,
    InstrumentSnapshot,
    MarketBar,
)
from open_source_intelligene.pit import (
    CompleteSnapshotRef,
    DailyObservationBuilder,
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
    coverage_end = date(2024, 1, 10)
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


def _resolver(
    calendar: ObservedSessionCalendar,
    *,
    release_time: time = time(13),
) -> NextCompleteBusinessSessionAtTimeResolver:
    return NextCompleteBusinessSessionAtTimeResolver(
        calendar,
        release_time=release_time,
    )


def _disclosure(receipt_date: date, rcept_no: str) -> DisclosureRecord:
    return DisclosureRecord(
        rcept_no=rcept_no,
        receipt_date=receipt_date,
        corp_code="00126380",
        corp_name="Issuer",
        stock_code="005930",
        report_name="Filing",
        corporate_class="Y",
        filer_name="Issuer",
        remarks=None,
    )


def _instrument(as_of_date: date, *, isin: str = "KR7005930003") -> InstrumentSnapshot:
    return InstrumentSnapshot(
        as_of_date=as_of_date,
        market="KOSPI",
        isin=isin,
        ticker="005930",
        name="Issuer",
        listing_date=date(1975, 6, 11),
        security_group="equity",
        listed_shares=5_969_782_550,
    )


def _bar(session: date) -> MarketBar:
    return MarketBar(
        trade_date=session,
        market="KOSPI",
        ticker="005930",
        name="Issuer",
        open_price=Decimal("70000"),
        high_price=Decimal("71000"),
        low_price=Decimal("69500"),
        close_price=Decimal("70500"),
        volume=1_000_000,
        turnover_krw=Decimal("70000000000"),
        market_cap_krw=Decimal("420000000000000"),
        listed_shares=5_969_782_550,
    )


def test_builder_joins_only_rows_strictly_available_before_execution() -> None:
    calendar = _calendar()
    observation = DailyObservationBuilder(
        calendar,
        _resolver(calendar),
        lookback_sessions=3,
    ).build(
        _disclosure(date(2024, 1, 5), "20240105000001"),
        instruments=[_instrument(session) for session in SESSIONS],
        market_bars=[_bar(session) for session in SESSIONS],
    )

    assert [bar.trade_date for bar in observation.market_context] == [
        date(2024, 1, 2),
        date(2024, 1, 3),
        date(2024, 1, 4),
    ]
    assert observation.first_execution_at == datetime(2024, 1, 8, 9, tzinfo=KST)
    assert observation.first_execution_at.utcoffset() == timedelta(hours=9)
    assert observation.instrument_availability.available_at < observation.first_execution_at
    assert all(
        stamp.available_at < observation.first_execution_at
        for stamp in observation.market_context_availability
    )


def test_weekend_disclosure_skips_latest_unavailable_bar_and_identity() -> None:
    calendar = _calendar()
    observation = DailyObservationBuilder(
        calendar,
        _resolver(calendar),
        lookback_sessions=2,
    ).build(
        _disclosure(date(2024, 1, 7), "20240107000001"),
        instruments=[
            _instrument(date(2024, 1, 3)),
            _instrument(date(2024, 1, 4)),
            _instrument(date(2024, 1, 5), isin="KR7999990000"),
        ],
        market_bars=[_bar(session) for session in SESSIONS],
    )

    assert observation.instrument.as_of_date == date(2024, 1, 4)
    assert observation.market_context_end == date(2024, 1, 4)
    assert [bar.trade_date for bar in observation.market_context] == [
        date(2024, 1, 3),
        date(2024, 1, 4),
    ]


def test_availability_equal_to_entry_is_rejected_not_treated_as_input() -> None:
    calendar = _calendar()
    observation = DailyObservationBuilder(
        calendar,
        _resolver(calendar, release_time=time(9)),
        lookback_sessions=1,
    ).build(
        _disclosure(date(2024, 1, 7), "20240107000001"),
        instruments=[
            _instrument(date(2024, 1, 4)),
            _instrument(date(2024, 1, 5), isin="KR7999990000"),
        ],
        market_bars=[_bar(session) for session in SESSIONS],
    )

    assert observation.first_execution_at == datetime(2024, 1, 8, 9, tzinfo=KST)
    assert observation.instrument.as_of_date == date(2024, 1, 4)
    assert observation.market_context_end == date(2024, 1, 4)


def test_builder_requires_an_availability_resolver() -> None:
    with pytest.raises(TypeError):
        DailyObservationBuilder(_calendar(), lookback_sessions=2)  # type: ignore[call-arg]


def test_builder_rejects_a_receipt_day_instrument_mapping() -> None:
    calendar = _calendar()
    with pytest.raises(ValueError, match="instrument identity observation"):
        DailyObservationBuilder(
            calendar,
            _resolver(calendar),
            lookback_sessions=1,
        ).build(
            _disclosure(date(2024, 1, 5), "20240105000001"),
            instruments=[_instrument(date(2024, 1, 5))],
            market_bars=[_bar(session) for session in SESSIONS],
        )


def test_builder_rejects_stale_identity_when_cutoff_snapshot_is_missing() -> None:
    calendar = _calendar()
    with pytest.raises(ValueError, match="available market-context cutoff"):
        DailyObservationBuilder(
            calendar,
            _resolver(calendar),
            lookback_sessions=1,
        ).build(
            _disclosure(date(2024, 1, 5), "20240105000001"),
            instruments=[_instrument(date(2024, 1, 3))],
            market_bars=[_bar(session) for session in SESSIONS],
        )


def test_builder_rejects_ambiguous_same_day_instrument_snapshots() -> None:
    calendar = _calendar()
    with pytest.raises(ValueError, match="Ambiguous"):
        DailyObservationBuilder(
            calendar,
            _resolver(calendar),
            lookback_sessions=2,
        ).build(
            _disclosure(date(2024, 1, 5), "20240105000001"),
            instruments=[
                _instrument(date(2024, 1, 4)),
                _instrument(date(2024, 1, 4), isin="KR7999990000"),
            ],
            market_bars=[_bar(session) for session in SESSIONS],
        )
