from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone

import pytest

from open_source_intelligene.pit import (
    AvailabilityResolutionError,
    CompleteSnapshotRef,
    MarketDayEvidence,
    MarketDayKind,
    NextCompleteBusinessSessionAtTimeResolver,
    NotAvailableAtCutoffError,
    ObservedSessionCalendar,
)


KST = timezone(timedelta(hours=9), "Asia/Seoul")
MARKETS = frozenset({"KOSPI", "KOSDAQ"})


def _snapshot(observed_on: date, market: str) -> CompleteSnapshotRef:
    return CompleteSnapshotRef(
        observed_on=observed_on,
        market=market,
        row_count=10,
        market_bars_sha256="1" * 64,
        instrument_observations_sha256="2" * 64,
        raw_page_sha256s=("3" * 64,),
    )


def _open(observed_on: date) -> MarketDayEvidence:
    return MarketDayEvidence(
        calendar_date=observed_on,
        kind=MarketDayKind.OPEN_COMPLETE,
        snapshots=tuple(_snapshot(observed_on, market) for market in MARKETS),
        opens_at=datetime(observed_on.year, observed_on.month, observed_on.day, 9, tzinfo=KST),
    )


def _closed(observed_on: date, basis: str) -> MarketDayEvidence:
    return MarketDayEvidence(
        calendar_date=observed_on,
        kind=MarketDayKind.CLOSED_VERIFIED,
        closure_basis=basis,
    )


def _calendar(days: tuple[MarketDayEvidence, ...]) -> ObservedSessionCalendar:
    ordered_dates = sorted(day.calendar_date for day in days)
    return ObservedSessionCalendar.from_day_evidence(
        days,
        required_markets=MARKETS,
        coverage_start=ordered_dates[0],
        coverage_end=ordered_dates[-1],
    )


def test_resolver_uses_next_complete_session_at_1300_kst() -> None:
    calendar = _calendar(
        (
            _open(date(2024, 1, 4)),
            _open(date(2024, 1, 5)),
            _closed(date(2024, 1, 6), "weekend"),
            _closed(date(2024, 1, 7), "weekend"),
            _open(date(2024, 1, 8)),
            _open(date(2024, 1, 9)),
        )
    )
    resolver = NextCompleteBusinessSessionAtTimeResolver(calendar)

    weekday = resolver.resolve(date(2024, 1, 4))
    weekend = resolver.resolve(date(2024, 1, 5))

    assert weekday.publication_business_date == date(2024, 1, 5)
    assert weekday.available_at == datetime(2024, 1, 5, 13, tzinfo=KST)
    assert weekend.publication_business_date == date(2024, 1, 8)
    assert weekend.available_at == datetime(2024, 1, 8, 13, tzinfo=KST)
    assert weekend.calendar_fingerprint == calendar.calendar_fingerprint


def test_friday_bar_is_not_available_at_monday_open_but_is_by_tuesday_open() -> None:
    calendar = _calendar(
        (
            _open(date(2024, 1, 5)),
            _closed(date(2024, 1, 6), "weekend"),
            _closed(date(2024, 1, 7), "weekend"),
            _open(date(2024, 1, 8)),
            _open(date(2024, 1, 9)),
        )
    )
    resolver = NextCompleteBusinessSessionAtTimeResolver(calendar)

    with pytest.raises(NotAvailableAtCutoffError, match="not available before"):
        resolver.require_before(date(2024, 1, 5), datetime(2024, 1, 8, 9, tzinfo=KST))

    stamp = resolver.require_before(
        date(2024, 1, 5), datetime(2024, 1, 9, 9, tzinfo=KST)
    )
    assert stamp.available_at == datetime(2024, 1, 8, 13, tzinfo=KST)


def test_continuous_closure_is_resolved_without_a_fixed_day_offset() -> None:
    calendar = _calendar(
        (
            _open(date(2024, 2, 8)),
            _closed(date(2024, 2, 9), "verified-holiday"),
            _closed(date(2024, 2, 10), "weekend"),
            _closed(date(2024, 2, 11), "weekend"),
            _closed(date(2024, 2, 12), "verified-holiday"),
            _open(date(2024, 2, 13)),
            _open(date(2024, 2, 14)),
        )
    )
    resolver = NextCompleteBusinessSessionAtTimeResolver(calendar)

    stamp = resolver.resolve(date(2024, 2, 8))
    assert stamp.available_at == datetime(2024, 2, 13, 13, tzinfo=KST)
    with pytest.raises(NotAvailableAtCutoffError):
        resolver.require_before(
            date(2024, 2, 8),
            datetime(2024, 2, 13, 9, tzinfo=KST),
        )
    assert resolver.require_before(
        date(2024, 2, 8),
        datetime(2024, 2, 14, 9, tzinfo=KST),
    ) == stamp


def test_equality_with_the_execution_cutoff_is_rejected() -> None:
    calendar = _calendar(
        (
            _open(date(2024, 1, 4)),
            _open(date(2024, 1, 5)),
        )
    )
    resolver = NextCompleteBusinessSessionAtTimeResolver(
        calendar,
        release_time=time(9, 0),
        policy_id="test-next-session-open/v1",
    )

    with pytest.raises(NotAvailableAtCutoffError):
        resolver.require_before(date(2024, 1, 4), datetime(2024, 1, 5, 9, tzinfo=KST))


def test_resolver_rejects_legacy_calendar_and_unresolved_last_session() -> None:
    legacy = ObservedSessionCalendar([date(2024, 1, 4), date(2024, 1, 5)])
    with pytest.raises(AvailabilityResolutionError, match="evidence-backed"):
        NextCompleteBusinessSessionAtTimeResolver(legacy)

    calendar = _calendar(
        (
            _open(date(2024, 1, 4)),
            _open(date(2024, 1, 5)),
        )
    )
    resolver = NextCompleteBusinessSessionAtTimeResolver(calendar)
    with pytest.raises(AvailabilityResolutionError, match="unresolved"):
        resolver.resolve(date(2024, 1, 5))


def test_cutoff_must_be_timezone_aware() -> None:
    calendar = _calendar(
        (
            _open(date(2024, 1, 4)),
            _open(date(2024, 1, 5)),
        )
    )
    resolver = NextCompleteBusinessSessionAtTimeResolver(calendar)

    with pytest.raises(ValueError, match="timezone-aware"):
        resolver.require_before(date(2024, 1, 4), datetime(2024, 1, 5, 14))
