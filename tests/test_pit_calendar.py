from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from open_source_intelligene.pit import (
    CalendarCoverageError,
    CalendarEvidenceError,
    CompleteSnapshotRef,
    MarketDayEvidence,
    MarketDayKind,
    ObservedSessionCalendar,
)


KST = timezone(timedelta(hours=9), "Asia/Seoul")
REQUIRED_MARKETS = frozenset({"KOSPI", "KOSDAQ"})


def _snapshot(observed_on: date, market: str, *, row_count: int = 1) -> CompleteSnapshotRef:
    return CompleteSnapshotRef(
        observed_on=observed_on,
        market=market,
        row_count=row_count,
        market_bars_sha256="a" * 64,
        instrument_observations_sha256="b" * 64,
        raw_page_sha256s=("c" * 64,),
    )


def _open_day(observed_on: date) -> MarketDayEvidence:
    return MarketDayEvidence(
        calendar_date=observed_on,
        kind=MarketDayKind.OPEN_COMPLETE,
        snapshots=tuple(_snapshot(observed_on, market) for market in REQUIRED_MARKETS),
        opens_at=datetime(observed_on.year, observed_on.month, observed_on.day, 9, tzinfo=KST),
    )


def _closed_day(observed_on: date, basis: str = "weekend") -> MarketDayEvidence:
    return MarketDayEvidence(
        calendar_date=observed_on,
        kind=MarketDayKind.CLOSED_VERIFIED,
        closure_basis=basis,
    )


def _evidence_calendar() -> ObservedSessionCalendar:
    days = (
        _open_day(date(2024, 1, 4)),
        _open_day(date(2024, 1, 5)),
        _closed_day(date(2024, 1, 6)),
        _closed_day(date(2024, 1, 7)),
        _open_day(date(2024, 1, 8)),
        _open_day(date(2024, 1, 9)),
    )
    return ObservedSessionCalendar.from_day_evidence(
        days,
        required_markets=REQUIRED_MARKETS,
        coverage_start=date(2024, 1, 4),
        coverage_end=date(2024, 1, 9),
    )


def test_daily_mvp_delays_a_friday_filing_to_the_next_session() -> None:
    calendar = ObservedSessionCalendar(
        [date(2024, 1, 4), date(2024, 1, 5), date(2024, 1, 8), date(2024, 1, 9)]
    )

    window = calendar.point_in_time_window(date(2024, 1, 5))

    assert window.market_context_end == date(2024, 1, 4)
    assert window.first_execution_session == date(2024, 1, 8)


def test_weekend_filing_uses_prior_observed_session_for_context() -> None:
    calendar = ObservedSessionCalendar(
        [date(2024, 1, 4), date(2024, 1, 5), date(2024, 1, 8), date(2024, 1, 9)]
    )

    window = calendar.point_in_time_window(date(2024, 1, 7))

    assert window.market_context_end == date(2024, 1, 5)
    assert window.first_execution_session == date(2024, 1, 8)


def test_context_validator_rejects_receipt_day_market_bars() -> None:
    calendar = ObservedSessionCalendar(
        [date(2024, 1, 4), date(2024, 1, 5), date(2024, 1, 8), date(2024, 1, 9)]
    )
    window = calendar.point_in_time_window(date(2024, 1, 5))

    with pytest.raises(ValueError, match="future session"):
        calendar.assert_context_is_available([date(2024, 1, 4), date(2024, 1, 5)], window)


def test_evidence_calendar_requires_both_markets_for_each_open_session() -> None:
    incomplete_open = MarketDayEvidence(
        calendar_date=date(2024, 1, 4),
        kind=MarketDayKind.OPEN_COMPLETE,
        snapshots=(_snapshot(date(2024, 1, 4), "KOSPI"),),
        opens_at=datetime(2024, 1, 4, 9, tzinfo=KST),
    )

    with pytest.raises(CalendarEvidenceError, match="exactly every configured market"):
        ObservedSessionCalendar.from_day_evidence(
            (
                incomplete_open,
                _open_day(date(2024, 1, 5)),
            ),
            required_markets=REQUIRED_MARKETS,
            coverage_start=date(2024, 1, 4),
            coverage_end=date(2024, 1, 5),
        )


def test_evidence_calendar_does_not_treat_an_unclassified_weekday_as_a_holiday() -> None:
    with pytest.raises(CalendarCoverageError, match="Unclassified calendar day"):
        ObservedSessionCalendar.from_day_evidence(
            (
                _open_day(date(2024, 1, 4)),
                _open_day(date(2024, 1, 6)),
            ),
            required_markets=REQUIRED_MARKETS,
            coverage_start=date(2024, 1, 4),
            coverage_end=date(2024, 1, 6),
        )


def test_verified_empty_both_market_snapshots_can_prove_a_non_session() -> None:
    holiday = MarketDayEvidence(
        calendar_date=date(2024, 1, 5),
        kind=MarketDayKind.CLOSED_VERIFIED,
        snapshots=tuple(
            _snapshot(date(2024, 1, 5), market, row_count=0)
            for market in REQUIRED_MARKETS
        ),
        closure_basis="both-markets-empty",
    )
    calendar = ObservedSessionCalendar.from_day_evidence(
        (
            _open_day(date(2024, 1, 4)),
            holiday,
            _closed_day(date(2024, 1, 6)),
            _closed_day(date(2024, 1, 7)),
            _open_day(date(2024, 1, 8)),
        ),
        required_markets=REQUIRED_MARKETS,
        coverage_start=date(2024, 1, 4),
        coverage_end=date(2024, 1, 8),
    )

    assert calendar.sessions == (date(2024, 1, 4), date(2024, 1, 8))
    assert calendar.first_session_after(date(2024, 1, 5)).session_date == date(2024, 1, 8)


def test_calendar_fingerprint_is_independent_of_input_order() -> None:
    first = _evidence_calendar()
    reversed_days = tuple(
        reversed(
            (
                _open_day(date(2024, 1, 4)),
                _open_day(date(2024, 1, 5)),
                _closed_day(date(2024, 1, 6)),
                _closed_day(date(2024, 1, 7)),
                _open_day(date(2024, 1, 8)),
                _open_day(date(2024, 1, 9)),
            )
        )
    )
    second = ObservedSessionCalendar.from_day_evidence(
        reversed_days,
        required_markets=reversed(tuple(REQUIRED_MARKETS)),
        coverage_start=date(2024, 1, 4),
        coverage_end=date(2024, 1, 9),
    )

    assert first.calendar_fingerprint == second.calendar_fingerprint


def test_date_only_calendar_has_no_availability_evidence() -> None:
    calendar = ObservedSessionCalendar([date(2024, 1, 4), date(2024, 1, 5)])

    with pytest.raises(CalendarEvidenceError, match="evidence-backed"):
        calendar.require_evidence_backed()


def test_evidence_calendar_cannot_fall_back_to_a_date_only_window() -> None:
    calendar = _evidence_calendar()

    with pytest.raises(CalendarEvidenceError, match="availability-aware"):
        calendar.point_in_time_window(date(2024, 1, 5))
