from __future__ import annotations

from datetime import date

import pytest

from open_source_intelligene.pit import ObservedSessionCalendar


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
