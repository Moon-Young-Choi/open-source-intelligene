"""Calendar rules derived from observed KRX sessions, not hard-coded holidays."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import date
from typing import Iterable


@dataclass(frozen=True, slots=True)
class PointInTimeWindow:
    """The conservative daily-MVP timing contract for one DART receipt date."""

    receipt_date: date
    market_context_end: date
    first_execution_session: date

    def __post_init__(self) -> None:
        if self.market_context_end >= self.first_execution_session:
            raise ValueError("Market context must end before the first executable session")


class ObservedSessionCalendar:
    """Resolve sessions from actual KRX daily snapshots rather than a holiday table."""

    def __init__(self, sessions: Iterable[date]) -> None:
        normalized = tuple(sorted(set(sessions)))
        if len(normalized) < 2:
            raise ValueError("At least two observed KRX sessions are required")
        self._sessions = normalized

    @property
    def sessions(self) -> tuple[date, ...]:
        return self._sessions

    def point_in_time_window(self, receipt_date: date) -> PointInTimeWindow:
        """Use D−1 context and the first session strictly after the receipt date.

        The strict inequality deliberately delays even a pre-open weekday filing to
        the following session.  That makes the daily MVP API-only and conservative.
        """

        context_index = bisect_left(self._sessions, receipt_date) - 1
        execution_index = bisect_right(self._sessions, receipt_date)
        if context_index < 0 or execution_index >= len(self._sessions):
            raise ValueError("Receipt date falls outside the observed session range")
        return PointInTimeWindow(
            receipt_date=receipt_date,
            market_context_end=self._sessions[context_index],
            first_execution_session=self._sessions[execution_index],
        )

    def assert_context_is_available(self, context_dates: Iterable[date], window: PointInTimeWindow) -> None:
        """Reject an encoder context that leaks receipt-day or later market bars."""

        latest = max(context_dates, default=None)
        if latest is not None and latest > window.market_context_end:
            raise ValueError(
                "Market context includes a receipt-day or future session: "
                f"{latest.isoformat()} > {window.market_context_end.isoformat()}"
            )
