"""Build the model's daily point-in-time observation from canonical source rows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ..ingestion.models import DisclosureRecord, InstrumentSnapshot, MarketBar
from .calendar import ObservedSessionCalendar, PointInTimeWindow


@dataclass(frozen=True, slots=True)
class DisclosureMarketObservation:
    """One model-ready, pre-label observation with no semantic event feature."""

    disclosure: DisclosureRecord
    instrument: InstrumentSnapshot
    window: PointInTimeWindow
    market_context: tuple[MarketBar, ...]

    def __post_init__(self) -> None:
        if not self.market_context:
            raise ValueError("A point-in-time observation needs market context")
        if self.market_context[-1].trade_date != self.window.market_context_end:
            raise ValueError("Market context must end at the declared point-in-time cutoff")


class DailyObservationBuilder:
    """Join DART and KRX only through identifiers available at the context cutoff."""

    def __init__(self, calendar: ObservedSessionCalendar, *, lookback_sessions: int = 60) -> None:
        if lookback_sessions <= 0:
            raise ValueError("lookback_sessions must be positive")
        self._calendar = calendar
        self._lookback_sessions = lookback_sessions

    def build(
        self,
        disclosure: DisclosureRecord,
        *,
        instruments: Iterable[InstrumentSnapshot],
        market_bars: Iterable[MarketBar],
    ) -> DisclosureMarketObservation:
        """Create an issuer observation or reject insufficient historical evidence.

        The DART stock code is only resolved against a KRX instrument-master
        snapshot no later than the market-context cutoff.  This prevents a
        future identifier mapping from silently correcting a historical sample.
        """

        if disclosure.stock_code is None:
            raise ValueError(f"Disclosure {disclosure.rcept_no} has no listed stock code")
        window = self._calendar.point_in_time_window(disclosure.receipt_date)
        instrument = self._resolve_instrument(disclosure.stock_code, instruments, window)
        expected_sessions = self._expected_context_sessions(window)

        bars_by_date: dict[object, MarketBar] = {}
        for bar in market_bars:
            if bar.ticker != instrument.ticker:
                continue
            if bar.trade_date > window.market_context_end:
                continue
            if bar.trade_date in bars_by_date:
                raise ValueError(
                    f"Duplicate KRX bar for {instrument.ticker} on {bar.trade_date.isoformat()}"
                )
            bars_by_date[bar.trade_date] = bar

        missing = [session for session in expected_sessions if session not in bars_by_date]
        if missing:
            missing_dates = ", ".join(session.isoformat() for session in missing[:3])
            raise ValueError(
                f"Insufficient pre-event KRX history for {instrument.ticker}; missing {missing_dates}"
            )
        context = tuple(bars_by_date[session] for session in expected_sessions)
        self._calendar.assert_context_is_available((bar.trade_date for bar in context), window)
        return DisclosureMarketObservation(
            disclosure=disclosure,
            instrument=instrument,
            window=window,
            market_context=context,
        )

    def _expected_context_sessions(self, window: PointInTimeWindow) -> tuple[object, ...]:
        cutoff_index = self._calendar.sessions.index(window.market_context_end)
        start_index = cutoff_index - self._lookback_sessions + 1
        if start_index < 0:
            raise ValueError("Observed calendar does not contain enough pre-event sessions")
        return self._calendar.sessions[start_index : cutoff_index + 1]

    @staticmethod
    def _resolve_instrument(
        stock_code: str,
        instruments: Iterable[InstrumentSnapshot],
        window: PointInTimeWindow,
    ) -> InstrumentSnapshot:
        candidates = [
            instrument
            for instrument in instruments
            if instrument.ticker == stock_code and instrument.as_of_date <= window.market_context_end
        ]
        if not candidates:
            raise ValueError(
                f"No KRX instrument-master snapshot for ticker {stock_code} at the point-in-time cutoff"
            )
        latest_as_of_date = max(instrument.as_of_date for instrument in candidates)
        latest_candidates = {
            instrument for instrument in candidates if instrument.as_of_date == latest_as_of_date
        }
        if len(latest_candidates) != 1:
            raise ValueError(
                "Ambiguous KRX instrument-master snapshot for "
                f"ticker {stock_code} at {latest_as_of_date.isoformat()}"
            )
        return next(iter(latest_candidates))
