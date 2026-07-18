"""Document-bound daily training examples with explicit post-execution labels.

The model input is deliberately free of a hand-authored event class.  This
module only joins a provenance-preserving document bundle to a point-in-time
market observation and retains the raw future market path as a target.  A later
decoder may choose a probabilistic target parameterisation without changing
which source bars were eligible.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Iterable

from ..document import DocumentBundleRef
from ..ingestion.models import DisclosureRecord, InstrumentSnapshot, MarketBar
from .calendar import ObservedSessionCalendar
from .observations import DailyObservationBuilder, DisclosureMarketObservation


@dataclass(frozen=True, slots=True)
class ExecutionPathTarget:
    """One transparent label derived from an eligible future market path."""

    horizon_sessions: int
    exit_session: date
    open_to_close_return: Decimal


@dataclass(frozen=True, slots=True)
class ExecutionPathLabel:
    """Raw future bars beginning at the first executable session open.

    ``bars[0]`` is the bar on which a position may first be opened.  A horizon
    of one therefore exits at that same session's close; a horizon of three
    exits at the close of the third observed session.  The raw bars remain the
    canonical label so downstream model code does not need to reconstruct them
    from a later, potentially different, market snapshot.
    """

    entry_session: date
    entry_open_price: Decimal
    bars: tuple[MarketBar, ...]
    horizons: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.bars:
            raise ValueError("An execution label needs at least one future market bar")
        if self.bars[0].trade_date != self.entry_session:
            raise ValueError("The first future bar must be the declared execution session")
        if self.bars[0].open_price != self.entry_open_price:
            raise ValueError("The label entry price must equal the first eligible bar open")
        if self.entry_open_price <= 0:
            raise ValueError("The first eligible execution open must be positive")
        if not self.horizons or any(horizon <= 0 for horizon in self.horizons):
            raise ValueError("At least one positive label horizon is required")
        if tuple(sorted(set(self.horizons))) != self.horizons:
            raise ValueError("Label horizons must be unique and sorted ascending")
        if self.horizons[-1] > len(self.bars):
            raise ValueError("Label horizons extend beyond the retained future market path")

        previous_date: date | None = None
        for bar in self.bars:
            if previous_date is not None and bar.trade_date <= previous_date:
                raise ValueError("Future market bars must be strictly ordered by session")
            if bar.close_price <= 0:
                raise ValueError("A positive close is required for every labelled future session")
            previous_date = bar.trade_date

    def target_for(self, horizon_sessions: int) -> ExecutionPathTarget:
        """Return the transparent open-to-close target for one declared horizon."""

        if horizon_sessions not in self.horizons:
            raise ValueError(f"Horizon {horizon_sessions} is not declared for this label")
        exit_bar = self.bars[horizon_sessions - 1]
        return ExecutionPathTarget(
            horizon_sessions=horizon_sessions,
            exit_session=exit_bar.trade_date,
            open_to_close_return=(exit_bar.close_price / self.entry_open_price) - Decimal("1"),
        )

    @property
    def targets(self) -> tuple[ExecutionPathTarget, ...]:
        """Materialise targets only from the raw, already-bound future bars."""

        return tuple(self.target_for(horizon) for horizon in self.horizons)


@dataclass(frozen=True, slots=True)
class DocumentMarketExample:
    """One model-ready DART document reference, context, and future path label."""

    document: DocumentBundleRef
    observation: DisclosureMarketObservation
    label: ExecutionPathLabel

    def __post_init__(self) -> None:
        if self.document.rcept_no != self.observation.disclosure.rcept_no:
            raise ValueError("Document bundle receipt number must match the DART disclosure")
        if self.label.entry_session != self.observation.window.first_execution_session:
            raise ValueError("Future label must start at the observation's first executable session")

    @property
    def disclosure(self) -> DisclosureRecord:
        """Expose the immutable filing metadata without duplicating it."""

        return self.observation.disclosure

    @property
    def instrument(self) -> InstrumentSnapshot:
        """Expose the point-in-time resolved KRX instrument."""

        return self.observation.instrument


class DailyDatasetExampleBuilder:
    """Build a complete daily document-to-market example without leakage.

    The builder can be fully tested with local fixture rows.  It does not need a
    live KRX credential; an ingestion adapter can supply the official snapshots
    once their real response schema has been verified.
    """

    def __init__(
        self,
        calendar: ObservedSessionCalendar,
        *,
        lookback_sessions: int = 60,
        horizons: Iterable[int] = (1, 3, 5),
    ) -> None:
        normalized_horizons = tuple(horizons)
        if not normalized_horizons or any(horizon <= 0 for horizon in normalized_horizons):
            raise ValueError("At least one positive label horizon is required")
        if tuple(sorted(set(normalized_horizons))) != normalized_horizons:
            raise ValueError("Label horizons must be unique and sorted ascending")
        self._calendar = calendar
        self._horizons = normalized_horizons
        self._observation_builder = DailyObservationBuilder(
            calendar, lookback_sessions=lookback_sessions
        )

    def build(
        self,
        disclosure: DisclosureRecord,
        *,
        document: DocumentBundleRef,
        instruments: Iterable[InstrumentSnapshot],
        market_bars: Iterable[MarketBar],
    ) -> DocumentMarketExample:
        """Join one exact document bundle, pre-event context, and future labels."""

        if document.rcept_no != disclosure.rcept_no:
            raise ValueError("Document bundle receipt number must match the DART disclosure")

        bars = tuple(market_bars)
        observation = self._observation_builder.build(
            disclosure,
            instruments=instruments,
            market_bars=bars,
        )
        label = self._build_label(observation, bars)
        return DocumentMarketExample(document=document, observation=observation, label=label)

    def _build_label(
        self,
        observation: DisclosureMarketObservation,
        market_bars: tuple[MarketBar, ...],
    ) -> ExecutionPathLabel:
        entry_session = observation.window.first_execution_session
        entry_index = self._calendar.sessions.index(entry_session)
        exclusive_end = entry_index + self._horizons[-1]
        if exclusive_end > len(self._calendar.sessions):
            raise ValueError("Observed calendar does not contain enough post-execution sessions")
        expected_sessions = self._calendar.sessions[entry_index:exclusive_end]

        bars_by_date: dict[date, MarketBar] = {}
        for bar in market_bars:
            if bar.ticker != observation.instrument.ticker:
                continue
            if bar.trade_date not in expected_sessions:
                continue
            if bar.trade_date in bars_by_date:
                raise ValueError(
                    f"Duplicate KRX label bar for {bar.ticker} on {bar.trade_date.isoformat()}"
                )
            bars_by_date[bar.trade_date] = bar

        missing = [session for session in expected_sessions if session not in bars_by_date]
        if missing:
            missing_dates = ", ".join(session.isoformat() for session in missing[:3])
            raise ValueError(
                "Insufficient post-execution KRX history for "
                f"{observation.instrument.ticker}; missing {missing_dates}"
            )

        future_bars = tuple(bars_by_date[session] for session in expected_sessions)
        entry_open = future_bars[0].open_price
        if entry_open is None:
            raise ValueError("The first eligible execution session has no open price")
        return ExecutionPathLabel(
            entry_session=entry_session,
            entry_open_price=entry_open,
            bars=future_bars,
            horizons=self._horizons,
        )
