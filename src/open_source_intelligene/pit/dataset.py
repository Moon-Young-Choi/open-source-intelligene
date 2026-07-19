"""Document-bound daily training examples with explicit post-execution labels.

The model input is deliberately free of a hand-authored event class.  This
module only joins a provenance-preserving document bundle to a point-in-time
market observation and retains the raw future market path as a target.  A later
decoder may choose a probabilistic target parameterisation without changing
which source bars were eligible.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Iterable

from ..document import DocumentBundleRef
from ..ingestion.models import DisclosureRecord, InstrumentSnapshot, MarketBar
from .availability import AvailabilityResolver
from .calendar import ObservedSessionCalendar
from .errors import (
    EntryOpenError,
    IdentityAmbiguousError,
    IdentityContinuityError,
    LabelBarError,
)
from .observations import DailyObservationBuilder, DisclosureMarketObservation


def _is_aware(value: datetime) -> bool:
    return value.tzinfo is not None and value.utcoffset() is not None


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

    entry_at: datetime
    entry_open_price: Decimal
    bars: tuple[MarketBar, ...]
    instruments: tuple[InstrumentSnapshot, ...]
    horizons: tuple[int, ...]

    def __post_init__(self) -> None:
        if not _is_aware(self.entry_at):
            raise ValueError("The label entry time must be timezone-aware")
        if not self.bars:
            raise ValueError("An execution label needs at least one future market bar")
        if len(self.bars) != len(self.instruments):
            raise ValueError("Every future label bar requires a same-date identity")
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
        label_isin = self.instruments[0].isin
        for bar, instrument in zip(self.bars, self.instruments, strict=True):
            if previous_date is not None and bar.trade_date <= previous_date:
                raise ValueError("Future market bars must be strictly ordered by session")
            if instrument.as_of_date != bar.trade_date:
                raise ValueError("Future bar and identity dates must match")
            if instrument.isin != label_isin:
                raise ValueError("Future label cannot cross an ISIN continuity boundary")
            if bar.ticker != instrument.ticker or bar.market != instrument.market:
                raise ValueError("Every future bar must match its same-date identity")
            if bar.name != instrument.name or bar.listed_shares != instrument.listed_shares:
                raise ValueError("Future bar and same-row identity fields must match")
            if bar.close_price <= 0:
                raise ValueError("A positive close is required for every labelled future session")
            previous_date = bar.trade_date

    @property
    def entry_session(self) -> date:
        """Expose the session date while retaining ``entry_at`` as the contract."""

        return self.entry_at.date()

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
        if self.label.entry_at != self.observation.first_execution_at:
            raise ValueError("Future label must start at the observation's first executable session")
        if self.label.instruments[0].isin != self.observation.instrument.isin:
            raise ValueError("Input and label paths must retain one ISIN")
        context_dates = {bar.trade_date for bar in self.observation.market_context}
        label_dates = {bar.trade_date for bar in self.label.bars}
        if context_dates & label_dates:
            raise ValueError("Future label bars must remain separate from model inputs")

    @property
    def disclosure(self) -> DisclosureRecord:
        """Expose the immutable filing metadata without duplicating it."""

        return self.observation.disclosure

    @property
    def instrument(self) -> InstrumentSnapshot:
        """Expose the point-in-time resolved instrument."""

        return self.observation.instrument


class DailyDatasetExampleBuilder:
    """Build a complete daily document-to-market example without leakage.

    The builder can be fully tested with local fixture rows. It does not need a
    live price-source credential; an ingestion adapter can supply official snapshots
    once their real response schema has been verified.
    """

    def __init__(
        self,
        calendar: ObservedSessionCalendar,
        availability_resolver: AvailabilityResolver,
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
            calendar,
            availability_resolver,
            lookback_sessions=lookback_sessions,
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
        instrument_rows = tuple(instruments)
        input_candidate_bars = tuple(
            bar for bar in bars if bar.trade_date < disclosure.receipt_date
        )
        observation = self._observation_builder.build(
            disclosure,
            instruments=instrument_rows,
            market_bars=input_candidate_bars,
        )
        label = self._build_label(observation, bars, instrument_rows)
        return DocumentMarketExample(document=document, observation=observation, label=label)

    def _build_label(
        self,
        observation: DisclosureMarketObservation,
        market_bars: tuple[MarketBar, ...],
        instruments: tuple[InstrumentSnapshot, ...],
    ) -> ExecutionPathLabel:
        entry_session = observation.first_execution_session
        entry_index = self._calendar.sessions.index(entry_session)
        exclusive_end = entry_index + self._horizons[-1]
        if exclusive_end > len(self._calendar.sessions):
            raise LabelBarError(
                "Observed calendar does not contain enough post-execution sessions"
            )
        expected_sessions = self._calendar.sessions[entry_index:exclusive_end]

        instruments_by_date: dict[date, InstrumentSnapshot] = {}
        for instrument in instruments:
            if instrument.as_of_date not in expected_sessions:
                continue
            if instrument.isin != observation.instrument.isin:
                continue
            if instrument.as_of_date in instruments_by_date:
                raise IdentityAmbiguousError(
                    "Ambiguous same-ISIN label identity at "
                    f"{instrument.as_of_date.isoformat()}"
                )
            instruments_by_date[instrument.as_of_date] = instrument
        missing_identities = [
            session for session in expected_sessions if session not in instruments_by_date
        ]
        if missing_identities:
            missing_dates = ", ".join(
                session.isoformat() for session in missing_identities[:3]
            )
            raise IdentityContinuityError(
                "Insufficient exact same-ISIN label identity history; missing "
                + missing_dates
            )

        bars_by_date: dict[date, MarketBar] = {}
        for bar in market_bars:
            if bar.trade_date not in expected_sessions:
                continue
            daily_identity = instruments_by_date[bar.trade_date]
            if bar.ticker != daily_identity.ticker or bar.market != daily_identity.market:
                continue
            if bar.trade_date in bars_by_date:
                raise LabelBarError(
                    f"Duplicate label bar for {bar.ticker} on {bar.trade_date.isoformat()}"
                )
            bars_by_date[bar.trade_date] = bar

        missing = [session for session in expected_sessions if session not in bars_by_date]
        if missing:
            missing_dates = ", ".join(session.isoformat() for session in missing[:3])
            raise LabelBarError(
                "Insufficient post-execution market history for "
                f"{observation.instrument.ticker}; missing {missing_dates}"
            )

        future_bars = tuple(bars_by_date[session] for session in expected_sessions)
        entry_open = future_bars[0].open_price
        if entry_open is None or entry_open <= 0:
            raise EntryOpenError(
                "The first eligible execution session has no open price or it is non-positive"
            )
        return ExecutionPathLabel(
            entry_at=observation.first_execution_at,
            entry_open_price=entry_open,
            bars=future_bars,
            instruments=tuple(
                instruments_by_date[session] for session in expected_sessions
            ),
            horizons=self._horizons,
        )
