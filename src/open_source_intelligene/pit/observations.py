"""Build availability-gated model inputs from canonical source rows."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Iterable

from ..ingestion.models import DisclosureRecord, InstrumentSnapshot, MarketBar
from .availability import (
    AvailabilityResolver,
    AvailabilityStamp,
    NotAvailableAtCutoffError,
)
from .calendar import CalendarCoverageError, ObservedSessionCalendar
from .errors import (
    ContextBarError,
    EntrySessionUnavailableError,
    IdentityAmbiguousError,
    IdentityContinuityError,
    IdentityUnresolvedError,
    InsufficientContextError,
)


def _is_aware(value: datetime) -> bool:
    return value.tzinfo is not None and value.utcoffset() is not None


@dataclass(frozen=True, slots=True)
class DisclosureMarketObservation:
    """One model input whose identity and bars were available before execution."""

    disclosure: DisclosureRecord
    instrument: InstrumentSnapshot
    instrument_availability: AvailabilityStamp
    first_execution_at: datetime
    market_context: tuple[MarketBar, ...]
    market_context_instruments: tuple[InstrumentSnapshot, ...]
    market_context_availability: tuple[AvailabilityStamp, ...]

    def __post_init__(self) -> None:
        if not _is_aware(self.first_execution_at):
            raise ValueError("The first execution time must be timezone-aware")
        if self.first_execution_at.date() <= self.disclosure.receipt_date:
            raise ValueError("Execution must begin on a session after the DART receipt date")
        if not self.market_context:
            raise ValueError("A point-in-time observation needs market context")
        if len(self.market_context) != len(self.market_context_availability):
            raise ValueError("Every market-context bar requires an availability stamp")
        if len(self.market_context) != len(self.market_context_instruments):
            raise ValueError("Every market-context bar requires a same-date identity")
        if self.instrument.ticker != self.disclosure.stock_code:
            raise ValueError("The resolved instrument must match the DART stock code")
        if self.instrument.as_of_date >= self.disclosure.receipt_date:
            raise ValueError("Instrument identity must predate the DART receipt date")
        if self.instrument.as_of_date != self.market_context[-1].trade_date:
            raise ValueError("Instrument identity must match the market-context cutoff date")
        if self.instrument != self.market_context_instruments[-1]:
            raise ValueError("Resolved instrument must be the exact cutoff identity row")
        if self.instrument_availability.data_date != self.instrument.as_of_date:
            raise ValueError("Instrument availability must describe its identity observation")
        if self.instrument_availability.available_at >= self.first_execution_at:
            raise ValueError("Instrument identity was not available before first execution")

        previous_date: date | None = None
        for bar, identity, stamp in zip(
            self.market_context,
            self.market_context_instruments,
            self.market_context_availability,
            strict=True,
        ):
            if identity.as_of_date != bar.trade_date:
                raise ValueError("Market context identity and bar dates must match")
            if identity.isin != self.instrument.isin:
                raise ValueError("Market context cannot cross an ISIN continuity boundary")
            if bar.ticker != identity.ticker or bar.market != identity.market:
                raise ValueError("Every market-context bar must match its same-date identity")
            if bar.name != identity.name or bar.listed_shares != identity.listed_shares:
                raise ValueError("Market bar and same-row identity fields must match")
            if bar.trade_date >= self.disclosure.receipt_date:
                raise ValueError("Market context must predate the DART receipt date")
            if previous_date is not None and bar.trade_date <= previous_date:
                raise ValueError("Market-context bars must be strictly ordered by session")
            if stamp.data_date != bar.trade_date:
                raise ValueError("Market-bar availability must describe the same trade date")
            if stamp.available_at >= self.first_execution_at:
                raise ValueError("A market-context bar was not available before first execution")
            if (
                stamp.policy_id != self.instrument_availability.policy_id
                or stamp.calendar_fingerprint
                != self.instrument_availability.calendar_fingerprint
            ):
                raise ValueError("Availability stamps must use one policy and calendar")
            previous_date = bar.trade_date

        if self.instrument_availability != self.market_context_availability[-1]:
            raise ValueError(
                "Instrument identity and cutoff bar must share availability provenance"
            )

    @property
    def first_execution_session(self) -> date:
        """Return the civil session date without discarding the canonical timestamp."""

        return self.first_execution_at.date()

    @property
    def market_context_end(self) -> date:
        """Return the latest actually eligible input date."""

        return self.market_context[-1].trade_date


class DailyObservationBuilder:
    """Join DART, identity, and market rows under one strict availability cutoff."""

    def __init__(
        self,
        calendar: ObservedSessionCalendar,
        availability_resolver: AvailabilityResolver,
        *,
        lookback_sessions: int = 60,
    ) -> None:
        if lookback_sessions <= 0:
            raise ValueError("lookback_sessions must be positive")
        self._calendar = calendar
        self._availability_resolver = availability_resolver
        self._lookback_sessions = lookback_sessions

    def build(
        self,
        disclosure: DisclosureRecord,
        *,
        instruments: Iterable[InstrumentSnapshot],
        market_bars: Iterable[MarketBar],
    ) -> DisclosureMarketObservation:
        """Create an input observation or fail closed on missing timing evidence."""

        if disclosure.stock_code is None:
            raise ValueError(f"Disclosure {disclosure.rcept_no} has no listed stock code")

        try:
            execution_session = self._calendar.first_session_after(disclosure.receipt_date)
        except CalendarCoverageError as error:
            raise EntrySessionUnavailableError(
                "No complete execution session exists after the disclosure"
            ) from error
        first_execution_at = execution_session.opens_at
        expected_sessions, availability_by_date = self._eligible_context_sessions(
            disclosure.receipt_date,
            first_execution_at,
        )
        instrument_rows = tuple(instruments)
        instrument, instrument_availability = self._resolve_instrument(
            disclosure.stock_code,
            expected_sessions[-1],
            first_execution_at,
            instrument_rows,
        )
        context_instruments = self._resolve_context_instruments(
            instrument,
            expected_sessions,
            instrument_rows,
        )

        expected_dates = frozenset(expected_sessions)
        identity_by_date = {
            identity.as_of_date: identity for identity in context_instruments
        }
        bars_by_date: dict[date, MarketBar] = {}
        for bar in market_bars:
            if bar.trade_date not in expected_dates:
                continue
            daily_identity = identity_by_date[bar.trade_date]
            if bar.ticker != daily_identity.ticker or bar.market != daily_identity.market:
                continue
            if bar.trade_date in bars_by_date:
                raise ContextBarError(
                    f"Duplicate market bar for {instrument.ticker} on "
                    f"{bar.trade_date.isoformat()}"
                )
            bars_by_date[bar.trade_date] = bar

        missing = [session for session in expected_sessions if session not in bars_by_date]
        if missing:
            missing_dates = ", ".join(session.isoformat() for session in missing[:3])
            raise ContextBarError(
                f"Insufficient available pre-event market history for {instrument.ticker}; "
                f"missing {missing_dates}"
            )

        context = tuple(bars_by_date[session] for session in expected_sessions)
        context_availability = tuple(
            availability_by_date[session] for session in expected_sessions
        )
        return DisclosureMarketObservation(
            disclosure=disclosure,
            instrument=instrument,
            instrument_availability=instrument_availability,
            first_execution_at=first_execution_at,
            market_context=context,
            market_context_instruments=context_instruments,
            market_context_availability=context_availability,
        )

    def _eligible_context_sessions(
        self,
        receipt_date: date,
        first_execution_at: datetime,
    ) -> tuple[tuple[date, ...], dict[date, AvailabilityStamp]]:
        eligible: list[tuple[date, AvailabilityStamp]] = []
        for session in reversed(self._calendar.sessions_before(receipt_date)):
            try:
                stamp = self._availability_resolver.require_before(
                    session.session_date,
                    first_execution_at,
                )
            except NotAvailableAtCutoffError:
                continue
            self._require_builder_calendar(stamp)
            eligible.append((session.session_date, stamp))
            if len(eligible) == self._lookback_sessions:
                break

        if len(eligible) < self._lookback_sessions:
            raise InsufficientContextError(
                "Evidence-backed calendar does not contain enough available "
                "pre-event sessions"
            )
        eligible.reverse()
        sessions = tuple(session for session, _ in eligible)
        return sessions, {session: stamp for session, stamp in eligible}

    def _resolve_instrument(
        self,
        stock_code: str,
        context_cutoff: date,
        first_execution_at: datetime,
        instruments: Iterable[InstrumentSnapshot],
    ) -> tuple[InstrumentSnapshot, AvailabilityStamp]:
        candidates: list[tuple[InstrumentSnapshot, AvailabilityStamp]] = []
        for instrument in instruments:
            if instrument.ticker != stock_code or instrument.as_of_date != context_cutoff:
                continue
            try:
                stamp = self._availability_resolver.require_before(
                    instrument.as_of_date,
                    first_execution_at,
                )
            except NotAvailableAtCutoffError:
                continue
            self._require_builder_calendar(stamp)
            candidates.append((instrument, stamp))

        if not candidates:
            raise IdentityUnresolvedError(
                f"No instrument identity observation for ticker {stock_code} at the "
                "available market-context cutoff"
            )
        candidates_by_identity = dict(candidates)
        if len(candidates_by_identity) != 1:
            raise IdentityAmbiguousError(
                "Ambiguous instrument identity observation for "
                f"ticker {stock_code} at {context_cutoff.isoformat()}"
            )
        return next(iter(candidates_by_identity.items()))

    @staticmethod
    def _resolve_context_instruments(
        cutoff_instrument: InstrumentSnapshot,
        expected_sessions: tuple[date, ...],
        instruments: tuple[InstrumentSnapshot, ...],
    ) -> tuple[InstrumentSnapshot, ...]:
        expected = frozenset(expected_sessions)
        by_date: dict[date, InstrumentSnapshot] = {}
        for instrument in instruments:
            if instrument.as_of_date not in expected or instrument.isin != cutoff_instrument.isin:
                continue
            if instrument.as_of_date in by_date:
                raise IdentityAmbiguousError(
                    "Ambiguous same-ISIN identity observation at "
                    f"{instrument.as_of_date.isoformat()}"
                )
            by_date[instrument.as_of_date] = instrument
        missing = [session for session in expected_sessions if session not in by_date]
        if missing:
            preview = ", ".join(session.isoformat() for session in missing[:3])
            raise IdentityContinuityError(
                "Missing exact same-ISIN context identity observation for " + preview
            )
        return tuple(by_date[session] for session in expected_sessions)

    def _require_builder_calendar(self, stamp: AvailabilityStamp) -> None:
        if stamp.calendar_fingerprint != self._calendar.calendar_fingerprint:
            raise ValueError("Availability resolver and observation calendar do not match")
