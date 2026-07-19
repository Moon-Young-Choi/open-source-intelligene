"""Evidence-backed Korean-equity session topology and legacy date windows."""

from __future__ import annotations

import hashlib
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from enum import StrEnum
from typing import Iterable


class CalendarEvidenceError(ValueError):
    """Calendar evidence is internally inconsistent or insufficient."""


class CalendarCoverageError(CalendarEvidenceError):
    """A requested interval extends beyond completely classified calendar days."""


def _is_aware(value: datetime) -> bool:
    return value.tzinfo is not None and value.utcoffset() is not None


def _require_sha256(value: str, *, field_name: str) -> None:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise CalendarEvidenceError(f"{field_name} must be a lowercase SHA-256 digest")


@dataclass(frozen=True, slots=True)
class CompleteSnapshotRef:
    """Provider-neutral reference to one completely persisted market snapshot."""

    observed_on: date
    market: str
    row_count: int
    market_bars_sha256: str
    instrument_observations_sha256: str
    raw_page_sha256s: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.market.strip():
            raise CalendarEvidenceError("A market identifier is required")
        if self.row_count < 0:
            raise CalendarEvidenceError("A complete snapshot row count cannot be negative")
        if not self.raw_page_sha256s:
            raise CalendarEvidenceError("A complete snapshot must retain raw-page provenance")
        _require_sha256(self.market_bars_sha256, field_name="market_bars_sha256")
        _require_sha256(
            self.instrument_observations_sha256,
            field_name="instrument_observations_sha256",
        )
        for digest in self.raw_page_sha256s:
            _require_sha256(digest, field_name="raw_page_sha256s entry")


class MarketDayKind(StrEnum):
    """Only positively evidenced open and closed days are materialised."""

    OPEN_COMPLETE = "open_complete"
    CLOSED_VERIFIED = "closed_verified"


@dataclass(frozen=True, slots=True)
class MarketDayEvidence:
    """A civil day classified from complete source artifacts or closure evidence."""

    calendar_date: date
    kind: MarketDayKind
    snapshots: tuple[CompleteSnapshotRef, ...] = ()
    opens_at: datetime | None = None
    closure_basis: str | None = None

    def __post_init__(self) -> None:
        markets = [snapshot.market for snapshot in self.snapshots]
        if len(set(markets)) != len(markets):
            raise CalendarEvidenceError("A market day contains duplicate market snapshots")
        if any(snapshot.observed_on != self.calendar_date for snapshot in self.snapshots):
            raise CalendarEvidenceError("Market-day snapshots must share the calendar date")

        if self.kind is MarketDayKind.OPEN_COMPLETE:
            if not self.snapshots or any(snapshot.row_count <= 0 for snapshot in self.snapshots):
                raise CalendarEvidenceError(
                    "An open market day requires non-empty complete snapshots"
                )
            if self.opens_at is None or not _is_aware(self.opens_at):
                raise CalendarEvidenceError("An open market day requires a timezone-aware open")
            if self.opens_at.date() != self.calendar_date:
                raise CalendarEvidenceError("A session open must fall on its calendar date")
            if self.closure_basis is not None:
                raise CalendarEvidenceError("An open market day cannot have closure evidence")
            return

        if self.opens_at is not None:
            raise CalendarEvidenceError("A verified closed day cannot have a session open")
        if not self.closure_basis or not self.closure_basis.strip():
            raise CalendarEvidenceError("A verified closed day requires a closure basis")
        if any(snapshot.row_count != 0 for snapshot in self.snapshots):
            raise CalendarEvidenceError("Closed-day snapshot evidence must be empty")


@dataclass(frozen=True, slots=True)
class CompleteMarketSession:
    """One executable session supported by every required market snapshot."""

    session_date: date
    opens_at: datetime
    snapshots: tuple[CompleteSnapshotRef, ...]

    def __post_init__(self) -> None:
        if not _is_aware(self.opens_at):
            raise CalendarEvidenceError("A complete session requires a timezone-aware open")
        if self.opens_at.date() != self.session_date:
            raise CalendarEvidenceError("A complete session open must match its session date")
        if not self.snapshots or any(snapshot.row_count <= 0 for snapshot in self.snapshots):
            raise CalendarEvidenceError("A complete session requires non-empty snapshots")


@dataclass(frozen=True, slots=True)
class PointInTimeWindow:
    """The legacy date-only timing contract for one DART receipt date."""

    receipt_date: date
    market_context_end: date
    first_execution_session: date

    def __post_init__(self) -> None:
        if self.market_context_end >= self.first_execution_session:
            raise ValueError("Market context must end before the first executable session")


class ObservedSessionCalendar:
    """Resolve sessions while distinguishing verified closure from missing evidence.

    Passing dates to the constructor preserves the original public API for the
    existing synthetic builders. Availability-aware code must instead use
    :meth:`from_day_evidence`; the availability resolver rejects this legacy mode.
    """

    def __init__(self, sessions: Iterable[date]) -> None:
        normalized = tuple(sorted(set(sessions)))
        if len(normalized) < 2:
            raise ValueError("At least two observed Korean-equity sessions are required")
        self._sessions = normalized
        self._session_details: dict[date, CompleteMarketSession] = {}
        self._day_evidence: dict[date, MarketDayEvidence] = {}
        self._coverage_start: date | None = None
        self._coverage_end: date | None = None
        self._required_markets: frozenset[str] = frozenset()
        self._calendar_fingerprint: str | None = None

    @classmethod
    def from_day_evidence(
        cls,
        days: Iterable[MarketDayEvidence],
        *,
        required_markets: Iterable[str],
        coverage_start: date,
        coverage_end: date,
    ) -> ObservedSessionCalendar:
        """Build a calendar only when every civil day in the range is classified."""

        normalized_markets = frozenset(market.strip() for market in required_markets)
        if not normalized_markets or "" in normalized_markets:
            raise CalendarEvidenceError("At least one non-blank required market is needed")
        if coverage_start > coverage_end:
            raise CalendarCoverageError("Calendar coverage start cannot follow its end")

        day_map: dict[date, MarketDayEvidence] = {}
        for day in days:
            if day.calendar_date in day_map:
                raise CalendarEvidenceError(
                    f"Duplicate calendar-day evidence for {day.calendar_date.isoformat()}"
                )
            if not coverage_start <= day.calendar_date <= coverage_end:
                raise CalendarCoverageError("Calendar-day evidence falls outside coverage")
            snapshot_markets = frozenset(snapshot.market for snapshot in day.snapshots)
            if day.kind is MarketDayKind.OPEN_COMPLETE:
                if snapshot_markets != normalized_markets:
                    raise CalendarEvidenceError(
                        "An open session requires exactly every configured market"
                    )
            elif day.snapshots and snapshot_markets != normalized_markets:
                raise CalendarEvidenceError(
                    "Closed-day source evidence must cover every configured market"
                )
            day_map[day.calendar_date] = day

        expected_dates = tuple(_date_range(coverage_start, coverage_end))
        missing = [day for day in expected_dates if day not in day_map]
        if missing:
            preview = ", ".join(day.isoformat() for day in missing[:3])
            raise CalendarCoverageError(f"Unclassified calendar day: {preview}")

        session_details: dict[date, CompleteMarketSession] = {}
        for day in day_map.values():
            if day.kind is not MarketDayKind.OPEN_COMPLETE:
                continue
            assert day.opens_at is not None
            session_details[day.calendar_date] = CompleteMarketSession(
                session_date=day.calendar_date,
                opens_at=day.opens_at,
                snapshots=tuple(sorted(day.snapshots, key=lambda snapshot: snapshot.market)),
            )
        if len(session_details) < 2:
            raise CalendarEvidenceError("At least two complete market sessions are required")

        instance = cls.__new__(cls)
        instance._sessions = tuple(sorted(session_details))
        instance._session_details = session_details
        instance._day_evidence = day_map
        instance._coverage_start = coverage_start
        instance._coverage_end = coverage_end
        instance._required_markets = normalized_markets
        instance._calendar_fingerprint = _fingerprint(
            day_map, normalized_markets, coverage_start, coverage_end
        )
        return instance

    @property
    def sessions(self) -> tuple[date, ...]:
        """Return session dates for compatibility with the existing builders."""

        return self._sessions

    @property
    def is_evidence_backed(self) -> bool:
        return self._calendar_fingerprint is not None

    @property
    def calendar_fingerprint(self) -> str:
        self.require_evidence_backed()
        assert self._calendar_fingerprint is not None
        return self._calendar_fingerprint

    @property
    def required_markets(self) -> frozenset[str]:
        self.require_evidence_backed()
        return self._required_markets

    def require_evidence_backed(self) -> None:
        if not self.is_evidence_backed:
            raise CalendarEvidenceError(
                "Availability resolution requires an evidence-backed session calendar"
            )

    def complete_session(self, session_date: date) -> CompleteMarketSession:
        self.require_evidence_backed()
        try:
            return self._session_details[session_date]
        except KeyError as error:
            raise CalendarEvidenceError(
                f"{session_date.isoformat()} is not a complete observed session"
            ) from error

    def first_session_after(self, value: date) -> CompleteMarketSession:
        """Return the first complete session after a fully covered civil date."""

        self.require_known_interval(value, value)
        index = bisect_right(self._sessions, value)
        if index >= len(self._sessions):
            raise CalendarCoverageError("No later complete session exists in calendar coverage")
        result = self._session_details[self._sessions[index]]
        self.require_known_interval(value, result.session_date)
        return result

    def next_complete_session(self, session_date: date) -> CompleteMarketSession:
        """Return the complete successor of a proven complete session."""

        self.complete_session(session_date)
        return self.first_session_after(session_date)

    def sessions_before(self, value: date) -> tuple[CompleteMarketSession, ...]:
        self.require_known_interval(value, value)
        end = bisect_left(self._sessions, value)
        return tuple(self._session_details[session] for session in self._sessions[:end])

    def require_known_interval(self, start: date, end: date) -> None:
        self.require_evidence_backed()
        if start > end:
            raise CalendarCoverageError("Calendar interval start cannot follow its end")
        assert self._coverage_start is not None and self._coverage_end is not None
        if start < self._coverage_start or end > self._coverage_end:
            raise CalendarCoverageError("Requested dates fall outside calendar coverage")
        unknown = [day for day in _date_range(start, end) if day not in self._day_evidence]
        if unknown:
            raise CalendarCoverageError(
                f"Unclassified calendar day: {unknown[0].isoformat()}"
            )

    def point_in_time_window(self, receipt_date: date) -> PointInTimeWindow:
        """Return the deprecated date-only window for legacy fixture callers only."""

        if self.is_evidence_backed:
            raise CalendarEvidenceError(
                "Evidence-backed calendars require an availability-aware builder"
            )

        context_index = bisect_left(self._sessions, receipt_date) - 1
        execution_index = bisect_right(self._sessions, receipt_date)
        if context_index < 0 or execution_index >= len(self._sessions):
            raise ValueError("Receipt date falls outside the observed session range")
        return PointInTimeWindow(
            receipt_date=receipt_date,
            market_context_end=self._sessions[context_index],
            first_execution_session=self._sessions[execution_index],
        )

    def assert_context_is_available(
        self, context_dates: Iterable[date], window: PointInTimeWindow
    ) -> None:
        """Retain the deprecated date guard for legacy fixture callers only."""

        if self.is_evidence_backed:
            raise CalendarEvidenceError(
                "Evidence-backed calendars require timestamped availability stamps"
            )

        latest = max(context_dates, default=None)
        if latest is not None and latest > window.market_context_end:
            raise ValueError(
                "Market context includes a receipt-day or future session: "
                f"{latest.isoformat()} > {window.market_context_end.isoformat()}"
            )


def _date_range(start: date, end: date) -> Iterable[date]:
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def _fingerprint(
    day_map: dict[date, MarketDayEvidence],
    required_markets: frozenset[str],
    coverage_start: date,
    coverage_end: date,
) -> str:
    components = [
        f"coverage={coverage_start.isoformat()}:{coverage_end.isoformat()}",
        f"required_markets={','.join(sorted(required_markets))}",
    ]
    for calendar_date in sorted(day_map):
        day = day_map[calendar_date]
        opens_at = day.opens_at.isoformat() if day.opens_at is not None else "-"
        components.append(
            f"day={calendar_date.isoformat()}|{day.kind.value}|{opens_at}|"
            f"{day.closure_basis or '-'}"
        )
        for snapshot in sorted(day.snapshots, key=lambda item: item.market):
            components.append(
                f"snapshot={snapshot.market}|{snapshot.row_count}|"
                f"{snapshot.market_bars_sha256}|"
                f"{snapshot.instrument_observations_sha256}|"
                f"{','.join(snapshot.raw_page_sha256s)}"
            )
    return hashlib.sha256("\n".join(components).encode("utf-8")).hexdigest()
