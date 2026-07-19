"""Provider-neutral release-time resolution for point-in-time market inputs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Protocol

from .calendar import CalendarEvidenceError, ObservedSessionCalendar


class AvailabilityError(ValueError):
    """Base class for explicit source-availability failures."""


class AvailabilityResolutionError(AvailabilityError):
    """Availability cannot be derived from the supplied calendar evidence."""


class NotAvailableAtCutoffError(AvailabilityError):
    """The source observation is known, but becomes available too late."""


@dataclass(frozen=True, slots=True)
class AvailabilityStamp:
    """Auditable derived release time for one source observation date."""

    data_date: date
    publication_business_date: date
    available_at: datetime
    policy_id: str
    calendar_fingerprint: str

    def __post_init__(self) -> None:
        if self.publication_business_date <= self.data_date:
            raise AvailabilityResolutionError(
                "Publication business date must strictly follow the data date"
            )
        if self.available_at.tzinfo is None or self.available_at.utcoffset() is None:
            raise AvailabilityResolutionError("Availability time must be timezone-aware")
        if self.available_at.date() != self.publication_business_date:
            raise AvailabilityResolutionError(
                "Availability time must fall on the publication business date"
            )
        if not self.policy_id.strip() or not self.calendar_fingerprint.strip():
            raise AvailabilityResolutionError(
                "Availability provenance requires policy and calendar identifiers"
            )


class AvailabilityResolver(Protocol):
    """Resolve and enforce availability without exposing a source-specific type."""

    def resolve(self, data_date: date) -> AvailabilityStamp: ...

    def require_before(self, data_date: date, cutoff: datetime) -> AvailabilityStamp: ...


class NextCompleteBusinessSessionAtTimeResolver:
    """Release data at a fixed time on the next fully evidenced session day.

    Using the next complete market session as the business-day calendar is a
    conservative proxy: an exceptional provider office day may publish earlier,
    but this resolver never moves the admissible time earlier than its evidence.
    """

    def __init__(
        self,
        calendar: ObservedSessionCalendar,
        *,
        release_time: time = time(13, 0),
        timezone_name: str = "Asia/Seoul",
        utc_offset: timedelta = timedelta(hours=9),
        policy_id: str = "next-complete-business-session-1300-kst/v1",
    ) -> None:
        try:
            calendar.require_evidence_backed()
        except CalendarEvidenceError as error:
            raise AvailabilityResolutionError(
                "Availability resolver requires an evidence-backed calendar"
            ) from error
        if release_time.tzinfo is not None:
            raise ValueError("release_time must be a timezone-naive wall-clock time")
        if not policy_id.strip():
            raise ValueError("policy_id cannot be blank")
        try:
            local_timezone = timezone(utc_offset, timezone_name)
        except ValueError as error:
            raise ValueError(f"Invalid availability timezone: {timezone_name}") from error
        self._calendar = calendar
        self._release_time = release_time
        self._timezone = local_timezone
        self._policy_id = policy_id

    def resolve(self, data_date: date) -> AvailabilityStamp:
        try:
            publication_session = self._calendar.next_complete_session(data_date)
        except CalendarEvidenceError as error:
            raise AvailabilityResolutionError(
                f"Availability is unresolved for {data_date.isoformat()}"
            ) from error
        available_at = datetime.combine(
            publication_session.session_date,
            self._release_time,
            tzinfo=self._timezone,
        )
        return AvailabilityStamp(
            data_date=data_date,
            publication_business_date=publication_session.session_date,
            available_at=available_at,
            policy_id=self._policy_id,
            calendar_fingerprint=self._calendar.calendar_fingerprint,
        )

    def require_before(self, data_date: date, cutoff: datetime) -> AvailabilityStamp:
        if cutoff.tzinfo is None or cutoff.utcoffset() is None:
            raise ValueError("Availability cutoff must be timezone-aware")
        stamp = self.resolve(data_date)
        if stamp.available_at >= cutoff:
            raise NotAvailableAtCutoffError(
                f"Data for {data_date.isoformat()} is not available before the cutoff"
            )
        return stamp
