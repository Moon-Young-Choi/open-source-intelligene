"""Point-in-time availability contracts and leakage guards."""

from .availability import (
    AvailabilityError,
    AvailabilityResolutionError,
    AvailabilityResolver,
    AvailabilityStamp,
    NextCompleteBusinessSessionAtTimeResolver,
    NotAvailableAtCutoffError,
)
from .calendar import (
    CalendarCoverageError,
    CalendarEvidenceError,
    CompleteMarketSession,
    CompleteSnapshotRef,
    MarketDayEvidence,
    MarketDayKind,
    ObservedSessionCalendar,
    PointInTimeWindow,
)
from .dataset import (
    DailyDatasetExampleBuilder,
    DocumentMarketExample,
    ExecutionPathLabel,
    ExecutionPathTarget,
)
from .fsc_evidence import (
    FSC_REQUIRED_MARKETS,
    FSC_ZERO_ROW_CLOSURE_BASIS,
    WEEKEND_CLOSURE_BASIS,
    fsc_complete_snapshot_ref,
    fsc_market_day_evidence,
    weekend_market_day_evidence,
)
from .errors import (
    ContextBarError,
    EntryOpenError,
    EntrySessionUnavailableError,
    IdentityAmbiguousError,
    IdentityContinuityError,
    IdentityUnresolvedError,
    InsufficientContextError,
    LabelBarError,
    PointInTimeBuildError,
)
from .observations import DailyObservationBuilder, DisclosureMarketObservation

__all__ = [
    "AvailabilityError",
    "AvailabilityResolutionError",
    "AvailabilityResolver",
    "AvailabilityStamp",
    "CalendarCoverageError",
    "CalendarEvidenceError",
    "CompleteMarketSession",
    "CompleteSnapshotRef",
    "ContextBarError",
    "DailyDatasetExampleBuilder",
    "DailyObservationBuilder",
    "DocumentMarketExample",
    "DisclosureMarketObservation",
    "ExecutionPathLabel",
    "ExecutionPathTarget",
    "EntryOpenError",
    "EntrySessionUnavailableError",
    "FSC_REQUIRED_MARKETS",
    "FSC_ZERO_ROW_CLOSURE_BASIS",
    "IdentityAmbiguousError",
    "IdentityContinuityError",
    "IdentityUnresolvedError",
    "InsufficientContextError",
    "LabelBarError",
    "MarketDayEvidence",
    "MarketDayKind",
    "NextCompleteBusinessSessionAtTimeResolver",
    "NotAvailableAtCutoffError",
    "ObservedSessionCalendar",
    "PointInTimeWindow",
    "PointInTimeBuildError",
    "WEEKEND_CLOSURE_BASIS",
    "fsc_complete_snapshot_ref",
    "fsc_market_day_evidence",
    "weekend_market_day_evidence",
]
