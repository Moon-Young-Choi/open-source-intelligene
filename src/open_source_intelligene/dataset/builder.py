"""Build model-ready examples from one already verified exact source bundle."""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timedelta, timezone

from ..artifacts import (
    CorpusSourceLockV1,
    LockedCorpusBundle,
    LockedSourceBundle,
    SourceLockV1,
    VerifiedDocumentBundle,
)
from ..pit import (
    FSC_REQUIRED_MARKETS,
    FSC_ZERO_ROW_CLOSURE_BASIS,
    WEEKEND_CLOSURE_BASIS,
    CalendarEvidenceError,
    CompleteSnapshotRef,
    ContextBarError,
    DailyDatasetExampleBuilder,
    EntryOpenError,
    EntrySessionUnavailableError,
    IdentityAmbiguousError,
    IdentityContinuityError,
    IdentityUnresolvedError,
    InsufficientContextError,
    LabelBarError,
    MarketDayEvidence,
    MarketDayKind,
    NextCompleteBusinessSessionAtTimeResolver,
    ObservedSessionCalendar,
    PointInTimeBuildError,
)
from .contracts import (
    DatasetBuildResult,
    DatasetBuildSpecV1,
    DatasetContractError,
    ExclusionReason,
    ExclusionRecordV1,
    ModelReadyExampleV1,
)


_PIT_EXCLUSION_REASONS: dict[type[PointInTimeBuildError], ExclusionReason] = {
    EntrySessionUnavailableError: ExclusionReason.ENTRY_SESSION_UNAVAILABLE,
    InsufficientContextError: ExclusionReason.INSUFFICIENT_CONTEXT,
    IdentityUnresolvedError: ExclusionReason.IDENTITY_UNRESOLVED,
    IdentityAmbiguousError: ExclusionReason.IDENTITY_AMBIGUOUS,
    IdentityContinuityError: ExclusionReason.IDENTITY_CONTINUITY,
    ContextBarError: ExclusionReason.CONTEXT_BAR_ERROR,
    LabelBarError: ExclusionReason.LABEL_BAR_ERROR,
    EntryOpenError: ExclusionReason.ENTRY_OPEN_ERROR,
}


def _date_range(start: date, end: date):
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


class PersistedDatasetBuilder:
    """Join only in-memory rows restored from an exact source or corpus lock."""

    def __init__(self, build_spec: DatasetBuildSpecV1 | None = None) -> None:
        self._spec = build_spec or DatasetBuildSpecV1()

    @property
    def build_spec(self) -> DatasetBuildSpecV1:
        return self._spec

    def build(
        self, bundle: LockedSourceBundle | LockedCorpusBundle
    ) -> DatasetBuildResult:
        """Partition every pilot disclosure into one retained or excluded outcome."""

        self._validate_locked_bundle(bundle)
        calendar = self.build_calendar(bundle)
        resolver = NextCompleteBusinessSessionAtTimeResolver(
            calendar,
            release_time=self._spec.availability_release_time,
            timezone_name=self._spec.session_timezone_name,
            utc_offset=timedelta(minutes=self._spec.session_utc_offset_minutes),
            policy_id=self._spec.availability_policy_id,
        )
        example_builder = DailyDatasetExampleBuilder(
            calendar,
            resolver,
            lookback_sessions=self._spec.lookback_sessions,
            horizons=self._spec.horizons,
        )

        source_lock_id = bundle.source_lock.lock_id
        build_spec_id = self._spec.spec_id
        documents_by_receipt = {
            document.lock.rcept_no: document for document in bundle.documents
        }
        bars = tuple(
            bar
            for snapshot in bundle.fsc_snapshots
            for bar in snapshot.bars
        )
        instruments = tuple(
            instrument
            for snapshot in bundle.fsc_snapshots
            for instrument in snapshot.instruments
        )
        disclosure_start, disclosure_end = self._disclosure_bounds(bundle)
        candidates = tuple(
            sorted(
                (
                    disclosure
                    for disclosure in bundle.disclosures
                    if disclosure_start <= disclosure.receipt_date <= disclosure_end
                ),
                key=lambda disclosure: (disclosure.receipt_date, disclosure.rcept_no),
            )
        )

        examples: list[ModelReadyExampleV1] = []
        exclusions: list[ExclusionRecordV1] = []
        for disclosure in candidates:
            if disclosure.stock_code is None:
                exclusions.append(
                    self._exclusion(
                        disclosure.rcept_no,
                        disclosure.receipt_date,
                        ExclusionReason.UNLISTED_DISCLOSURE,
                        source_lock_id,
                        build_spec_id,
                    )
                )
                continue

            document = documents_by_receipt.get(disclosure.rcept_no)
            if document is None:
                exclusions.append(
                    self._exclusion(
                        disclosure.rcept_no,
                        disclosure.receipt_date,
                        ExclusionReason.MISSING_DOCUMENT,
                        source_lock_id,
                        build_spec_id,
                    )
                )
                continue
            if not document.blocks:
                exclusions.append(
                    self._exclusion(
                        disclosure.rcept_no,
                        disclosure.receipt_date,
                        ExclusionReason.EMPTY_DOCUMENT_BLOCKS,
                        source_lock_id,
                        build_spec_id,
                    )
                )
                continue

            try:
                example = example_builder.build(
                    disclosure,
                    document=document.reference,
                    instruments=instruments,
                    market_bars=bars,
                )
            except PointInTimeBuildError as error:
                reason = _PIT_EXCLUSION_REASONS.get(type(error))
                if reason is None:
                    raise DatasetContractError(
                        "Point-in-time error has no stable exclusion mapping"
                    ) from error
                exclusions.append(
                    self._exclusion(
                        disclosure.rcept_no,
                        disclosure.receipt_date,
                        reason,
                        source_lock_id,
                        build_spec_id,
                    )
                )
                continue

            observation_id = _observation_id(
                source_lock_id=source_lock_id,
                build_spec_id=build_spec_id,
                calendar_fingerprint=calendar.calendar_fingerprint,
                document=document,
                example=example,
            )
            examples.append(
                ModelReadyExampleV1(
                    observation_id=observation_id,
                    source_lock_id=source_lock_id,
                    build_spec_id=build_spec_id,
                    calendar_fingerprint=calendar.calendar_fingerprint,
                    document_blocks=document.blocks,
                    example=example,
                )
            )

        return DatasetBuildResult(
            source_lock_id=source_lock_id,
            build_spec=self._spec,
            calendar_fingerprint=calendar.calendar_fingerprint,
            examples=tuple(examples),
            exclusions=tuple(exclusions),
        )

    def build_calendar(
        self, bundle: LockedSourceBundle | LockedCorpusBundle
    ) -> ObservedSessionCalendar:
        """Create contiguous civil-day evidence from exact two-market locks."""

        snapshots_by_date: dict[date, list[object]] = {}
        for snapshot in bundle.fsc_snapshots:
            snapshots_by_date.setdefault(snapshot.lock.trade_date, []).append(snapshot)
        if not snapshots_by_date:
            raise DatasetContractError("A persisted dataset requires FSC snapshots")

        coverage_start = min(snapshots_by_date)
        coverage_end = max(snapshots_by_date)
        local_timezone = timezone(
            timedelta(minutes=self._spec.session_utc_offset_minutes),
            self._spec.session_timezone_name,
        )
        days: list[MarketDayEvidence] = []
        for calendar_date in _date_range(coverage_start, coverage_end):
            snapshots = tuple(snapshots_by_date.get(calendar_date, ()))
            if not snapshots:
                if calendar_date.weekday() < 5:
                    raise DatasetContractError(
                        "Locked FSC coverage has an unclassified weekday"
                    )
                days.append(
                    MarketDayEvidence(
                        calendar_date=calendar_date,
                        kind=MarketDayKind.CLOSED_VERIFIED,
                        closure_basis=WEEKEND_CLOSURE_BASIS,
                    )
                )
                continue

            markets = {snapshot.lock.market for snapshot in snapshots}
            if len(snapshots) != len(FSC_REQUIRED_MARKETS) or markets != FSC_REQUIRED_MARKETS:
                raise DatasetContractError(
                    "Locked FSC date does not contain exactly KOSPI and KOSDAQ"
                )
            ordered = tuple(sorted(snapshots, key=lambda item: item.lock.market))
            refs = tuple(
                CompleteSnapshotRef(
                    observed_on=calendar_date,
                    market=snapshot.lock.market,
                    row_count=snapshot.lock.row_count,
                    market_bars_sha256=snapshot.lock.market_bars.artifact_sha256,
                    instrument_observations_sha256=(
                        snapshot.lock.instrument_observations.artifact_sha256
                    ),
                    raw_page_sha256s=tuple(
                        reference.artifact_sha256
                        for reference in snapshot.lock.raw_pages
                    ),
                )
                for snapshot in ordered
            )
            non_empty = tuple(reference.row_count > 0 for reference in refs)
            if all(non_empty):
                if calendar_date.weekday() >= 5:
                    raise DatasetContractError(
                        "A weekend cannot be classified as an open regular session"
                    )
                self._require_no_cross_market_ticker_conflict(ordered)
                days.append(
                    MarketDayEvidence(
                        calendar_date=calendar_date,
                        kind=MarketDayKind.OPEN_COMPLETE,
                        snapshots=refs,
                        opens_at=datetime.combine(
                            calendar_date,
                            self._spec.session_open_time,
                            tzinfo=local_timezone,
                        ),
                    )
                )
            elif any(non_empty):
                raise DatasetContractError(
                    "Locked FSC date mixes empty and non-empty markets"
                )
            else:
                days.append(
                    MarketDayEvidence(
                        calendar_date=calendar_date,
                        kind=MarketDayKind.CLOSED_VERIFIED,
                        snapshots=refs,
                        closure_basis=FSC_ZERO_ROW_CLOSURE_BASIS,
                    )
                )

        try:
            return ObservedSessionCalendar.from_day_evidence(
                days,
                required_markets=FSC_REQUIRED_MARKETS,
                coverage_start=coverage_start,
                coverage_end=coverage_end,
            )
        except CalendarEvidenceError as error:
            raise DatasetContractError(
                "Locked FSC snapshots cannot form a complete evidence calendar"
            ) from error

    @staticmethod
    def _validate_locked_bundle(
        bundle: LockedSourceBundle | LockedCorpusBundle,
    ) -> None:
        if not isinstance(bundle, LockedSourceBundle | LockedCorpusBundle):
            raise DatasetContractError("build requires an exact locked bundle")
        if isinstance(bundle, LockedSourceBundle):
            if not isinstance(bundle.source_lock, SourceLockV1):
                raise DatasetContractError("LockedSourceBundle requires SourceLockV1")
            expected_pages = bundle.source_lock.dart_disclosure_pages
        else:
            if not isinstance(bundle.source_lock, CorpusSourceLockV1):
                raise DatasetContractError(
                    "LockedCorpusBundle requires CorpusSourceLockV1"
                )
            expected_pages = tuple(
                page
                for batch in bundle.source_lock.dart_query_batches
                for page in batch.pages
            )
        if tuple(page.lock for page in bundle.disclosure_pages) != expected_pages:
            raise DatasetContractError("Loaded DART pages differ from the source lock")
        if tuple(document.lock for document in bundle.documents) != (
            bundle.source_lock.dart_documents
        ):
            raise DatasetContractError("Loaded DART documents differ from the source lock")
        if tuple(snapshot.lock for snapshot in bundle.fsc_snapshots) != (
            bundle.source_lock.fsc_snapshots
        ):
            raise DatasetContractError("Loaded FSC snapshots differ from the source lock")

    @staticmethod
    def _disclosure_bounds(
        bundle: LockedSourceBundle | LockedCorpusBundle,
    ) -> tuple[date, date]:
        if isinstance(bundle.source_lock, SourceLockV1):
            return bundle.source_lock.pilot_start, bundle.source_lock.pilot_end
        return bundle.source_lock.disclosure_start, bundle.source_lock.disclosure_end

    @staticmethod
    def _require_no_cross_market_ticker_conflict(snapshots: tuple[object, ...]) -> None:
        seen: set[str] = set()
        for snapshot in snapshots:
            tickers = {instrument.ticker for instrument in snapshot.instruments}
            if seen.intersection(tickers):
                raise DatasetContractError(
                    "Locked FSC date contains a cross-market ticker conflict"
                )
            seen.update(tickers)

    @staticmethod
    def _exclusion(
        rcept_no: str,
        receipt_date: date,
        reason: ExclusionReason,
        source_lock_id: str,
        build_spec_id: str,
    ) -> ExclusionRecordV1:
        return ExclusionRecordV1(
            rcept_no=rcept_no,
            receipt_date=receipt_date,
            reason=reason,
            source_lock_id=source_lock_id,
            build_spec_id=build_spec_id,
        )


def _observation_id(
    *,
    source_lock_id: str,
    build_spec_id: str,
    calendar_fingerprint: str,
    document: VerifiedDocumentBundle,
    example: object,
) -> str:
    observation = example.observation
    label = example.label
    reference = document.reference
    payload = {
        "schema_version": 1,
        "source_lock_id": source_lock_id,
        "build_spec_id": build_spec_id,
        "calendar_fingerprint": calendar_fingerprint,
        "rcept_no": example.disclosure.rcept_no,
        "receipt_date": example.disclosure.receipt_date.isoformat(),
        "document": {
            "archive_sha256": reference.archive_sha256,
            "normalizer_version": reference.normalizer_version,
            "entries_artifact_sha256": reference.entries_artifact_sha256,
            "blocks_artifact_sha256": reference.blocks_artifact_sha256,
        },
        "instrument": {
            "isin": observation.instrument.isin,
            "ticker": observation.instrument.ticker,
            "market": observation.instrument.market,
            "as_of_date": observation.instrument.as_of_date.isoformat(),
        },
        "context": [
            {
                "trade_date": bar.trade_date.isoformat(),
                "available_at": stamp.available_at.isoformat(),
                "policy_id": stamp.policy_id,
            }
            for bar, stamp in zip(
                observation.market_context,
                observation.market_context_availability,
                strict=True,
            )
        ],
        "entry_at": label.entry_at.isoformat(),
        "label_sessions": [bar.trade_date.isoformat() for bar in label.bars],
        "horizons": list(label.horizons),
    }
    canonical = (
        json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()
