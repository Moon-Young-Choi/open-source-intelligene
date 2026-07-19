"""Translate persisted FSC snapshot pairs into source-neutral calendar evidence."""

from __future__ import annotations

import hashlib
from datetime import date, datetime
from typing import Iterable

from ..ingestion.fsc_stock_price import FscDailySnapshot, FscMarket
from ..ingestion.pipeline import PersistedFscStockPriceSnapshot
from .calendar import (
    CalendarEvidenceError,
    CompleteSnapshotRef,
    MarketDayEvidence,
    MarketDayKind,
)


FSC_REQUIRED_MARKETS = frozenset(market.value for market in FscMarket)
FSC_ZERO_ROW_CLOSURE_BASIS = "fsc-complete-zero-row-pair/v1"
WEEKEND_CLOSURE_BASIS = "civil-weekend-rule/v1"


def fsc_complete_snapshot_ref(
    snapshot: FscDailySnapshot,
    persisted: PersistedFscStockPriceSnapshot,
) -> CompleteSnapshotRef:
    """Bind one validated in-memory snapshot to its persisted artifact hashes."""

    if len(snapshot.pages) != len(persisted.raw_pages):
        raise CalendarEvidenceError(
            "FSC snapshot and persisted raw-page counts do not match"
        )
    for page, artifact in zip(snapshot.pages, persisted.raw_pages, strict=True):
        raw_digest = hashlib.sha256(page.raw_response).hexdigest()
        if raw_digest != artifact.sha256:
            raise CalendarEvidenceError(
                "Persisted FSC raw-page hash does not match the source snapshot"
            )
    return CompleteSnapshotRef(
        observed_on=snapshot.as_of_date,
        market=snapshot.market.value,
        row_count=len(snapshot.bars),
        market_bars_sha256=persisted.market_bars.sha256,
        instrument_observations_sha256=persisted.instrument_observations.sha256,
        raw_page_sha256s=tuple(artifact.sha256 for artifact in persisted.raw_pages),
    )


def fsc_market_day_evidence(
    snapshots: Iterable[
        tuple[FscDailySnapshot, PersistedFscStockPriceSnapshot]
    ],
    *,
    opens_at: datetime | None,
) -> MarketDayEvidence:
    """Classify a two-market FSC pair as complete-open or verified-closed.

    Both markets must be present and page-complete before this function is
    called. Two non-empty snapshots establish an open session. Two empty
    snapshots establish a provider-verified non-session. A mixed pair is
    ambiguous and fails closed.
    """

    pairs = tuple(snapshots)
    markets = [snapshot.market.value for snapshot, _ in pairs]
    if len(pairs) != len(FSC_REQUIRED_MARKETS) or frozenset(markets) != FSC_REQUIRED_MARKETS:
        raise CalendarEvidenceError(
            "FSC market-day evidence requires exactly KOSPI and KOSDAQ"
        )
    if len(set(markets)) != len(markets):
        raise CalendarEvidenceError("FSC market-day evidence contains a duplicate market")

    dates = {snapshot.as_of_date for snapshot, _ in pairs}
    if len(dates) != 1:
        raise CalendarEvidenceError("FSC market-day snapshots must share one date")
    calendar_date = next(iter(dates))
    seen_tickers: set[str] = set()
    for snapshot, _ in pairs:
        if any(bar.market != snapshot.market.value for bar in snapshot.bars):
            raise CalendarEvidenceError("FSC bar market does not match its snapshot")
        if any(
            instrument.market != snapshot.market.value
            for instrument in snapshot.instruments
        ):
            raise CalendarEvidenceError(
                "FSC instrument market does not match its snapshot"
            )
        snapshot_tickers = {instrument.ticker for instrument in snapshot.instruments}
        if seen_tickers.intersection(snapshot_tickers):
            raise CalendarEvidenceError(
                "FSC market-day evidence contains a cross-market ticker conflict"
            )
        seen_tickers.update(snapshot_tickers)
    refs = tuple(
        sorted(
            (
                fsc_complete_snapshot_ref(snapshot, persisted)
                for snapshot, persisted in pairs
            ),
            key=lambda reference: reference.market,
        )
    )

    non_empty = [reference.row_count > 0 for reference in refs]
    if all(non_empty):
        if opens_at is None:
            raise CalendarEvidenceError("An open FSC market day requires an open time")
        return MarketDayEvidence(
            calendar_date=calendar_date,
            kind=MarketDayKind.OPEN_COMPLETE,
            snapshots=refs,
            opens_at=opens_at,
        )
    if any(non_empty):
        raise CalendarEvidenceError(
            "Mixed empty and non-empty FSC markets cannot classify a market day"
        )
    if opens_at is not None:
        raise CalendarEvidenceError("A zero-row FSC market day cannot have an open time")
    return MarketDayEvidence(
        calendar_date=calendar_date,
        kind=MarketDayKind.CLOSED_VERIFIED,
        snapshots=refs,
        closure_basis=FSC_ZERO_ROW_CLOSURE_BASIS,
    )


def weekend_market_day_evidence(calendar_date: date) -> MarketDayEvidence:
    """Create deterministic closure evidence only for a civil Saturday/Sunday."""

    if calendar_date.weekday() < 5:
        raise CalendarEvidenceError("Weekend closure evidence requires Saturday or Sunday")
    return MarketDayEvidence(
        calendar_date=calendar_date,
        kind=MarketDayKind.CLOSED_VERIFIED,
        closure_basis=WEEKEND_CLOSURE_BASIS,
    )
