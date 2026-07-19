"""Collect one bounded DART × FSC pilot and lock only returned artifacts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Callable

from ..artifacts import (
    ArtifactRef,
    DartDisclosurePageLock,
    DartDocumentLock,
    FscSnapshotLock,
    LockedArtifactLoader,
    PersistedArtifactReader,
    SourceLockV1,
)
from ..document import DartDocumentNormalizer, DocumentNormalizationError
from ..ingestion.dart import DartClient
from ..ingestion.errors import DocumentUnavailable, ImmutableArtifactConflict
from ..ingestion.fsc_stock_price import FscMarket, FscStockPriceClient
from ..ingestion.pipeline import IngestionPipeline
from ..ingestion.storage import StoredArtifact


ProgressCallback = Callable[[dict[str, object]], None]


@dataclass(frozen=True, slots=True)
class PilotWindow:
    """Explicit disclosure and market ranges for one bounded source pilot."""

    dart_start: date
    dart_end: date
    fsc_start: date
    fsc_end: date
    corp_code: str
    corporate_class: str | None = None

    def __post_init__(self) -> None:
        if self.dart_start > self.dart_end:
            raise ValueError("Pilot DART start cannot follow its end")
        if self.fsc_start > self.fsc_end:
            raise ValueError("Pilot FSC start cannot follow its end")
        if self.fsc_start > self.dart_start or self.fsc_end <= self.dart_end:
            raise ValueError(
                "Pilot FSC coverage must begin by and extend beyond the DART window"
            )
        if len(self.corp_code) != 8 or not self.corp_code.isdigit():
            raise ValueError("Pilot corp_code must contain eight digits")


@dataclass(frozen=True, slots=True)
class PilotCollectionResult:
    """Exact source lock plus a credential-free collection quality summary."""

    source_lock: SourceLockV1
    summary: dict[str, object]


def _date_range(start: date, end: date):
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def _artifact_ref(
    artifact: StoredArtifact,
    *,
    zone: str,
    provider: str,
    collection: str,
) -> ArtifactRef:
    manifest_bytes = artifact.manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    identity = manifest.get("identity")
    if not isinstance(identity, str):
        raise ImmutableArtifactConflict("Persisted manifest has no string identity")
    return ArtifactRef(
        zone=zone,
        provider=provider,
        collection=collection,
        identity=identity,
        artifact_sha256=artifact.sha256,
        manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
    )


class PilotCollector:
    """Use live clients only for bounded collection, then validate the exact lock."""

    def __init__(
        self,
        *,
        dart_client: DartClient,
        fsc_client: FscStockPriceClient,
        pipeline: IngestionPipeline,
        data_root: Path,
        progress: ProgressCallback | None = None,
    ) -> None:
        self._dart = dart_client
        self._fsc = fsc_client
        self._pipeline = pipeline
        self._data_root = data_root.expanduser().resolve()
        self._progress = progress or (lambda _event: None)

    def collect(self, window: PilotWindow) -> PilotCollectionResult:
        disclosure_pages = []
        disclosures = []
        for page in self._dart.iter_disclosure_pages(
            start_date=window.dart_start,
            end_date=window.dart_end,
            corporate_class=window.corporate_class,
            corp_code=window.corp_code,
        ):
            persisted = self._pipeline.persist_disclosure_page(page)
            if persisted.normalized is None:
                raise ImmutableArtifactConflict(
                    "A persisted disclosure page has no normalized companion"
                )
            disclosure_pages.append(
                DartDisclosurePageLock(
                    page_number=page.page_number,
                    total_pages=page.total_pages,
                    query_fingerprint=page.query_fingerprint,
                    raw=_artifact_ref(
                        persisted.raw,
                        zone="raw",
                        provider="dart",
                        collection="disclosure_index",
                    ),
                    normalized=_artifact_ref(
                        persisted.normalized,
                        zone="bronze",
                        provider="dart",
                        collection="disclosure_index",
                    ),
                )
            )
            disclosures.extend(page.records)
        if not disclosure_pages:
            raise ValueError("Pilot DART query returned no page")

        documents = []
        document_failures: list[dict[str, str]] = []
        normalizer = DartDocumentNormalizer()
        for index, disclosure in enumerate(disclosures, start=1):
            try:
                archive = self._dart.fetch_document_archive(disclosure.rcept_no)
            except DocumentUnavailable:
                document_failures.append(
                    {
                        "rcept_no": disclosure.rcept_no,
                        "reason": "document_unavailable",
                    }
                )
                continue
            try:
                bundle = normalizer.normalize(
                    rcept_no=archive.rcept_no,
                    archive_bytes=archive.archive,
                )
            except DocumentNormalizationError:
                self._pipeline.persist_document(archive)
                document_failures.append(
                    {
                        "rcept_no": disclosure.rcept_no,
                        "reason": "normalization_failed",
                    }
                )
                continue
            persisted = self._pipeline.persist_normalized_document(archive, bundle)
            documents.append(
                DartDocumentLock(
                    rcept_no=disclosure.rcept_no,
                    raw=_artifact_ref(
                        persisted.raw,
                        zone="raw",
                        provider="dart",
                        collection="documents",
                    ),
                    entries=_artifact_ref(
                        persisted.entries,
                        zone="silver",
                        provider="dart",
                        collection="document_entries",
                    ),
                    blocks=_artifact_ref(
                        persisted.blocks,
                        zone="silver",
                        provider="dart",
                        collection="document_blocks",
                    ),
                )
            )
            self._progress(
                {
                    "stage": "dart_documents",
                    "completed": index,
                    "total": len(disclosures),
                }
            )

        snapshots = []
        weekdays = tuple(
            observed_on
            for observed_on in _date_range(window.fsc_start, window.fsc_end)
            if observed_on.weekday() < 5
        )
        completed_dates = 0
        open_dates = 0
        closed_dates = 0
        for observed_on in weekdays:
            day_row_counts: list[int] = []
            for market in FscMarket:
                snapshot = self._fsc.fetch_daily_snapshot(market, observed_on)
                persisted = self._pipeline.persist_fsc_stock_prices(snapshot)
                row_count = len(snapshot.bars)
                day_row_counts.append(row_count)
                snapshots.append(
                    FscSnapshotLock(
                        trade_date=observed_on,
                        market=market.value,
                        row_count=row_count,
                        source_schema_version=snapshot.source_schema_version,
                        price_basis=snapshot.price_basis,
                        raw_pages=tuple(
                            _artifact_ref(
                                artifact,
                                zone="raw",
                                provider="fsc",
                                collection="stock_price_pages",
                            )
                            for artifact in persisted.raw_pages
                        ),
                        market_bars=_artifact_ref(
                            persisted.market_bars,
                            zone="bronze",
                            provider="fsc",
                            collection="market_bars",
                        ),
                        instrument_observations=_artifact_ref(
                            persisted.instrument_observations,
                            zone="bronze",
                            provider="fsc",
                            collection="instrument_observations",
                        ),
                    )
                )
            completed_dates += 1
            if all(day_row_counts):
                open_dates += 1
            elif not any(day_row_counts):
                closed_dates += 1
            else:
                raise ValueError(
                    f"FSC markets disagree on open/closed state for {observed_on.isoformat()}"
                )
            if completed_dates % 5 == 0 or completed_dates == len(weekdays):
                self._progress(
                    {
                        "stage": "fsc_dates",
                        "completed": completed_dates,
                        "total": len(weekdays),
                    }
                )

        lock = SourceLockV1(
            pilot_start=window.dart_start,
            pilot_end=window.dart_end,
            dart_query_fingerprint=disclosure_pages[0].query_fingerprint,
            dart_disclosure_pages=tuple(disclosure_pages),
            dart_documents=tuple(documents),
            fsc_snapshots=tuple(snapshots),
        )
        loaded = LockedArtifactLoader(PersistedArtifactReader(self._data_root)).load(lock)
        if len(loaded.disclosures) != len(disclosures):
            raise ImmutableArtifactConflict(
                "Locked pilot disclosure count differs after strict restoration"
            )
        summary: dict[str, object] = {
            "schema_version": 1,
            "source_lock_id": lock.lock_id,
            "window": {
                "dart_start": window.dart_start.isoformat(),
                "dart_end": window.dart_end.isoformat(),
                "fsc_start": window.fsc_start.isoformat(),
                "fsc_end": window.fsc_end.isoformat(),
                "corp_code": window.corp_code,
                "corporate_class": window.corporate_class,
            },
            "dart_page_count": len(disclosure_pages),
            "disclosure_count": len(disclosures),
            "document_count": len(documents),
            "document_failures": sorted(
                document_failures,
                key=lambda item: item["rcept_no"],
            ),
            "fsc_weekday_count": len(weekdays),
            "fsc_open_date_count": open_dates,
            "fsc_closed_date_count": closed_dates,
            "fsc_snapshot_count": len(snapshots),
        }
        return PilotCollectionResult(source_lock=lock, summary=summary)
