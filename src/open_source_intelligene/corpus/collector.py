"""Budgeted, resumable collection for one preregistered corpus plan."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path

from ..artifacts import (
    ArtifactRef,
    CorpusSourceLockV1,
    DartDisclosurePageLock,
    DartDocumentLock,
    DartQueryBatchLock,
    FscSnapshotLock,
    LockedArtifactLoader,
    PersistedArtifactReader,
)
from ..document import DartDocumentNormalizer, DocumentNormalizationError
from ..ingestion.dart import DartClient
from ..ingestion.errors import DocumentUnavailable, ImmutableArtifactConflict
from ..ingestion.fsc_stock_price import FscMarket, FscStockPriceClient
from ..ingestion.pipeline import IngestionPipeline
from ..ingestion.storage import StoredArtifact
from .contracts import CorpusPlanV1, DartQueryPlan
from .ledger import (
    CollectionLedgerError,
    CollectionLedgerStore,
    CollectionLedgerV1,
    DocumentFailureV1,
    finalize_source_lock,
    validate_ledger_plan,
)


ProgressCallback = Callable[[dict[str, object]], None]


@dataclass(frozen=True, slots=True)
class CorpusCollectionResult:
    source_lock: CorpusSourceLockV1
    ledger: CollectionLedgerV1
    summary: dict[str, object]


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


class CorpusCollector:
    """Collect only preregistered units and commit each complete resume boundary."""

    def __init__(
        self,
        *,
        dart_client: DartClient,
        fsc_client: FscStockPriceClient,
        pipeline: IngestionPipeline,
        data_root: Path,
        ledger_path: Path,
        progress: ProgressCallback | None = None,
    ) -> None:
        self._dart = dart_client
        self._fsc = fsc_client
        self._pipeline = pipeline
        self._loader = LockedArtifactLoader(PersistedArtifactReader(data_root))
        self._ledger_store = CollectionLedgerStore(ledger_path)
        self._progress = progress or (lambda _event: None)

    def collect(self, plan: CorpusPlanV1) -> CorpusCollectionResult:
        ledger = self._ledger_store.load_or_create(plan)
        self._verify_resume(ledger, plan)
        completed_queries = {
            (item.corporate_class, item.start_date, item.end_date)
            for item in ledger.dart_query_batches
        }
        for query in plan.dart_queries():
            key = (query.corporate_class, query.start_date, query.end_date)
            if key in completed_queries:
                continue
            ledger = self._collect_query(ledger, plan, query)
            completed_queries.add(key)
            self._progress(
                {
                    "stage": "dart_queries",
                    "completed": len(completed_queries),
                    "total": len(plan.dart_queries()),
                }
            )

        disclosures = self._verified_disclosures(ledger)
        outcomes = {item.rcept_no for item in ledger.dart_documents} | {
            item.rcept_no for item in ledger.document_failures
        }
        ordered_receipts = sorted({item.rcept_no for item in disclosures})
        for index, rcept_no in enumerate(ordered_receipts, start=1):
            if rcept_no in outcomes:
                continue
            ledger = self._collect_document(ledger, plan, rcept_no)
            outcomes.add(rcept_no)
            self._progress(
                {
                    "stage": "dart_documents",
                    "completed": index,
                    "total": len(ordered_receipts),
                }
            )

        completed_dates = {item.trade_date for item in ledger.fsc_snapshots}
        for index, date_plan in enumerate(plan.fsc_dates(), start=1):
            if date_plan.observed_on in completed_dates:
                continue
            ledger = self._collect_fsc_date(ledger, plan, date_plan.observed_on)
            completed_dates.add(date_plan.observed_on)
            if index % 5 == 0 or index == len(plan.fsc_dates()):
                self._progress(
                    {
                        "stage": "fsc_dates",
                        "completed": len(completed_dates),
                        "total": len(plan.fsc_dates()),
                    }
                )

        source_lock = finalize_source_lock(ledger, plan, self._loader)
        summary: dict[str, object] = {
            "schema_version": 1,
            "plan_id": plan.plan_id,
            "source_lock_id": source_lock.lock_id,
            "ledger_id": ledger.ledger_id,
            "ledger_revision": ledger.revision,
            "dart_query_count": len(ledger.dart_query_batches),
            "dart_page_count": sum(
                len(item.pages) for item in ledger.dart_query_batches
            ),
            "disclosure_count": ledger.usage.disclosures,
            "document_count": len(ledger.dart_documents),
            "document_failure_count": len(ledger.document_failures),
            "document_failures_by_reason": {
                reason: sum(
                    item.reason == reason for item in ledger.document_failures
                )
                for reason in ("document_unavailable", "normalization_failed")
            },
            "fsc_weekday_count": ledger.usage.fsc_weekdays,
            "fsc_snapshot_count": len(ledger.fsc_snapshots),
            "usage": asdict(ledger.usage),
        }
        return CorpusCollectionResult(source_lock, ledger, summary)

    def _commit(
        self,
        ledger: CollectionLedgerV1,
        plan: CorpusPlanV1,
        **changes: object,
    ) -> CollectionLedgerV1:
        replacement = replace(ledger, revision=ledger.revision + 1, **changes)
        validate_ledger_plan(replacement, plan)
        return self._ledger_store.commit(ledger, replacement)

    def _reserve(
        self,
        ledger: CollectionLedgerV1,
        plan: CorpusPlanV1,
        **increments: int,
    ) -> CollectionLedgerV1:
        return self._commit(
            ledger,
            plan,
            usage=ledger.usage.plus(**increments),
        )

    def _collect_query(
        self,
        ledger: CollectionLedgerV1,
        plan: CorpusPlanV1,
        query: DartQueryPlan,
    ) -> CollectionLedgerV1:
        pages: list[DartDisclosurePageLock] = []
        records = []

        def reserve_request() -> None:
            nonlocal ledger
            ledger = self._reserve(
                ledger,
                plan,
                external_requests=1,
                dart_index_pages=1,
            )

        for page in self._dart.iter_disclosure_pages(
            start_date=query.start_date,
            end_date=query.end_date,
            corporate_class=query.corporate_class,
            before_request=reserve_request,
        ):
            ledger = self._reserve(
                ledger,
                plan,
                raw_bytes=len(page.raw_response),
            )
            persisted = self._pipeline.persist_disclosure_page(page)
            if persisted.normalized is None:
                raise ImmutableArtifactConflict(
                    "A persisted disclosure page has no normalized companion"
                )
            pages.append(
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
            for record in page.records:
                if not query.start_date <= record.receipt_date <= query.end_date:
                    raise CollectionLedgerError(
                        "DART returned a disclosure outside its preregistered query"
                    )
                if record.corporate_class != query.corporate_class:
                    raise CollectionLedgerError(
                        "DART returned another corporate class inside a locked query"
                    )
            records.extend(page.records)
        if not pages:
            raise CollectionLedgerError("DART query produced no lockable response page")
        batch = DartQueryBatchLock(
            start_date=query.start_date,
            end_date=query.end_date,
            corporate_class=query.corporate_class,
            query_fingerprint=query.query_id,
            pages=tuple(pages),
        )
        existing_receipts = {
            item.rcept_no for item in self._verified_disclosures(ledger)
        }
        new_receipts = [item.rcept_no for item in records]
        if len(set(new_receipts)) != len(new_receipts) or existing_receipts & set(
            new_receipts
        ):
            raise CollectionLedgerError("DART corpus contains a duplicate receipt")
        return self._commit(
            ledger,
            plan,
            usage=ledger.usage.plus(disclosures=len(records)),
            dart_query_batches=(*ledger.dart_query_batches, batch),
        )

    def _collect_document(
        self,
        ledger: CollectionLedgerV1,
        plan: CorpusPlanV1,
        rcept_no: str,
    ) -> CollectionLedgerV1:
        ledger = self._reserve(
            ledger,
            plan,
            external_requests=1,
            document_requests=1,
        )
        try:
            archive = self._dart.fetch_document_archive(rcept_no)
        except DocumentUnavailable:
            return self._commit(
                ledger,
                plan,
                document_failures=(
                    *ledger.document_failures,
                    DocumentFailureV1(rcept_no, "document_unavailable"),
                ),
            )
        ledger = self._reserve(
            ledger,
            plan,
            raw_bytes=len(archive.archive),
        )
        normalizer = DartDocumentNormalizer()
        try:
            bundle = normalizer.normalize(
                rcept_no=archive.rcept_no,
                archive_bytes=archive.archive,
            )
        except DocumentNormalizationError:
            persisted = self._pipeline.persist_document(archive).raw
            return self._commit(
                ledger,
                plan,
                document_failures=(
                    *ledger.document_failures,
                    DocumentFailureV1(
                        rcept_no,
                        "normalization_failed",
                        _artifact_ref(
                            persisted,
                            zone="raw",
                            provider="dart",
                            collection="documents",
                        ),
                    ),
                ),
            )
        persisted = self._pipeline.persist_normalized_document(archive, bundle)
        document = DartDocumentLock(
            rcept_no=rcept_no,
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
        return self._commit(
            ledger,
            plan,
            dart_documents=(*ledger.dart_documents, document),
        )

    def _collect_fsc_date(
        self,
        ledger: CollectionLedgerV1,
        plan: CorpusPlanV1,
        observed_on: date,
    ) -> CollectionLedgerV1:
        locks: list[FscSnapshotLock] = []

        def reserve_request() -> None:
            nonlocal ledger
            ledger = self._reserve(ledger, plan, external_requests=1)

        for market in FscMarket:
            snapshot = self._fsc.fetch_daily_snapshot(
                market,
                observed_on,
                before_request=reserve_request,
            )
            ledger = self._reserve(
                ledger,
                plan,
                raw_bytes=sum(len(page.raw_response) for page in snapshot.pages),
            )
            persisted = self._pipeline.persist_fsc_stock_prices(snapshot)
            locks.append(
                FscSnapshotLock(
                    trade_date=observed_on,
                    market=market.value,
                    row_count=len(snapshot.bars),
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
        if {item.row_count == 0 for item in locks} not in ({True}, {False}):
            raise CollectionLedgerError(
                "FSC markets disagree on the open/closed state of a date"
            )
        return self._commit(
            ledger,
            plan,
            usage=ledger.usage.plus(fsc_weekdays=1),
            fsc_snapshots=(*ledger.fsc_snapshots, *locks),
        )

    def _verified_disclosures(self, ledger: CollectionLedgerV1):
        return tuple(
            record
            for batch in ledger.dart_query_batches
            for page in batch.pages
            for record in self._loader.verify_disclosure_page(page).records
        )

    def _verify_resume(
        self, ledger: CollectionLedgerV1, plan: CorpusPlanV1
    ) -> None:
        validate_ledger_plan(ledger, plan)
        planned_queries = {
            (item.corporate_class, item.start_date, item.end_date): item.query_id
            for item in plan.dart_queries()
        }
        for batch in ledger.dart_query_batches:
            key = (batch.corporate_class, batch.start_date, batch.end_date)
            if batch.query_fingerprint != planned_queries[key]:
                raise CollectionLedgerError(
                    "Completed DART batch differs from its preregistered query ID"
                )
        disclosures = self._verified_disclosures(ledger)
        if ledger.usage.disclosures != len(disclosures):
            raise CollectionLedgerError(
                "Ledger disclosure usage differs from verified completed batches"
            )
        receipts = {item.rcept_no for item in disclosures}
        if any(item.rcept_no not in receipts for item in ledger.dart_documents):
            raise CollectionLedgerError("Ledger document is absent from completed queries")
        if any(item.rcept_no not in receipts for item in ledger.document_failures):
            raise CollectionLedgerError("Ledger document failure is absent from queries")
        for document in ledger.dart_documents:
            self._loader.verify_document(document)
        for failure in ledger.document_failures:
            if failure.raw is not None:
                self._loader.verify_artifact_ref(failure.raw)
        for snapshot in ledger.fsc_snapshots:
            self._loader.verify_fsc_snapshot(snapshot)
