"""Strict, credential-free, resumable corpus collection ledger."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, NoReturn

from ..artifacts import (
    ArtifactRef,
    CorpusSourceLockV1,
    DartDocumentLock,
    DartQueryBatchLock,
    FscSnapshotLock,
    LockedArtifactLoader,
    artifact_ref_from_mapping,
    artifact_ref_to_mapping,
    dart_document_from_mapping,
    dart_document_to_mapping,
    dart_query_batch_from_mapping,
    dart_query_batch_to_mapping,
    fsc_snapshot_from_mapping,
    fsc_snapshot_to_mapping,
)
from .contracts import CorpusCollectionPlan


COLLECTION_LEDGER_SCHEMA_VERSION = 1
DOCUMENT_FAILURE_REASONS = {"document_unavailable", "normalization_failed"}


class CollectionLedgerError(ValueError):
    """A collection ledger is corrupt, stale, or inconsistent with its plan."""


@dataclass(frozen=True, slots=True)
class CollectionUsageV1:
    external_requests: int = 0
    raw_bytes: int = 0
    dart_index_pages: int = 0
    disclosures: int = 0
    document_requests: int = 0
    fsc_weekdays: int = 0

    def __post_init__(self) -> None:
        values = (
            self.external_requests,
            self.raw_bytes,
            self.dart_index_pages,
            self.disclosures,
            self.document_requests,
            self.fsc_weekdays,
        )
        if any(type(value) is not int or value < 0 for value in values):
            raise CollectionLedgerError("Collection usage counters must be nonnegative integers")

    def plus(
        self,
        *,
        external_requests: int = 0,
        raw_bytes: int = 0,
        dart_index_pages: int = 0,
        disclosures: int = 0,
        document_requests: int = 0,
        fsc_weekdays: int = 0,
    ) -> CollectionUsageV1:
        increments = (
            external_requests,
            raw_bytes,
            dart_index_pages,
            disclosures,
            document_requests,
            fsc_weekdays,
        )
        if any(type(value) is not int or value < 0 for value in increments):
            raise CollectionLedgerError("Collection usage increments must be nonnegative")
        return CollectionUsageV1(
            external_requests=self.external_requests + external_requests,
            raw_bytes=self.raw_bytes + raw_bytes,
            dart_index_pages=self.dart_index_pages + dart_index_pages,
            disclosures=self.disclosures + disclosures,
            document_requests=self.document_requests + document_requests,
            fsc_weekdays=self.fsc_weekdays + fsc_weekdays,
        )


@dataclass(frozen=True, slots=True)
class DocumentFailureV1:
    rcept_no: str
    reason: str
    raw: ArtifactRef | None = None

    def __post_init__(self) -> None:
        if len(self.rcept_no) != 14 or not self.rcept_no.isdigit():
            raise CollectionLedgerError("Failed document receipt must contain fourteen digits")
        if self.reason not in DOCUMENT_FAILURE_REASONS:
            raise CollectionLedgerError("Document failure reason is not registered")
        if self.reason == "normalization_failed" and self.raw is None:
            raise CollectionLedgerError("A normalization failure must retain its exact raw archive")
        if self.reason == "document_unavailable" and self.raw is not None:
            raise CollectionLedgerError("An unavailable document cannot claim a raw archive")


@dataclass(frozen=True, slots=True)
class CollectionLedgerV1:
    plan_id: str
    revision: int = 0
    usage: CollectionUsageV1 = field(default_factory=CollectionUsageV1)
    dart_query_batches: tuple[DartQueryBatchLock, ...] = ()
    dart_documents: tuple[DartDocumentLock, ...] = ()
    document_failures: tuple[DocumentFailureV1, ...] = ()
    fsc_snapshots: tuple[FscSnapshotLock, ...] = ()
    schema_version: int = field(default=COLLECTION_LEDGER_SCHEMA_VERSION, init=False)

    def __post_init__(self) -> None:
        if len(self.plan_id) != 64 or any(
            character not in "0123456789abcdef" for character in self.plan_id
        ):
            raise CollectionLedgerError("Collection ledger plan_id must be lowercase SHA-256")
        if type(self.revision) is not int or self.revision < 0:
            raise CollectionLedgerError("Collection ledger revision must be nonnegative")
        batches = tuple(
            sorted(
                self.dart_query_batches,
                key=lambda item: (item.corporate_class, item.start_date, item.end_date),
            )
        )
        batch_keys = [
            (item.corporate_class, item.start_date, item.end_date) for item in batches
        ]
        if len(set(batch_keys)) != len(batch_keys):
            raise CollectionLedgerError("Collection ledger repeats a DART query batch")
        documents = tuple(sorted(self.dart_documents, key=lambda item: item.rcept_no))
        failures = tuple(sorted(self.document_failures, key=lambda item: item.rcept_no))
        document_receipts = [item.rcept_no for item in documents]
        failure_receipts = [item.rcept_no for item in failures]
        if len(set(document_receipts)) != len(document_receipts):
            raise CollectionLedgerError("Collection ledger repeats a DART document")
        if len(set(failure_receipts)) != len(failure_receipts):
            raise CollectionLedgerError("Collection ledger repeats a document failure")
        if set(document_receipts) & set(failure_receipts):
            raise CollectionLedgerError("A receipt cannot be both successful and failed")
        snapshots = tuple(
            sorted(self.fsc_snapshots, key=lambda item: (item.trade_date, item.market))
        )
        snapshot_keys = [(item.trade_date, item.market) for item in snapshots]
        if len(set(snapshot_keys)) != len(snapshot_keys):
            raise CollectionLedgerError("Collection ledger repeats an FSC snapshot")
        dates = {item.trade_date for item in snapshots}
        for observed_on in dates:
            markets = {item.market for item in snapshots if item.trade_date == observed_on}
            if markets != {"KOSPI", "KOSDAQ"}:
                raise CollectionLedgerError(
                    "A ledger commits FSC snapshots only as a complete two-market date"
                )
        if self.usage.dart_index_pages < sum(len(item.pages) for item in batches):
            raise CollectionLedgerError("DART page usage is below committed page count")
        if self.usage.document_requests < len(documents) + len(failures):
            raise CollectionLedgerError("Document request usage is below accounted receipts")
        if self.usage.fsc_weekdays < len(dates):
            raise CollectionLedgerError("FSC weekday usage is below committed date count")
        object.__setattr__(self, "dart_query_batches", batches)
        object.__setattr__(self, "dart_documents", documents)
        object.__setattr__(self, "document_failures", failures)
        object.__setattr__(self, "fsc_snapshots", snapshots)

    @property
    def ledger_id(self) -> str:
        return hashlib.sha256(self.canonical_bytes(include_ledger_id=False)).hexdigest()

    def to_mapping(self, *, include_ledger_id: bool = True) -> dict[str, object]:
        value: dict[str, object] = {
            "schema_version": self.schema_version,
            "plan_id": self.plan_id,
            "revision": self.revision,
            "usage": {
                "external_requests": self.usage.external_requests,
                "raw_bytes": self.usage.raw_bytes,
                "dart_index_pages": self.usage.dart_index_pages,
                "disclosures": self.usage.disclosures,
                "document_requests": self.usage.document_requests,
                "fsc_weekdays": self.usage.fsc_weekdays,
            },
            "dart_query_batches": [
                dart_query_batch_to_mapping(item) for item in self.dart_query_batches
            ],
            "dart_documents": [
                dart_document_to_mapping(item) for item in self.dart_documents
            ],
            "document_failures": [
                {
                    "rcept_no": item.rcept_no,
                    "reason": item.reason,
                    "raw": artifact_ref_to_mapping(item.raw) if item.raw else None,
                }
                for item in self.document_failures
            ],
            "fsc_snapshots": [
                fsc_snapshot_to_mapping(item) for item in self.fsc_snapshots
            ],
        }
        if include_ledger_id:
            value["ledger_id"] = self.ledger_id
        return value

    def canonical_bytes(self, *, include_ledger_id: bool = True) -> bytes:
        return _canonical_json(self.to_mapping(include_ledger_id=include_ledger_id))

    @classmethod
    def from_bytes(cls, content: bytes) -> CollectionLedgerV1:
        try:
            value = json.loads(
                content.decode("utf-8"),
                object_pairs_hook=_unique_object,
                parse_float=_reject_float,
                parse_constant=_reject_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise CollectionLedgerError("Collection ledger is not strict UTF-8 JSON") from error
        if not isinstance(value, Mapping):
            raise CollectionLedgerError("Collection ledger must be a JSON object")
        return cls.from_mapping(value)

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> CollectionLedgerV1:
        expected = {
            "schema_version",
            "plan_id",
            "revision",
            "usage",
            "dart_query_batches",
            "dart_documents",
            "document_failures",
            "fsc_snapshots",
            "ledger_id",
        }
        if set(value) != expected or value["schema_version"] != COLLECTION_LEDGER_SCHEMA_VERSION:
            raise CollectionLedgerError("Collection ledger fields do not match schema v1")
        usage_value = _mapping(value["usage"], "usage")
        usage_fields = {
            "external_requests",
            "raw_bytes",
            "dart_index_pages",
            "disclosures",
            "document_requests",
            "fsc_weekdays",
        }
        if set(usage_value) != usage_fields:
            raise CollectionLedgerError("Collection usage fields do not match schema v1")
        failures: list[DocumentFailureV1] = []
        for item in _list(value["document_failures"], "document_failures"):
            failure = _mapping(item, "document failure")
            if set(failure) != {"rcept_no", "reason", "raw"}:
                raise CollectionLedgerError("Document failure fields do not match schema v1")
            raw_value = failure["raw"]
            failures.append(
                DocumentFailureV1(
                    rcept_no=_string(failure["rcept_no"]),
                    reason=_string(failure["reason"]),
                    raw=(
                        None
                        if raw_value is None
                        else artifact_ref_from_mapping(raw_value)
                    ),
                )
            )
        ledger = cls(
            plan_id=_string(value["plan_id"]),
            revision=_integer(value["revision"]),
            usage=CollectionUsageV1(
                external_requests=_integer(usage_value["external_requests"]),
                raw_bytes=_integer(usage_value["raw_bytes"]),
                dart_index_pages=_integer(usage_value["dart_index_pages"]),
                disclosures=_integer(usage_value["disclosures"]),
                document_requests=_integer(usage_value["document_requests"]),
                fsc_weekdays=_integer(usage_value["fsc_weekdays"]),
            ),
            dart_query_batches=tuple(
                dart_query_batch_from_mapping(item)
                for item in _list(value["dart_query_batches"], "dart_query_batches")
            ),
            dart_documents=tuple(
                dart_document_from_mapping(item)
                for item in _list(value["dart_documents"], "dart_documents")
            ),
            document_failures=tuple(failures),
            fsc_snapshots=tuple(
                fsc_snapshot_from_mapping(item)
                for item in _list(value["fsc_snapshots"], "fsc_snapshots")
            ),
        )
        if _string(value["ledger_id"]) != ledger.ledger_id:
            raise CollectionLedgerError("Collection ledger ID does not match its contents")
        return ledger


class CollectionLedgerStore:
    """Optimistic, atomic persistence for one mutable collection ledger."""

    def __init__(self, path: Path) -> None:
        self.path = path.expanduser().resolve()

    def load_or_create(self, plan: CorpusCollectionPlan) -> CollectionLedgerV1:
        if self.path.exists():
            ledger = self._read()
            if ledger.plan_id != plan.plan_id:
                raise CollectionLedgerError("Collection ledger belongs to another corpus plan")
            validate_ledger_plan(ledger, plan)
            return ledger
        ledger = CollectionLedgerV1(plan_id=plan.plan_id)
        self._atomic_write(ledger.canonical_bytes(), require_absent=True)
        return ledger

    def commit(
        self,
        previous: CollectionLedgerV1,
        replacement: CollectionLedgerV1,
    ) -> CollectionLedgerV1:
        if replacement.plan_id != previous.plan_id:
            raise CollectionLedgerError("A ledger update cannot change plan_id")
        if replacement.revision != previous.revision + 1:
            raise CollectionLedgerError("A ledger update must advance exactly one revision")
        current = self._read()
        if current.ledger_id != previous.ledger_id:
            raise CollectionLedgerError("Collection ledger changed concurrently or was tampered")
        self._atomic_write(replacement.canonical_bytes(), require_absent=False)
        return replacement

    def _read(self) -> CollectionLedgerV1:
        if not self.path.is_file() or self.path.is_symlink():
            raise CollectionLedgerError("Collection ledger is unavailable or not a regular file")
        return CollectionLedgerV1.from_bytes(self.path.read_bytes())

    def _atomic_write(self, content: bytes, *, require_absent: bool) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.parent.is_symlink():
            raise CollectionLedgerError("Collection ledger directory cannot be a symlink")
        if require_absent and self.path.exists():
            raise CollectionLedgerError("Collection ledger appeared concurrently")
        temporary = self.path.parent / f".{self.path.name}.{uuid.uuid4().hex}.tmp"
        try:
            with temporary.open("xb") as output:
                output.write(content)
                output.flush()
                os.fsync(output.fileno())
            if require_absent and self.path.exists():
                raise CollectionLedgerError("Collection ledger appeared concurrently")
            os.replace(temporary, self.path)
        finally:
            if temporary.exists():
                temporary.unlink()


def validate_ledger_plan(
    ledger: CollectionLedgerV1, plan: CorpusCollectionPlan
) -> None:
    """Reject completed units that were not preregistered by the exact plan."""

    if ledger.plan_id != plan.plan_id:
        raise CollectionLedgerError("Collection ledger plan_id differs from the plan")
    planned_queries = {
        (item.corporate_class, item.start_date, item.end_date)
        for item in plan.dart_queries()
    }
    completed_queries = {
        (item.corporate_class, item.start_date, item.end_date)
        for item in ledger.dart_query_batches
    }
    if not completed_queries <= planned_queries:
        raise CollectionLedgerError("Ledger contains a DART query absent from the plan")
    planned_dates = {item.observed_on for item in plan.fsc_dates()}
    if any(item.trade_date not in planned_dates for item in ledger.fsc_snapshots):
        raise CollectionLedgerError("Ledger contains an FSC date absent from the plan")
    _validate_budget(ledger, plan)


def finalize_source_lock(
    ledger: CollectionLedgerV1,
    plan: CorpusCollectionPlan,
    loader: LockedArtifactLoader,
) -> CorpusSourceLockV1:
    """Finalize only a complete, artifact-verified, exactly accounted corpus."""

    validate_ledger_plan(ledger, plan)
    planned_queries = {
        (item.corporate_class, item.start_date, item.end_date)
        for item in plan.dart_queries()
    }
    completed_queries = {
        (item.corporate_class, item.start_date, item.end_date)
        for item in ledger.dart_query_batches
    }
    if completed_queries != planned_queries:
        raise CollectionLedgerError("Cannot finalize before every DART query is complete")
    query_ids = {
        (item.corporate_class, item.start_date, item.end_date): item.query_id
        for item in plan.dart_queries()
    }
    if any(
        item.query_fingerprint
        != query_ids[(item.corporate_class, item.start_date, item.end_date)]
        for item in ledger.dart_query_batches
    ):
        raise CollectionLedgerError("Completed DART query ID differs from the plan")
    disclosures = []
    for batch in ledger.dart_query_batches:
        for page in batch.pages:
            disclosures.extend(loader.verify_disclosure_page(page).records)
    receipts = [item.rcept_no for item in disclosures]
    if len(set(receipts)) != len(receipts):
        raise CollectionLedgerError("Corpus disclosure receipts are not globally unique")
    if ledger.usage.disclosures != len(receipts):
        raise CollectionLedgerError("Disclosure usage differs from verified locked rows")
    selected = plan.select_disclosures(disclosures)
    selected_receipts = {item.rcept_no for item in selected}
    if not selected_receipts <= set(receipts):
        raise CollectionLedgerError("Selected disclosure is absent from locked index rows")
    accounted = {item.rcept_no for item in ledger.dart_documents} | {
        item.rcept_no for item in ledger.document_failures
    }
    if accounted != selected_receipts:
        raise CollectionLedgerError(
            "Every selected disclosure must have exactly one document outcome"
        )
    for document in ledger.dart_documents:
        loader.verify_document(document)
    for failure in ledger.document_failures:
        if failure.raw is not None:
            loader.verify_artifact_ref(failure.raw)
    planned_dates = {item.observed_on for item in plan.fsc_dates()}
    completed_dates = {item.trade_date for item in ledger.fsc_snapshots}
    if completed_dates != planned_dates:
        raise CollectionLedgerError("Cannot finalize before every FSC date is complete")
    for snapshot in ledger.fsc_snapshots:
        loader.verify_fsc_snapshot(snapshot)
    lock = CorpusSourceLockV1(
        corpus_plan_id=plan.plan_id,
        disclosure_start=plan.disclosure_start,
        disclosure_end=plan.disclosure_end,
        market_start=plan.market_start,
        market_end=plan.market_end,
        dart_query_batches=ledger.dart_query_batches,
        dart_documents=ledger.dart_documents,
        fsc_snapshots=ledger.fsc_snapshots,
    )
    loader.load_corpus(lock)
    return lock


def _validate_budget(ledger: CollectionLedgerV1, plan: CorpusCollectionPlan) -> None:
    usage = ledger.usage
    budget = plan.budget
    comparisons = (
        (usage.dart_index_pages, budget.maximum_dart_index_pages, "DART page"),
        (usage.disclosures, budget.maximum_disclosures, "disclosure"),
        (usage.document_requests, budget.maximum_document_requests, "document request"),
        (usage.fsc_weekdays, budget.maximum_fsc_weekdays, "FSC weekday"),
        (usage.external_requests, budget.maximum_external_requests, "external request"),
        (usage.raw_bytes, budget.maximum_raw_bytes, "raw byte"),
    )
    for actual, maximum, name in comparisons:
        if actual > maximum:
            raise CollectionLedgerError(f"Collection ledger exceeds its {name} budget")


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
    ).encode("utf-8")


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise CollectionLedgerError(f"Collection ledger {name} must be a JSON object")
    return value


def _list(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        raise CollectionLedgerError(f"Collection ledger {name} must be a JSON array")
    return value


def _string(value: object) -> str:
    if not isinstance(value, str):
        raise CollectionLedgerError("Expected a collection-ledger JSON string")
    return value


def _integer(value: object) -> int:
    if type(value) is not int:
        raise CollectionLedgerError("Expected a collection-ledger JSON integer")
    return value


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise CollectionLedgerError(f"Duplicate collection-ledger JSON key: {key}")
        result[key] = value
    return result


def _reject_float(value: str) -> NoReturn:
    raise CollectionLedgerError(f"Floating-point values are forbidden: {value}")


def _reject_constant(value: str) -> NoReturn:
    raise CollectionLedgerError(f"Non-finite values are forbidden: {value}")
