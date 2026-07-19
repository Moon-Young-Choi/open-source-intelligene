"""Canonical exact-source lock for deterministic offline dataset builds."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Mapping, NoReturn

from ..ingestion.dart import dart_query_fingerprint
from .contracts import ArtifactContractError, ArtifactRef


SOURCE_LOCK_SCHEMA_VERSION = 1
CORPUS_SOURCE_LOCK_SCHEMA_VERSION = 1
SUPPORTED_FSC_SOURCE_SCHEMA_VERSION = "1.0"
SUPPORTED_FSC_PRICE_BASIS = "provider_reported_unadjusted_nominal_ohlc"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_RECEIPT_NUMBER = re.compile(r"^[0-9]{14}$")
_FSC_MARKETS = frozenset({"KOSPI", "KOSDAQ"})
_SENSITIVE_QUERY_KEYS = frozenset(
    {"crtfc_key", "servicekey", "auth_key", "authorization", "api_key"}
)


class SourceLockError(ValueError):
    """A source lock is malformed, ambiguous, incomplete, or non-canonical."""


def _require_sha256(value: str, *, field_name: str) -> None:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise SourceLockError(f"{field_name} must be a full lowercase SHA-256")


def _require_artifact(
    reference: ArtifactRef,
    *,
    zone: str,
    provider: str,
    collection: str,
) -> None:
    expected = (zone, provider, collection)
    observed = (reference.zone, reference.provider, reference.collection)
    if observed != expected:
        raise SourceLockError(
            f"Artifact reference contract differs: expected {expected}, got {observed}"
        )


def canonical_query_fingerprint(query: Mapping[str, object]) -> str:
    """Hash a credential-free canonical query mapping."""

    if not isinstance(query, Mapping) or not query:
        raise SourceLockError("A non-empty canonical query mapping is required")
    for key, value in query.items():
        if not isinstance(key, str) or not key:
            raise SourceLockError("Query keys must be non-empty strings")
        if key.casefold() in _SENSITIVE_QUERY_KEYS:
            raise SourceLockError("Credential-bearing query keys cannot enter a source lock")
        if value is None or isinstance(value, (float, dict, list, tuple, set)):
            raise SourceLockError("Query values must be scalar and deterministic")
    return dart_query_fingerprint(query)  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class DartDisclosurePageLock:
    """Exact raw/bronze pair for one page of one canonical DART query."""

    page_number: int
    total_pages: int
    query_fingerprint: str
    raw: ArtifactRef
    normalized: ArtifactRef

    def __post_init__(self) -> None:
        if type(self.page_number) is not int or self.page_number <= 0:
            raise SourceLockError("DART page_number must be a positive integer")
        if type(self.total_pages) is not int or self.total_pages <= 0:
            raise SourceLockError("DART total_pages must be a positive integer")
        if self.page_number > self.total_pages:
            raise SourceLockError("DART page_number cannot exceed total_pages")
        _require_sha256(self.query_fingerprint, field_name="query_fingerprint")
        _require_artifact(
            self.raw,
            zone="raw",
            provider="dart",
            collection="disclosure_index",
        )
        _require_artifact(
            self.normalized,
            zone="bronze",
            provider="dart",
            collection="disclosure_index",
        )
        if self.raw.identity != self.normalized.identity:
            raise SourceLockError("DART disclosure raw/bronze identities must match")


@dataclass(frozen=True, slots=True)
class DartDocumentLock:
    """Exact raw ZIP and parser-versioned silver companions for one receipt."""

    rcept_no: str
    raw: ArtifactRef
    entries: ArtifactRef
    blocks: ArtifactRef

    def __post_init__(self) -> None:
        if not _RECEIPT_NUMBER.fullmatch(self.rcept_no):
            raise SourceLockError("DART document receipt number must contain 14 digits")
        _require_artifact(
            self.raw,
            zone="raw",
            provider="dart",
            collection="documents",
        )
        _require_artifact(
            self.entries,
            zone="silver",
            provider="dart",
            collection="document_entries",
        )
        _require_artifact(
            self.blocks,
            zone="silver",
            provider="dart",
            collection="document_blocks",
        )
        if self.entries.identity != self.blocks.identity:
            raise SourceLockError("DART silver entry/block identities must match")
        if self.rcept_no not in self.raw.identity or self.rcept_no not in self.entries.identity:
            raise SourceLockError("DART document identities must contain their receipt number")


@dataclass(frozen=True, slots=True)
class FscSnapshotLock:
    """Exact raw-page set and bronze companions for one date and market."""

    trade_date: date
    market: str
    row_count: int
    source_schema_version: str
    price_basis: str
    raw_pages: tuple[ArtifactRef, ...]
    market_bars: ArtifactRef
    instrument_observations: ArtifactRef

    def __post_init__(self) -> None:
        if self.market not in _FSC_MARKETS:
            raise SourceLockError("FSC market must be KOSPI or KOSDAQ")
        if type(self.row_count) is not int or self.row_count < 0:
            raise SourceLockError("FSC row_count must be a non-negative integer")
        if self.source_schema_version != SUPPORTED_FSC_SOURCE_SCHEMA_VERSION:
            raise SourceLockError("Unsupported FSC source schema version")
        if self.price_basis != SUPPORTED_FSC_PRICE_BASIS:
            raise SourceLockError("Unsupported FSC price basis")
        if not self.raw_pages:
            raise SourceLockError("An FSC snapshot lock requires every raw page")
        for reference in self.raw_pages:
            _require_artifact(
                reference,
                zone="raw",
                provider="fsc",
                collection="stock_price_pages",
            )
        _require_artifact(
            self.market_bars,
            zone="bronze",
            provider="fsc",
            collection="market_bars",
        )
        _require_artifact(
            self.instrument_observations,
            zone="bronze",
            provider="fsc",
            collection="instrument_observations",
        )
        if self.market_bars.identity != self.instrument_observations.identity:
            raise SourceLockError("FSC bronze companion identities must match")
        prefix = (
            f"{self.market.lower()}-{self.trade_date:%Y%m%d}-"
            f"schema-v{self.source_schema_version}"
        )
        if not self.market_bars.identity.startswith(prefix):
            raise SourceLockError("FSC bronze identity does not match date/market/schema")
        if any(not reference.identity.startswith(prefix) for reference in self.raw_pages):
            raise SourceLockError("FSC raw-page identity does not match date/market/schema")
        sorted_pages = tuple(sorted(self.raw_pages, key=lambda ref: ref.identity))
        if len({reference.identity for reference in sorted_pages}) != len(sorted_pages):
            raise SourceLockError("FSC snapshot lock contains duplicate raw pages")
        page_pattern = re.compile(rf"^{re.escape(prefix)}-page-([0-9]{{4}})$")
        page_numbers: list[int] = []
        for reference in sorted_pages:
            match = page_pattern.fullmatch(reference.identity)
            if match is None:
                raise SourceLockError("FSC raw-page identity has no canonical page number")
            page_numbers.append(int(match.group(1)))
        if page_numbers != list(range(1, len(sorted_pages) + 1)):
            raise SourceLockError("FSC raw-page set is not contiguous and complete")
        object.__setattr__(self, "raw_pages", sorted_pages)


@dataclass(frozen=True, slots=True)
class SourceLockV1:
    """All immutable source artifacts admitted to one offline dataset build."""

    pilot_start: date
    pilot_end: date
    dart_query_fingerprint: str
    dart_disclosure_pages: tuple[DartDisclosurePageLock, ...]
    dart_documents: tuple[DartDocumentLock, ...]
    fsc_snapshots: tuple[FscSnapshotLock, ...]
    schema_version: int = field(default=SOURCE_LOCK_SCHEMA_VERSION, init=False)

    def __post_init__(self) -> None:
        if self.pilot_start > self.pilot_end:
            raise SourceLockError("Pilot start cannot follow pilot end")
        _require_sha256(
            self.dart_query_fingerprint,
            field_name="dart_query_fingerprint",
        )
        if not self.dart_disclosure_pages:
            raise SourceLockError("A source lock requires DART disclosure pages")
        if not self.fsc_snapshots:
            raise SourceLockError("A source lock requires FSC snapshots")

        pages = tuple(sorted(self.dart_disclosure_pages, key=lambda item: item.page_number))
        total_pages = {page.total_pages for page in pages}
        if len(total_pages) != 1:
            raise SourceLockError("DART disclosure pages disagree on total_pages")
        expected_pages = tuple(range(1, next(iter(total_pages)) + 1))
        if tuple(page.page_number for page in pages) != expected_pages:
            raise SourceLockError("DART disclosure page set is not contiguous and complete")
        if pages[0].query_fingerprint != self.dart_query_fingerprint:
            raise SourceLockError("DART source-lock anchor differs from its first page")
        if len({page.query_fingerprint for page in pages}) != len(pages):
            raise SourceLockError("DART paginated page queries must have unique provenance")

        documents = tuple(sorted(self.dart_documents, key=lambda item: item.rcept_no))
        if len({document.rcept_no for document in documents}) != len(documents):
            raise SourceLockError("A DART receipt has multiple locked document bundles")

        snapshots = tuple(
            sorted(
                self.fsc_snapshots,
                key=lambda item: (
                    item.trade_date,
                    item.market,
                    item.source_schema_version,
                ),
            )
        )
        snapshot_keys = [
            (item.trade_date, item.market, item.source_schema_version)
            for item in snapshots
        ]
        if len(set(snapshot_keys)) != len(snapshot_keys):
            raise SourceLockError("Ambiguous duplicate FSC date/market/schema snapshot")
        by_date: dict[date, list[FscSnapshotLock]] = {}
        for snapshot in snapshots:
            by_date.setdefault(snapshot.trade_date, []).append(snapshot)
        for trade_date, day_snapshots in by_date.items():
            markets = {snapshot.market for snapshot in day_snapshots}
            if markets != _FSC_MARKETS or len(day_snapshots) != len(_FSC_MARKETS):
                raise SourceLockError(
                    f"FSC date {trade_date.isoformat()} lacks exact KOSPI/KOSDAQ coverage"
                )
            empty_states = {snapshot.row_count == 0 for snapshot in day_snapshots}
            if len(empty_states) != 1:
                raise SourceLockError(
                    f"FSC date {trade_date.isoformat()} mixes empty and non-empty markets"
                )
            if trade_date.weekday() >= 5 and empty_states == {False}:
                raise SourceLockError(
                    f"FSC weekend {trade_date.isoformat()} cannot be an open session"
                )

        coverage_start = min(by_date)
        coverage_end = max(by_date)
        if coverage_start > self.pilot_start or coverage_end < self.pilot_end:
            raise SourceLockError("FSC coverage does not contain the pilot disclosure window")
        current = coverage_start
        while current <= coverage_end:
            if current.weekday() < 5 and current not in by_date:
                raise SourceLockError(
                    f"FSC source lock has an unclassified weekday: {current.isoformat()}"
                )
            current += timedelta(days=1)

        object.__setattr__(self, "dart_disclosure_pages", pages)
        object.__setattr__(self, "dart_documents", documents)
        object.__setattr__(self, "fsc_snapshots", snapshots)

    @property
    def lock_id(self) -> str:
        return hashlib.sha256(self.canonical_bytes(include_lock_id=False)).hexdigest()

    def to_mapping(self, *, include_lock_id: bool = True) -> dict[str, object]:
        mapping: dict[str, object] = {
            "schema_version": self.schema_version,
            "pilot_start": self.pilot_start.isoformat(),
            "pilot_end": self.pilot_end.isoformat(),
            "dart_query_fingerprint": self.dart_query_fingerprint,
            "dart_disclosure_pages": [
                {
                    "page_number": page.page_number,
                    "total_pages": page.total_pages,
                    "query_fingerprint": page.query_fingerprint,
                    "raw": _artifact_mapping(page.raw),
                    "normalized": _artifact_mapping(page.normalized),
                }
                for page in self.dart_disclosure_pages
            ],
            "dart_documents": [
                {
                    "rcept_no": document.rcept_no,
                    "raw": _artifact_mapping(document.raw),
                    "entries": _artifact_mapping(document.entries),
                    "blocks": _artifact_mapping(document.blocks),
                }
                for document in self.dart_documents
            ],
            "fsc_snapshots": [
                {
                    "trade_date": snapshot.trade_date.isoformat(),
                    "market": snapshot.market,
                    "row_count": snapshot.row_count,
                    "source_schema_version": snapshot.source_schema_version,
                    "price_basis": snapshot.price_basis,
                    "raw_pages": [
                        _artifact_mapping(reference) for reference in snapshot.raw_pages
                    ],
                    "market_bars": _artifact_mapping(snapshot.market_bars),
                    "instrument_observations": _artifact_mapping(
                        snapshot.instrument_observations
                    ),
                }
                for snapshot in self.fsc_snapshots
            ],
        }
        if include_lock_id:
            mapping["lock_id"] = self.lock_id
        return mapping

    def canonical_bytes(self, *, include_lock_id: bool = True) -> bytes:
        return (
            json.dumps(
                self.to_mapping(include_lock_id=include_lock_id),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")

    @classmethod
    def from_bytes(cls, content: bytes) -> SourceLockV1:
        try:
            value = json.loads(
                content.decode("utf-8"),
                object_pairs_hook=_unique_object,
                parse_float=_reject_float,
                parse_constant=_reject_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise SourceLockError("Source lock is not strict UTF-8 JSON") from error
        if not isinstance(value, dict):
            raise SourceLockError("Source lock must be a JSON object")
        return cls.from_mapping(value)

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> SourceLockV1:
        expected = {
            "schema_version",
            "pilot_start",
            "pilot_end",
            "dart_query_fingerprint",
            "dart_disclosure_pages",
            "dart_documents",
            "fsc_snapshots",
            "lock_id",
        }
        if set(value) != expected:
            raise SourceLockError("Source lock fields do not match schema v1")
        if value["schema_version"] != SOURCE_LOCK_SCHEMA_VERSION:
            raise SourceLockError("Unsupported source-lock schema version")
        try:
            pilot_start = date.fromisoformat(_require_string(value["pilot_start"]))
            pilot_end = date.fromisoformat(_require_string(value["pilot_end"]))
        except ValueError as error:
            raise SourceLockError("Pilot dates must be ISO calendar dates") from error
        pages_value = _require_list(value["dart_disclosure_pages"], "dart_disclosure_pages")
        documents_value = _require_list(value["dart_documents"], "dart_documents")
        snapshots_value = _require_list(value["fsc_snapshots"], "fsc_snapshots")
        lock = cls(
            pilot_start=pilot_start,
            pilot_end=pilot_end,
            dart_query_fingerprint=_require_string(value["dart_query_fingerprint"]),
            dart_disclosure_pages=tuple(_page_from_mapping(item) for item in pages_value),
            dart_documents=tuple(_document_from_mapping(item) for item in documents_value),
            fsc_snapshots=tuple(_fsc_from_mapping(item) for item in snapshots_value),
        )
        declared_lock_id = _require_string(value["lock_id"])
        if declared_lock_id != lock.lock_id:
            raise SourceLockError("Source lock ID does not match its canonical contents")
        return lock


@dataclass(frozen=True, slots=True)
class DartQueryBatchLock:
    """One complete <=92-day OpenDART query inside a larger corpus lock."""

    start_date: date
    end_date: date
    corporate_class: str
    query_fingerprint: str
    pages: tuple[DartDisclosurePageLock, ...]

    def __post_init__(self) -> None:
        if self.start_date > self.end_date:
            raise SourceLockError("DART corpus query start cannot follow its end")
        if (self.end_date - self.start_date).days >= 92:
            raise SourceLockError("DART corpus query cannot exceed 92 inclusive days")
        if self.corporate_class not in {"Y", "K"}:
            raise SourceLockError("DART corpus class must be Y or K")
        _require_sha256(self.query_fingerprint, field_name="query_fingerprint")
        if not self.pages:
            raise SourceLockError("DART corpus query requires every page")
        pages = tuple(sorted(self.pages, key=lambda item: item.page_number))
        total_pages = {page.total_pages for page in pages}
        if len(total_pages) != 1:
            raise SourceLockError("DART corpus query pages disagree on total_pages")
        expected = tuple(range(1, next(iter(total_pages)) + 1))
        if tuple(page.page_number for page in pages) != expected:
            raise SourceLockError("DART corpus query page set is incomplete")
        if len({page.query_fingerprint for page in pages}) != len(pages):
            raise SourceLockError("DART corpus pages must have unique page-query provenance")
        object.__setattr__(self, "pages", pages)


@dataclass(frozen=True, slots=True)
class CorpusSourceLockV1:
    """Multiple complete DART queries plus one shared exact FSC calendar."""

    corpus_plan_id: str
    disclosure_start: date
    disclosure_end: date
    market_start: date
    market_end: date
    dart_query_batches: tuple[DartQueryBatchLock, ...]
    dart_documents: tuple[DartDocumentLock, ...]
    fsc_snapshots: tuple[FscSnapshotLock, ...]
    schema_version: int = field(default=CORPUS_SOURCE_LOCK_SCHEMA_VERSION, init=False)

    def __post_init__(self) -> None:
        _require_sha256(self.corpus_plan_id, field_name="corpus_plan_id")
        if self.disclosure_start > self.disclosure_end:
            raise SourceLockError("Corpus disclosure start cannot follow its end")
        if self.market_start > self.disclosure_start or self.market_end <= self.disclosure_end:
            raise SourceLockError(
                "Corpus market coverage must begin by and extend beyond disclosures"
            )
        batches = tuple(
            sorted(
                self.dart_query_batches,
                key=lambda item: (item.corporate_class, item.start_date, item.end_date),
            )
        )
        if not batches:
            raise SourceLockError("Corpus source lock requires DART query batches")
        for corporate_class in ("Y", "K"):
            class_batches = [
                batch for batch in batches if batch.corporate_class == corporate_class
            ]
            if not class_batches:
                raise SourceLockError("Corpus lacks a required DART corporate class")
            expected_start = self.disclosure_start
            for batch in class_batches:
                if batch.start_date != expected_start:
                    raise SourceLockError(
                        "Corpus DART query coverage has a gap or overlap"
                    )
                expected_start = batch.end_date + timedelta(days=1)
            if class_batches[-1].end_date != self.disclosure_end:
                raise SourceLockError("Corpus DART query coverage ends early")

        page_identities = [
            page.raw.identity for batch in batches for page in batch.pages
        ]
        if len(set(page_identities)) != len(page_identities):
            raise SourceLockError("Corpus reuses a DART page identity across queries")
        documents = tuple(sorted(self.dart_documents, key=lambda item: item.rcept_no))
        if not documents or len({item.rcept_no for item in documents}) != len(documents):
            raise SourceLockError("Corpus DART document receipts must be non-empty and unique")
        if any(
            not self.disclosure_start
            <= date.fromisoformat(
                f"{document.rcept_no[:4]}-{document.rcept_no[4:6]}-{document.rcept_no[6:8]}"
            )
            <= self.disclosure_end
            for document in documents
        ):
            raise SourceLockError("Corpus document receipt lies outside disclosure bounds")

        snapshots = tuple(
            sorted(
                self.fsc_snapshots,
                key=lambda item: (
                    item.trade_date,
                    item.market,
                    item.source_schema_version,
                ),
            )
        )
        if not snapshots:
            raise SourceLockError("Corpus source lock requires FSC snapshots")
        if min(item.trade_date for item in snapshots) != self.market_start:
            raise SourceLockError("Corpus FSC snapshots do not start at market_start")
        if max(item.trade_date for item in snapshots) != self.market_end:
            raise SourceLockError("Corpus FSC snapshots do not end at market_end")
        # Reuse the already hardened single-query validation for every batch. It
        # checks exact two-market coverage, weekday continuity, pages, and schema.
        for batch in batches:
            SourceLockV1(
                pilot_start=batch.start_date,
                pilot_end=batch.end_date,
                dart_query_fingerprint=batch.pages[0].query_fingerprint,
                dart_disclosure_pages=batch.pages,
                dart_documents=documents,
                fsc_snapshots=snapshots,
            )
        object.__setattr__(self, "dart_query_batches", batches)
        object.__setattr__(self, "dart_documents", documents)
        object.__setattr__(self, "fsc_snapshots", snapshots)

    @property
    def lock_id(self) -> str:
        return hashlib.sha256(self.canonical_bytes(include_lock_id=False)).hexdigest()

    def to_mapping(self, *, include_lock_id: bool = True) -> dict[str, object]:
        mapping: dict[str, object] = {
            "schema_version": self.schema_version,
            "lock_kind": "corpus-source-lock-v1",
            "corpus_plan_id": self.corpus_plan_id,
            "disclosure_start": self.disclosure_start.isoformat(),
            "disclosure_end": self.disclosure_end.isoformat(),
            "market_start": self.market_start.isoformat(),
            "market_end": self.market_end.isoformat(),
            "dart_query_batches": [
                {
                    "start_date": batch.start_date.isoformat(),
                    "end_date": batch.end_date.isoformat(),
                    "corporate_class": batch.corporate_class,
                    "query_fingerprint": batch.query_fingerprint,
                    "pages": [_page_mapping(page) for page in batch.pages],
                }
                for batch in self.dart_query_batches
            ],
            "dart_documents": [
                _document_mapping(document) for document in self.dart_documents
            ],
            "fsc_snapshots": [
                _fsc_mapping(snapshot) for snapshot in self.fsc_snapshots
            ],
        }
        if include_lock_id:
            mapping["lock_id"] = self.lock_id
        return mapping

    def canonical_bytes(self, *, include_lock_id: bool = True) -> bytes:
        return (
            json.dumps(
                self.to_mapping(include_lock_id=include_lock_id),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")

    @classmethod
    def from_bytes(cls, content: bytes) -> CorpusSourceLockV1:
        try:
            value = json.loads(
                content.decode("utf-8"),
                object_pairs_hook=_unique_object,
                parse_float=_reject_float,
                parse_constant=_reject_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise SourceLockError("Corpus source lock is not strict UTF-8 JSON") from error
        if not isinstance(value, dict):
            raise SourceLockError("Corpus source lock must be a JSON object")
        return cls.from_mapping(value)

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> CorpusSourceLockV1:
        expected = {
            "schema_version",
            "lock_kind",
            "corpus_plan_id",
            "disclosure_start",
            "disclosure_end",
            "market_start",
            "market_end",
            "dart_query_batches",
            "dart_documents",
            "fsc_snapshots",
            "lock_id",
        }
        if set(value) != expected or value.get("lock_kind") != "corpus-source-lock-v1":
            raise SourceLockError("Corpus source-lock fields do not match schema v1")
        if value["schema_version"] != CORPUS_SOURCE_LOCK_SCHEMA_VERSION:
            raise SourceLockError("Unsupported corpus source-lock schema version")
        try:
            dates = {
                name: date.fromisoformat(_require_string(value[name]))
                for name in (
                    "disclosure_start",
                    "disclosure_end",
                    "market_start",
                    "market_end",
                )
            }
        except ValueError as error:
            raise SourceLockError("Corpus lock dates must be ISO dates") from error
        batches = tuple(
            _query_batch_from_mapping(item)
            for item in _require_list(value["dart_query_batches"], "dart_query_batches")
        )
        lock = cls(
            corpus_plan_id=_require_string(value["corpus_plan_id"]),
            disclosure_start=dates["disclosure_start"],
            disclosure_end=dates["disclosure_end"],
            market_start=dates["market_start"],
            market_end=dates["market_end"],
            dart_query_batches=batches,
            dart_documents=tuple(
                _document_from_mapping(item)
                for item in _require_list(value["dart_documents"], "dart_documents")
            ),
            fsc_snapshots=tuple(
                _fsc_from_mapping(item)
                for item in _require_list(value["fsc_snapshots"], "fsc_snapshots")
            ),
        )
        if _require_string(value["lock_id"]) != lock.lock_id:
            raise SourceLockError("Corpus source lock ID does not match its contents")
        return lock


ExactSourceLock = SourceLockV1 | CorpusSourceLockV1


def artifact_ref_to_mapping(reference: ArtifactRef) -> dict[str, str]:
    """Serialize one exact artifact reference for another strict local contract."""

    return _artifact_mapping(reference)


def artifact_ref_from_mapping(value: object) -> ArtifactRef:
    """Parse one exact artifact reference without weakening source-lock checks."""

    return _artifact_from_mapping(value)


def dart_query_batch_to_mapping(batch: DartQueryBatchLock) -> dict[str, object]:
    """Serialize one completed corpus query batch."""

    return {
        "start_date": batch.start_date.isoformat(),
        "end_date": batch.end_date.isoformat(),
        "corporate_class": batch.corporate_class,
        "query_fingerprint": batch.query_fingerprint,
        "pages": [_page_mapping(page) for page in batch.pages],
    }


def dart_query_batch_from_mapping(value: object) -> DartQueryBatchLock:
    """Parse one completed corpus query batch."""

    return _query_batch_from_mapping(value)


def dart_document_to_mapping(document: DartDocumentLock) -> dict[str, object]:
    """Serialize one completed normalized DART document."""

    return _document_mapping(document)


def dart_document_from_mapping(value: object) -> DartDocumentLock:
    """Parse one completed normalized DART document."""

    return _document_from_mapping(value)


def fsc_snapshot_to_mapping(snapshot: FscSnapshotLock) -> dict[str, object]:
    """Serialize one completed market/date snapshot."""

    return _fsc_mapping(snapshot)


def fsc_snapshot_from_mapping(value: object) -> FscSnapshotLock:
    """Parse one completed market/date snapshot."""

    return _fsc_from_mapping(value)


def parse_exact_source_lock(content: bytes) -> ExactSourceLock:
    """Parse either the original single-query lock or the corpus wrapper."""

    try:
        value = json.loads(
            content.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_float=_reject_float,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SourceLockError("Source lock is not strict UTF-8 JSON") from error
    if not isinstance(value, dict):
        raise SourceLockError("Source lock must be a JSON object")
    if value.get("lock_kind") == "corpus-source-lock-v1":
        return CorpusSourceLockV1.from_mapping(value)
    return SourceLockV1.from_mapping(value)


def _artifact_mapping(reference: ArtifactRef) -> dict[str, str]:
    return {
        "zone": reference.zone,
        "provider": reference.provider,
        "collection": reference.collection,
        "identity": reference.identity,
        "artifact_sha256": reference.artifact_sha256,
        "manifest_sha256": reference.manifest_sha256,
    }


def _page_mapping(page: DartDisclosurePageLock) -> dict[str, object]:
    return {
        "page_number": page.page_number,
        "total_pages": page.total_pages,
        "query_fingerprint": page.query_fingerprint,
        "raw": _artifact_mapping(page.raw),
        "normalized": _artifact_mapping(page.normalized),
    }


def _document_mapping(document: DartDocumentLock) -> dict[str, object]:
    return {
        "rcept_no": document.rcept_no,
        "raw": _artifact_mapping(document.raw),
        "entries": _artifact_mapping(document.entries),
        "blocks": _artifact_mapping(document.blocks),
    }


def _fsc_mapping(snapshot: FscSnapshotLock) -> dict[str, object]:
    return {
        "trade_date": snapshot.trade_date.isoformat(),
        "market": snapshot.market,
        "row_count": snapshot.row_count,
        "source_schema_version": snapshot.source_schema_version,
        "price_basis": snapshot.price_basis,
        "raw_pages": [_artifact_mapping(item) for item in snapshot.raw_pages],
        "market_bars": _artifact_mapping(snapshot.market_bars),
        "instrument_observations": _artifact_mapping(snapshot.instrument_observations),
    }


def _query_batch_from_mapping(value: object) -> DartQueryBatchLock:
    mapping = _require_mapping(value, "DART corpus query batch")
    expected = {
        "start_date",
        "end_date",
        "corporate_class",
        "query_fingerprint",
        "pages",
    }
    if set(mapping) != expected:
        raise SourceLockError("DART corpus query fields do not match schema v1")
    try:
        start_date = date.fromisoformat(_require_string(mapping["start_date"]))
        end_date = date.fromisoformat(_require_string(mapping["end_date"]))
    except ValueError as error:
        raise SourceLockError("DART corpus query dates must be ISO dates") from error
    return DartQueryBatchLock(
        start_date=start_date,
        end_date=end_date,
        corporate_class=_require_string(mapping["corporate_class"]),
        query_fingerprint=_require_string(mapping["query_fingerprint"]),
        pages=tuple(
            _page_from_mapping(item)
            for item in _require_list(mapping["pages"], "pages")
        ),
    )


def _artifact_from_mapping(value: object) -> ArtifactRef:
    mapping = _require_mapping(value, "artifact reference")
    expected = {
        "zone",
        "provider",
        "collection",
        "identity",
        "artifact_sha256",
        "manifest_sha256",
    }
    if set(mapping) != expected:
        raise SourceLockError("Artifact reference fields do not match its contract")
    try:
        return ArtifactRef(
            zone=_require_string(mapping["zone"]),
            provider=_require_string(mapping["provider"]),
            collection=_require_string(mapping["collection"]),
            identity=_require_string(mapping["identity"]),
            artifact_sha256=_require_string(mapping["artifact_sha256"]),
            manifest_sha256=_require_string(mapping["manifest_sha256"]),
        )
    except ArtifactContractError as error:
        raise SourceLockError("Invalid exact artifact reference") from error


def _page_from_mapping(value: object) -> DartDisclosurePageLock:
    mapping = _require_mapping(value, "DART disclosure page")
    expected = {"page_number", "total_pages", "query_fingerprint", "raw", "normalized"}
    if set(mapping) != expected:
        raise SourceLockError("DART disclosure-page fields do not match schema v1")
    return DartDisclosurePageLock(
        page_number=_require_int(mapping["page_number"]),
        total_pages=_require_int(mapping["total_pages"]),
        query_fingerprint=_require_string(mapping["query_fingerprint"]),
        raw=_artifact_from_mapping(mapping["raw"]),
        normalized=_artifact_from_mapping(mapping["normalized"]),
    )


def _document_from_mapping(value: object) -> DartDocumentLock:
    mapping = _require_mapping(value, "DART document")
    expected = {"rcept_no", "raw", "entries", "blocks"}
    if set(mapping) != expected:
        raise SourceLockError("DART document fields do not match schema v1")
    return DartDocumentLock(
        rcept_no=_require_string(mapping["rcept_no"]),
        raw=_artifact_from_mapping(mapping["raw"]),
        entries=_artifact_from_mapping(mapping["entries"]),
        blocks=_artifact_from_mapping(mapping["blocks"]),
    )


def _fsc_from_mapping(value: object) -> FscSnapshotLock:
    mapping = _require_mapping(value, "FSC snapshot")
    expected = {
        "trade_date",
        "market",
        "row_count",
        "source_schema_version",
        "price_basis",
        "raw_pages",
        "market_bars",
        "instrument_observations",
    }
    if set(mapping) != expected:
        raise SourceLockError("FSC snapshot fields do not match schema v1")
    try:
        trade_date = date.fromisoformat(_require_string(mapping["trade_date"]))
    except ValueError as error:
        raise SourceLockError("FSC trade_date must be an ISO calendar date") from error
    raw_pages = _require_list(mapping["raw_pages"], "raw_pages")
    return FscSnapshotLock(
        trade_date=trade_date,
        market=_require_string(mapping["market"]),
        row_count=_require_int(mapping["row_count"]),
        source_schema_version=_require_string(mapping["source_schema_version"]),
        price_basis=_require_string(mapping["price_basis"]),
        raw_pages=tuple(_artifact_from_mapping(item) for item in raw_pages),
        market_bars=_artifact_from_mapping(mapping["market_bars"]),
        instrument_observations=_artifact_from_mapping(
            mapping["instrument_observations"]
        ),
    )


def _require_mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise SourceLockError(f"{name} must be a JSON object")
    return value


def _require_list(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        raise SourceLockError(f"{name} must be a JSON array")
    return value


def _require_string(value: object) -> str:
    if not isinstance(value, str):
        raise SourceLockError("Expected a JSON string")
    return value


def _require_int(value: object) -> int:
    if type(value) is not int:
        raise SourceLockError("Expected a JSON integer")
    return value


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise SourceLockError(f"Duplicate JSON key in source lock: {key}")
        result[key] = value
    return result


def _reject_float(value: str) -> NoReturn:
    raise SourceLockError(f"Floating-point value is forbidden in source lock: {value}")


def _reject_constant(value: str) -> NoReturn:
    raise SourceLockError(f"Non-finite JSON value is forbidden in source lock: {value}")
