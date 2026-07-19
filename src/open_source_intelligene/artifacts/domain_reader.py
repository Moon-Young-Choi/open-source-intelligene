"""Strict restoration and cross-artifact validation for one exact source lock."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Mapping

from ..document import BlockKind, DocumentBlock, DocumentBundleRef, DocumentEntry
from ..ingestion.dart import (
    DART_DISCLOSURE_INDEX_ROW_SCHEMA_VERSION,
    DART_DOCUMENT_ROW_SCHEMA_VERSION,
    DART_QUERY_FINGERPRINT_VERSION,
)
from ..ingestion.models import DisclosureRecord, InstrumentSnapshot, MarketBar
from .contracts import ArtifactContractError, ArtifactRef, VerifiedArtifact
from .reader import PersistedArtifactReader
from .source_lock import (
    CorpusSourceLockV1,
    DartDisclosurePageLock,
    DartDocumentLock,
    FscSnapshotLock,
    SourceLockV1,
)


class ArtifactDomainContractError(ArtifactContractError):
    """Verified files disagree with their source-specific row/linkage contract."""


@dataclass(frozen=True, slots=True)
class VerifiedDisclosurePage:
    lock: DartDisclosurePageLock
    raw: VerifiedArtifact
    normalized: VerifiedArtifact
    records: tuple[DisclosureRecord, ...]


@dataclass(frozen=True, slots=True)
class VerifiedDocumentBundle:
    lock: DartDocumentLock
    raw: VerifiedArtifact
    entries_artifact: VerifiedArtifact
    blocks_artifact: VerifiedArtifact
    reference: DocumentBundleRef
    entries: tuple[DocumentEntry, ...]
    blocks: tuple[DocumentBlock, ...]


@dataclass(frozen=True, slots=True)
class VerifiedFscSnapshot:
    lock: FscSnapshotLock
    raw_pages: tuple[VerifiedArtifact, ...]
    market_bars_artifact: VerifiedArtifact
    instrument_observations_artifact: VerifiedArtifact
    bars: tuple[MarketBar, ...]
    instruments: tuple[InstrumentSnapshot, ...]


@dataclass(frozen=True, slots=True)
class LockedSourceBundle:
    source_lock: SourceLockV1
    disclosure_pages: tuple[VerifiedDisclosurePage, ...]
    documents: tuple[VerifiedDocumentBundle, ...]
    fsc_snapshots: tuple[VerifiedFscSnapshot, ...]

    @property
    def disclosures(self) -> tuple[DisclosureRecord, ...]:
        return tuple(record for page in self.disclosure_pages for record in page.records)


@dataclass(frozen=True, slots=True)
class LockedCorpusBundle:
    """Strictly restored multi-query corpus using one shared FSC calendar."""

    source_lock: CorpusSourceLockV1
    disclosure_pages: tuple[VerifiedDisclosurePage, ...]
    documents: tuple[VerifiedDocumentBundle, ...]
    fsc_snapshots: tuple[VerifiedFscSnapshot, ...]

    @property
    def disclosures(self) -> tuple[DisclosureRecord, ...]:
        return tuple(record for page in self.disclosure_pages for record in page.records)


class LockedArtifactLoader:
    """Restore only artifacts named by one validated source lock."""

    def __init__(self, reader: PersistedArtifactReader) -> None:
        self._reader = reader

    def load(self, source_lock: SourceLockV1) -> LockedSourceBundle:
        disclosure_pages = tuple(
            self._load_disclosure_page(page) for page in source_lock.dart_disclosure_pages
        )
        documents = tuple(
            self._load_document(document) for document in source_lock.dart_documents
        )
        fsc_snapshots = tuple(
            self._load_fsc_snapshot(snapshot) for snapshot in source_lock.fsc_snapshots
        )
        self._validate_disclosure_uniqueness(disclosure_pages)
        return LockedSourceBundle(
            source_lock=source_lock,
            disclosure_pages=disclosure_pages,
            documents=documents,
            fsc_snapshots=fsc_snapshots,
        )

    def load_corpus(self, source_lock: CorpusSourceLockV1) -> LockedCorpusBundle:
        """Restore every artifact in a corpus lock without scanning the data root."""

        if not isinstance(source_lock, CorpusSourceLockV1):
            raise ArtifactDomainContractError("load_corpus requires CorpusSourceLockV1")
        pages = tuple(
            self._load_disclosure_page(page)
            for batch in source_lock.dart_query_batches
            for page in batch.pages
        )
        documents = tuple(
            self._load_document(document) for document in source_lock.dart_documents
        )
        snapshots = tuple(
            self._load_fsc_snapshot(snapshot) for snapshot in source_lock.fsc_snapshots
        )
        self._validate_disclosure_uniqueness(pages)
        receipts = {record.rcept_no for page in pages for record in page.records}
        unknown_documents = {
            document.lock.rcept_no for document in documents
        } - receipts
        if unknown_documents:
            raise ArtifactDomainContractError(
                "Corpus contains a document absent from every locked disclosure query"
            )
        return LockedCorpusBundle(
            source_lock=source_lock,
            disclosure_pages=pages,
            documents=documents,
            fsc_snapshots=snapshots,
        )

    def verify_disclosure_page(
        self, lock: DartDisclosurePageLock
    ) -> VerifiedDisclosurePage:
        """Verify one ledger unit before a resumable collection skips it."""

        return self._load_disclosure_page(lock)

    def verify_document(self, lock: DartDocumentLock) -> VerifiedDocumentBundle:
        """Verify one ledger document before a resumable collection skips it."""

        return self._load_document(lock)

    def verify_fsc_snapshot(self, lock: FscSnapshotLock) -> VerifiedFscSnapshot:
        """Verify one ledger market/date unit before a resumable collection skips it."""

        return self._load_fsc_snapshot(lock)

    def verify_artifact_ref(self, reference: ArtifactRef) -> VerifiedArtifact:
        """Verify a standalone exact reference retained as failure evidence."""

        return self._reader.resolve(reference)

    def _load_disclosure_page(
        self, lock: DartDisclosurePageLock
    ) -> VerifiedDisclosurePage:
        raw = self._reader.resolve(lock.raw)
        normalized = self._reader.resolve(lock.normalized)
        raw_metadata = _metadata(raw)
        normalized_metadata = _metadata(normalized)
        for metadata in (raw_metadata, normalized_metadata):
            _reject_sensitive_metadata(metadata)
            _require_metadata_value(
                metadata,
                "row_schema_version",
                DART_DISCLOSURE_INDEX_ROW_SCHEMA_VERSION,
            )
            _require_metadata_value(
                metadata,
                "query_fingerprint_version",
                DART_QUERY_FINGERPRINT_VERSION,
            )
            _require_metadata_value(
                metadata, "query_fingerprint", lock.query_fingerprint
            )
            _require_metadata_value(metadata, "page_number", lock.page_number)
            _require_metadata_value(metadata, "total_pages", lock.total_pages)
            _require_metadata_value(metadata, "raw_sha256", lock.raw.artifact_sha256)
        if raw_metadata.get("query_parameters") != normalized_metadata.get(
            "query_parameters"
        ):
            raise ArtifactDomainContractError(
                "DART disclosure raw/bronze query parameters differ"
            )

        rows = self._reader.read_json_lines(normalized)
        records = tuple(_disclosure_record(row) for row in rows)
        record_count = normalized_metadata.get("record_count")
        if record_count is not None and record_count != len(records):
            raise ArtifactDomainContractError(
                "DART disclosure record_count does not match JSONL rows"
            )
        return VerifiedDisclosurePage(
            lock=lock,
            raw=raw,
            normalized=normalized,
            records=records,
        )

    def _load_document(self, lock: DartDocumentLock) -> VerifiedDocumentBundle:
        raw = self._reader.resolve(lock.raw)
        entries_artifact = self._reader.resolve(lock.entries)
        blocks_artifact = self._reader.resolve(lock.blocks)
        raw_metadata = _metadata(raw)
        entries_metadata = _metadata(entries_artifact)
        blocks_metadata = _metadata(blocks_artifact)
        for metadata in (raw_metadata, entries_metadata, blocks_metadata):
            _reject_sensitive_metadata(metadata)
            _require_metadata_value(
                metadata, "row_schema_version", DART_DOCUMENT_ROW_SCHEMA_VERSION
            )
            _require_metadata_value(
                metadata,
                "query_fingerprint_version",
                DART_QUERY_FINGERPRINT_VERSION,
            )
            _require_metadata_value(metadata, "raw_sha256", lock.raw.artifact_sha256)
        for metadata in (entries_metadata, blocks_metadata):
            _require_metadata_value(metadata, "rcept_no", lock.rcept_no)
        if entries_metadata.get("query_fingerprint") != raw_metadata.get(
            "query_fingerprint"
        ) or blocks_metadata.get("query_fingerprint") != raw_metadata.get(
            "query_fingerprint"
        ):
            raise ArtifactDomainContractError(
                "DART document raw/silver query fingerprints differ"
            )
        if blocks_metadata.get("entries_artifact_sha256") != lock.entries.artifact_sha256:
            raise ArtifactDomainContractError(
                "DART block manifest does not link the locked entry artifact"
            )

        normalizer_version = _require_string(
            entries_metadata.get("normalizer_version"), "normalizer_version"
        )
        if blocks_metadata.get("normalizer_version") != normalizer_version:
            raise ArtifactDomainContractError(
                "DART entry/block normalizer versions differ"
            )
        entry_rows = self._reader.read_json_lines(entries_artifact)
        block_rows = self._reader.read_json_lines(blocks_artifact)
        entries = tuple(
            _document_entry(row, lock, normalizer_version) for row in entry_rows
        )
        blocks = tuple(
            _document_block(row, lock, normalizer_version) for row in block_rows
        )
        _validate_document_structure(entries, blocks, raw_metadata)
        _require_metadata_value(entries_metadata, "entry_count", len(entries))
        _require_metadata_value(blocks_metadata, "entry_count", len(entries))
        _require_metadata_value(entries_metadata, "block_count", len(blocks))
        _require_metadata_value(blocks_metadata, "block_count", len(blocks))

        reference = DocumentBundleRef(
            rcept_no=lock.rcept_no,
            archive_sha256=lock.raw.artifact_sha256,
            normalizer_version=normalizer_version,
            entries_artifact_sha256=lock.entries.artifact_sha256,
            blocks_artifact_sha256=lock.blocks.artifact_sha256,
        )
        return VerifiedDocumentBundle(
            lock=lock,
            raw=raw,
            entries_artifact=entries_artifact,
            blocks_artifact=blocks_artifact,
            reference=reference,
            entries=entries,
            blocks=blocks,
        )

    def _load_fsc_snapshot(self, lock: FscSnapshotLock) -> VerifiedFscSnapshot:
        raw_pages = tuple(self._reader.resolve(reference) for reference in lock.raw_pages)
        bars_artifact = self._reader.resolve(lock.market_bars)
        instruments_artifact = self._reader.resolve(lock.instrument_observations)
        raw_hashes = [reference.artifact_sha256 for reference in lock.raw_pages]

        for page_number, raw_page in enumerate(raw_pages, start=1):
            metadata = _metadata(raw_page)
            _reject_sensitive_metadata(metadata)
            _validate_fsc_common_metadata(metadata, lock)
            _require_metadata_value(metadata, "page_number", page_number)
            _require_metadata_value(metadata, "total_count", lock.row_count)

        bars_metadata = _metadata(bars_artifact)
        instruments_metadata = _metadata(instruments_artifact)
        for metadata in (bars_metadata, instruments_metadata):
            _reject_sensitive_metadata(metadata)
            _validate_fsc_common_metadata(metadata, lock)
            _require_metadata_value(metadata, "page_count", len(raw_pages))
            _require_metadata_value(metadata, "total_count", lock.row_count)
            _require_metadata_value(metadata, "raw_page_sha256s", raw_hashes)
        if bars_metadata != instruments_metadata:
            raise ArtifactDomainContractError(
                "FSC bar/instrument companion metadata must be identical"
            )

        bars = tuple(_market_bar(row) for row in self._reader.read_json_lines(bars_artifact))
        instruments = tuple(
            _instrument(row)
            for row in self._reader.read_json_lines(instruments_artifact)
        )
        if len(bars) != lock.row_count or len(instruments) != lock.row_count:
            raise ArtifactDomainContractError("FSC row_count differs from bronze JSONL")
        _validate_fsc_row_pairs(lock, bars, instruments)
        return VerifiedFscSnapshot(
            lock=lock,
            raw_pages=raw_pages,
            market_bars_artifact=bars_artifact,
            instrument_observations_artifact=instruments_artifact,
            bars=bars,
            instruments=instruments,
        )

    @staticmethod
    def _validate_disclosure_uniqueness(
        pages: tuple[VerifiedDisclosurePage, ...],
    ) -> None:
        by_receipt: dict[str, DisclosureRecord] = {}
        for page in pages:
            for record in page.records:
                previous = by_receipt.get(record.rcept_no)
                if previous is not None:
                    if previous != record:
                        raise ArtifactDomainContractError(
                            "DART receipt has conflicting index rows across pages"
                        )
                    raise ArtifactDomainContractError(
                        "DART receipt is duplicated across locked index pages"
                    )
                by_receipt[record.rcept_no] = record


def _metadata(artifact: VerifiedArtifact) -> Mapping[str, object]:
    metadata = artifact.manifest.metadata
    if not isinstance(metadata, Mapping):
        raise ArtifactDomainContractError("Artifact metadata must be a JSON object")
    return metadata


def _reject_sensitive_metadata(value: object) -> None:
    sensitive = {"crtfc_key", "servicekey", "api_key", "auth_key", "authorization"}
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if str(key).casefold() in sensitive:
                raise ArtifactDomainContractError(
                    "Credential-bearing metadata key is forbidden"
                )
            _reject_sensitive_metadata(nested)
    elif isinstance(value, list | tuple):
        for nested in value:
            _reject_sensitive_metadata(nested)


def _require_metadata_value(
    metadata: Mapping[str, object], key: str, expected: object
) -> None:
    if metadata.get(key) != expected:
        raise ArtifactDomainContractError(f"Manifest metadata {key} differs from lock")


def _validate_fsc_common_metadata(
    metadata: Mapping[str, object], lock: FscSnapshotLock
) -> None:
    _require_metadata_value(metadata, "market", lock.market)
    _require_metadata_value(metadata, "as_of_date", lock.trade_date.isoformat())
    _require_metadata_value(
        metadata, "source_schema_version", lock.source_schema_version
    )
    _require_metadata_value(metadata, "price_basis", lock.price_basis)


def _disclosure_record(row: Mapping[str, object]) -> DisclosureRecord:
    expected = {
        "row_schema_version",
        "rcept_no",
        "receipt_date",
        "corp_code",
        "corp_name",
        "stock_code",
        "report_name",
        "corporate_class",
        "filer_name",
        "remarks",
    }
    _require_fields(row, expected, "DART disclosure row")
    if row["row_schema_version"] != DART_DISCLOSURE_INDEX_ROW_SCHEMA_VERSION:
        raise ArtifactDomainContractError("Unsupported DART disclosure row schema")
    try:
        return DisclosureRecord(
            rcept_no=_require_string(row["rcept_no"], "rcept_no"),
            receipt_date=_date_value(row["receipt_date"], "receipt_date"),
            corp_code=_require_string(row["corp_code"], "corp_code"),
            corp_name=_require_string(row["corp_name"], "corp_name"),
            stock_code=_optional_string(row["stock_code"], "stock_code"),
            report_name=_require_string(row["report_name"], "report_name"),
            corporate_class=_optional_string(
                row["corporate_class"], "corporate_class"
            ),
            filer_name=_optional_string(row["filer_name"], "filer_name"),
            remarks=_optional_string(row["remarks"], "remarks"),
        )
    except ValueError as error:
        raise ArtifactDomainContractError("Invalid DART disclosure row") from error


_DOCUMENT_WRAPPER_FIELDS = {
    "rcept_no",
    "row_schema_version",
    "archive_sha256",
    "normalizer_version",
}


def _document_entry(
    row: Mapping[str, object],
    lock: DartDocumentLock,
    normalizer_version: str,
) -> DocumentEntry:
    expected = _DOCUMENT_WRAPPER_FIELDS | {
        "name",
        "entry_index",
        "sha256",
        "byte_count",
        "parsed_as_text",
        "markup_kind",
        "declared_encoding",
        "detected_encoding",
        "parser",
        "parse_status",
        "parse_error",
    }
    _validate_document_wrapper(row, expected, lock, normalizer_version)
    entry = DocumentEntry(
        name=_require_string(row["name"], "name"),
        entry_index=_integer(row["entry_index"], "entry_index"),
        sha256=_require_string(row["sha256"], "sha256"),
        byte_count=_integer(row["byte_count"], "byte_count"),
        parsed_as_text=_boolean(row["parsed_as_text"], "parsed_as_text"),
        markup_kind=_require_string(row["markup_kind"], "markup_kind"),
        declared_encoding=_optional_string(
            row["declared_encoding"], "declared_encoding"
        ),
        detected_encoding=_optional_string(
            row["detected_encoding"], "detected_encoding"
        ),
        parser=_optional_string(row["parser"], "parser"),
        parse_status=_require_string(row["parse_status"], "parse_status"),
        parse_error=_optional_string(row["parse_error"], "parse_error"),
    )
    _require_sha256(entry.sha256, "document entry sha256")
    if entry.entry_index < 0 or entry.byte_count < 0:
        raise ArtifactDomainContractError(
            "DART document entry index/byte_count cannot be negative"
        )
    return entry


def _document_block(
    row: Mapping[str, object],
    lock: DartDocumentLock,
    normalizer_version: str,
) -> DocumentBlock:
    expected = _DOCUMENT_WRAPPER_FIELDS | {
        "source_entry",
        "entry_index",
        "block_index",
        "kind",
        "text",
        "dom_path",
        "path_namespace",
        "table_id",
        "parent_table_id",
        "row_index",
        "column_index",
        "rowspan",
        "colspan",
        "cell_tag",
    }
    _validate_document_wrapper(row, expected, lock, normalizer_version)
    try:
        return DocumentBlock(
            source_entry=_require_string(row["source_entry"], "source_entry"),
            entry_index=_integer(row["entry_index"], "entry_index"),
            block_index=_integer(row["block_index"], "block_index"),
            kind=BlockKind(_require_string(row["kind"], "kind")),
            text=_require_string(row["text"], "text", allow_empty=True),
            dom_path=_require_string(row["dom_path"], "dom_path"),
            path_namespace=_require_string(row["path_namespace"], "path_namespace"),
            table_id=_optional_string(row["table_id"], "table_id"),
            parent_table_id=_optional_string(
                row["parent_table_id"], "parent_table_id"
            ),
            row_index=_optional_integer(row["row_index"], "row_index"),
            column_index=_optional_integer(row["column_index"], "column_index"),
            rowspan=_optional_integer(row["rowspan"], "rowspan"),
            colspan=_optional_integer(row["colspan"], "colspan"),
            cell_tag=_optional_string(row["cell_tag"], "cell_tag"),
        )
    except ValueError as error:
        raise ArtifactDomainContractError("Invalid DART document block") from error


def _validate_document_wrapper(
    row: Mapping[str, object],
    expected: set[str],
    lock: DartDocumentLock,
    normalizer_version: str,
) -> None:
    _require_fields(row, expected, "DART document row")
    if row["rcept_no"] != lock.rcept_no:
        raise ArtifactDomainContractError("DART document row receipt differs from lock")
    if row["row_schema_version"] != DART_DOCUMENT_ROW_SCHEMA_VERSION:
        raise ArtifactDomainContractError("Unsupported DART document row schema")
    if row["archive_sha256"] != lock.raw.artifact_sha256:
        raise ArtifactDomainContractError("DART document row raw hash differs from lock")
    if row["normalizer_version"] != normalizer_version:
        raise ArtifactDomainContractError(
            "DART document row normalizer differs from its manifest"
        )


def _validate_document_structure(
    entries: tuple[DocumentEntry, ...],
    blocks: tuple[DocumentBlock, ...],
    raw_metadata: Mapping[str, object],
) -> None:
    if tuple(entry.entry_index for entry in entries) != tuple(range(len(entries))):
        raise ArtifactDomainContractError("DART document entry indexes are not contiguous")
    names = tuple(entry.name for entry in entries)
    if len(set(names)) != len(names):
        raise ArtifactDomainContractError("DART document contains duplicate member names")
    member_names = raw_metadata.get("member_names")
    if member_names is not None and member_names != list(names):
        raise ArtifactDomainContractError(
            "DART raw member inventory differs from normalized entries"
        )
    entry_by_index = {entry.entry_index: entry for entry in entries}
    previous_key: tuple[int, int] | None = None
    seen_keys: set[tuple[int, int]] = set()
    for block in blocks:
        key = (block.entry_index, block.block_index)
        if key in seen_keys or (previous_key is not None and key <= previous_key):
            raise ArtifactDomainContractError(
                "DART document block indexes are duplicated or unordered"
            )
        entry = entry_by_index.get(block.entry_index)
        if entry is None or entry.name != block.source_entry:
            raise ArtifactDomainContractError(
                "DART document block does not link to its source entry"
            )
        seen_keys.add(key)
        previous_key = key
    if tuple(block.block_index for block in blocks) != tuple(range(len(blocks))):
        raise ArtifactDomainContractError("DART document block indexes are not contiguous")


def _market_bar(row: Mapping[str, object]) -> MarketBar:
    expected = {
        "trade_date",
        "market",
        "ticker",
        "name",
        "open_price",
        "high_price",
        "low_price",
        "close_price",
        "volume",
        "turnover_krw",
        "market_cap_krw",
        "listed_shares",
    }
    _require_fields(row, expected, "FSC market-bar row")
    try:
        return MarketBar(
            trade_date=_date_value(row["trade_date"], "trade_date"),
            market=_require_string(row["market"], "market"),
            ticker=_require_string(row["ticker"], "ticker"),
            name=_require_string(row["name"], "name"),
            open_price=_optional_decimal(row["open_price"], "open_price"),
            high_price=_optional_decimal(row["high_price"], "high_price"),
            low_price=_optional_decimal(row["low_price"], "low_price"),
            close_price=_decimal(row["close_price"], "close_price"),
            volume=_optional_integer(row["volume"], "volume"),
            turnover_krw=_optional_decimal(row["turnover_krw"], "turnover_krw"),
            market_cap_krw=_optional_decimal(
                row["market_cap_krw"], "market_cap_krw"
            ),
            listed_shares=_optional_integer(row["listed_shares"], "listed_shares"),
        )
    except ValueError as error:
        raise ArtifactDomainContractError("Invalid FSC market-bar row") from error


def _instrument(row: Mapping[str, object]) -> InstrumentSnapshot:
    expected = {
        "as_of_date",
        "market",
        "isin",
        "ticker",
        "name",
        "listing_date",
        "security_group",
        "listed_shares",
    }
    _require_fields(row, expected, "FSC instrument row")
    try:
        return InstrumentSnapshot(
            as_of_date=_date_value(row["as_of_date"], "as_of_date"),
            market=_require_string(row["market"], "market"),
            isin=_require_string(row["isin"], "isin"),
            ticker=_require_string(row["ticker"], "ticker"),
            name=_require_string(row["name"], "name"),
            listing_date=_optional_date(row["listing_date"], "listing_date"),
            security_group=_optional_string(
                row["security_group"], "security_group"
            ),
            listed_shares=_optional_integer(row["listed_shares"], "listed_shares"),
        )
    except ValueError as error:
        raise ArtifactDomainContractError("Invalid FSC instrument row") from error


def _validate_fsc_row_pairs(
    lock: FscSnapshotLock,
    bars: tuple[MarketBar, ...],
    instruments: tuple[InstrumentSnapshot, ...],
) -> None:
    bars_by_key: dict[tuple[date, str, str], MarketBar] = {}
    for bar in bars:
        key = (bar.trade_date, bar.market, bar.ticker)
        if bar.trade_date != lock.trade_date or bar.market != lock.market:
            raise ArtifactDomainContractError("FSC market-bar date/market differs from lock")
        if key in bars_by_key:
            raise ArtifactDomainContractError("FSC snapshot has duplicate market-bar keys")
        bars_by_key[key] = bar
    instruments_by_key: dict[tuple[date, str, str], InstrumentSnapshot] = {}
    for instrument in instruments:
        key = (instrument.as_of_date, instrument.market, instrument.ticker)
        if instrument.as_of_date != lock.trade_date or instrument.market != lock.market:
            raise ArtifactDomainContractError("FSC instrument date/market differs from lock")
        if key in instruments_by_key:
            raise ArtifactDomainContractError("FSC snapshot has duplicate instrument keys")
        instruments_by_key[key] = instrument
    if set(bars_by_key) != set(instruments_by_key):
        raise ArtifactDomainContractError("FSC bar/instrument keyed sets differ")
    for key, bar in bars_by_key.items():
        instrument = instruments_by_key[key]
        if (
            bar.name != instrument.name
            or bar.listed_shares != instrument.listed_shares
        ):
            raise ArtifactDomainContractError(
                "FSC bar/instrument same-row identity fields differ"
            )


def _require_fields(row: Mapping[str, object], expected: set[str], name: str) -> None:
    if set(row) != expected:
        raise ArtifactDomainContractError(f"{name} fields differ from its schema")


def _require_sha256(value: str, name: str) -> None:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ArtifactDomainContractError(f"{name} must be a lowercase SHA-256")


def _require_string(value: object, name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value):
        raise ArtifactDomainContractError(f"{name} must be a string")
    return value


def _optional_string(value: object, name: str) -> str | None:
    if value is None:
        return None
    return _require_string(value, name, allow_empty=True)


def _integer(value: object, name: str) -> int:
    if type(value) is not int:
        raise ArtifactDomainContractError(f"{name} must be an integer")
    return value


def _optional_integer(value: object, name: str) -> int | None:
    if value is None:
        return None
    return _integer(value, name)


def _boolean(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise ArtifactDomainContractError(f"{name} must be a boolean")
    return value


def _decimal(value: object, name: str) -> Decimal:
    if not isinstance(value, str):
        raise ArtifactDomainContractError(f"{name} must be an exact decimal string")
    try:
        result = Decimal(value)
    except InvalidOperation as error:
        raise ArtifactDomainContractError(f"{name} is not a decimal") from error
    if not result.is_finite():
        raise ArtifactDomainContractError(f"{name} must be finite")
    return result


def _optional_decimal(value: object, name: str) -> Decimal | None:
    if value is None:
        return None
    return _decimal(value, name)


def _date_value(value: object, name: str) -> date:
    text = _require_string(value, name)
    try:
        return date.fromisoformat(text)
    except ValueError as error:
        raise ArtifactDomainContractError(f"{name} must be an ISO date") from error


def _optional_date(value: object, name: str) -> date | None:
    if value is None:
        return None
    return _date_value(value, name)
