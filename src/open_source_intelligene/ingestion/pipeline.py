"""Write source responses and their canonical companion rows as one ingestion step."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass

from ..document import DocumentBundleRef, NormalizedDocumentBundle

from .dart import (
    DART_CORP_CODE_ROW_SCHEMA_VERSION,
    DART_DISCLOSURE_INDEX_ROW_SCHEMA_VERSION,
    DART_DOCUMENT_ROW_SCHEMA_VERSION,
    DART_QUERY_FINGERPRINT_VERSION,
    CorpCodeSnapshot,
    DisclosurePage,
    DocumentArchive,
    canonical_dart_query_parameters,
    dart_query_fingerprint,
)
from .dart_lineage import (
    DART_CORRECTION_FAMILY_ROW_SCHEMA_VERSION,
    CorrectionFamilySnapshot,
)
from .fsc_stock_price import FscDailySnapshot
from .storage import SnapshotStore, StoredArtifact


@dataclass(frozen=True, slots=True)
class PersistedSnapshot:
    """The raw response and normalized rows emitted by a single source operation."""

    raw: StoredArtifact
    normalized: StoredArtifact | None


@dataclass(frozen=True, slots=True)
class PersistedNormalizedDocument:
    """Raw archive plus its member inventory and structure-preserving silver blocks."""

    raw: StoredArtifact
    entries: StoredArtifact
    blocks: StoredArtifact
    reference: DocumentBundleRef


@dataclass(frozen=True, slots=True)
class PersistedFscStockPriceSnapshot:
    """Every raw FSC page and its two canonical bronze companions."""

    raw_pages: tuple[StoredArtifact, ...]
    market_bars: StoredArtifact
    instrument_observations: StoredArtifact


class IngestionPipeline:
    """Persist data before any model-oriented preprocessing can mutate it."""

    def __init__(self, store: SnapshotStore) -> None:
        self._store = store

    def persist_corp_codes(self, snapshot: CorpCodeSnapshot) -> PersistedSnapshot:
        query_parameters = canonical_dart_query_parameters(snapshot.query_parameters)
        query_fingerprint = dart_query_fingerprint(query_parameters)
        if query_fingerprint != snapshot.query_fingerprint:
            raise ValueError("Corporation-code query fingerprint is inconsistent")
        raw_response_sha256 = hashlib.sha256(snapshot.archive).hexdigest()
        identity = (
            f"corp-codes-row-schema-v{DART_CORP_CODE_ROW_SCHEMA_VERSION}"
            f"-query-v{DART_QUERY_FINGERPRINT_VERSION}-{query_fingerprint[:16]}"
            f"-raw-{raw_response_sha256[:16]}"
        )
        common_metadata = {
            "row_schema_version": DART_CORP_CODE_ROW_SCHEMA_VERSION,
            "query_fingerprint_version": DART_QUERY_FINGERPRINT_VERSION,
            "query_parameters": query_parameters,
            "query_fingerprint": query_fingerprint,
            "raw_sha256": raw_response_sha256,
            "raw_response_sha256": raw_response_sha256,
            "record_count": len(snapshot.records),
        }
        raw = self._store.put_raw(
            provider="dart",
            collection="corp_codes",
            identity=identity,
            content=snapshot.archive,
            suffix=".zip",
            source_url=snapshot.source_url,
            fetched_at=snapshot.fetched_at,
            metadata=common_metadata,
        )
        normalized = self._store.put_json_lines(
            provider="dart",
            collection="corp_codes",
            identity=identity,
            rows=(
                {
                    "row_schema_version": DART_CORP_CODE_ROW_SCHEMA_VERSION,
                    **asdict(record),
                }
                for record in snapshot.records
            ),
            source_url=snapshot.source_url,
            fetched_at=snapshot.fetched_at,
            metadata=common_metadata,
        )
        return PersistedSnapshot(raw=raw, normalized=normalized)

    def persist_disclosure_page(self, page: DisclosurePage) -> PersistedSnapshot:
        query_parameters = canonical_dart_query_parameters(page.query_parameters)
        query_fingerprint = dart_query_fingerprint(query_parameters)
        if query_fingerprint != page.query_fingerprint:
            raise ValueError("Disclosure-index query fingerprint is inconsistent")
        start_date = query_parameters.get("bgn_de", "")
        end_date = query_parameters.get("end_de", "")
        query_page_number = query_parameters.get("page_no", "")
        if (
            len(start_date) != 8
            or not start_date.isdigit()
            or len(end_date) != 8
            or not end_date.isdigit()
        ):
            raise ValueError("Disclosure-index query requires canonical start and end dates")
        if query_page_number != str(page.page_number):
            raise ValueError("Disclosure-index page number differs from its query provenance")
        raw_response_sha256 = hashlib.sha256(page.raw_response).hexdigest()
        identity = (
            f"{start_date}-{end_date}-page-{page.page_number:04d}"
            f"-row-schema-v{DART_DISCLOSURE_INDEX_ROW_SCHEMA_VERSION}"
            f"-query-v{DART_QUERY_FINGERPRINT_VERSION}-{query_fingerprint[:16]}"
            f"-raw-{raw_response_sha256[:16]}"
        )
        common_metadata = {
            "row_schema_version": DART_DISCLOSURE_INDEX_ROW_SCHEMA_VERSION,
            "query_fingerprint_version": DART_QUERY_FINGERPRINT_VERSION,
            "query_parameters": query_parameters,
            "query_fingerprint": query_fingerprint,
            "raw_sha256": raw_response_sha256,
            "raw_response_sha256": raw_response_sha256,
            "page_number": page.page_number,
            "total_pages": page.total_pages,
            "record_count": len(page.records),
        }
        raw = self._store.put_raw(
            provider="dart",
            collection="disclosure_index",
            identity=identity,
            content=page.raw_response,
            suffix=".json",
            source_url=page.source_url,
            fetched_at=page.fetched_at,
            metadata=common_metadata,
        )
        normalized = self._store.put_json_lines(
            provider="dart",
            collection="disclosure_index",
            identity=identity,
            rows=(
                {
                    "row_schema_version": DART_DISCLOSURE_INDEX_ROW_SCHEMA_VERSION,
                    **asdict(record),
                }
                for record in page.records
            ),
            source_url=page.source_url,
            fetched_at=page.fetched_at,
            metadata=common_metadata,
        )
        return PersistedSnapshot(raw=raw, normalized=normalized)

    def persist_correction_family(
        self, snapshot: CorrectionFamilySnapshot
    ) -> PersistedSnapshot:
        """Persist official family-selector HTML and receipt-only normalized rows."""

        raw_sha256 = hashlib.sha256(snapshot.raw_response).hexdigest()
        identity = (
            f"{snapshot.requested_rcept_no}"
            f"-row-schema-v{DART_CORRECTION_FAMILY_ROW_SCHEMA_VERSION}"
            f"-raw-{raw_sha256[:16]}"
        )
        metadata = {
            "row_schema_version": DART_CORRECTION_FAMILY_ROW_SCHEMA_VERSION,
            "requested_rcept_no": snapshot.requested_rcept_no,
            "query_parameters": snapshot.query_parameters,
            "raw_sha256": raw_sha256,
            "family_receipt_count": len(snapshot.family_receipts),
            "derivation_policy_id": "official-dart-select-family-values/v1",
        }
        raw = self._store.put_raw(
            provider="dart",
            collection="correction_families",
            identity=identity,
            content=snapshot.raw_response,
            suffix=".html",
            source_url=snapshot.source_url,
            fetched_at=snapshot.fetched_at,
            metadata=metadata,
        )
        normalized = self._store.put_json_lines(
            provider="dart",
            collection="correction_families",
            identity=identity,
            rows=(
                {
                    "row_schema_version": DART_CORRECTION_FAMILY_ROW_SCHEMA_VERSION,
                    "requested_rcept_no": snapshot.requested_rcept_no,
                    "family_rcept_no": rcept_no,
                }
                for rcept_no in snapshot.family_receipts
            ),
            source_url=snapshot.source_url,
            fetched_at=snapshot.fetched_at,
            metadata=metadata,
        )
        return PersistedSnapshot(raw=raw, normalized=normalized)

    def persist_document(self, document: DocumentArchive) -> PersistedSnapshot:
        query_parameters = canonical_dart_query_parameters(document.query_parameters)
        query_fingerprint = dart_query_fingerprint(query_parameters)
        if query_fingerprint != document.query_fingerprint:
            raise ValueError("Document query fingerprint is inconsistent")
        if query_parameters.get("rcept_no") != document.rcept_no:
            raise ValueError("Document query provenance differs from its receipt number")
        raw_response_sha256 = hashlib.sha256(document.archive).hexdigest()
        identity = (
            f"{document.rcept_no}-row-schema-v{DART_DOCUMENT_ROW_SCHEMA_VERSION}"
            f"-query-v{DART_QUERY_FINGERPRINT_VERSION}-{query_fingerprint[:16]}"
            f"-raw-{raw_response_sha256[:16]}"
        )
        raw = self._store.put_raw(
            provider="dart",
            collection="documents",
            identity=identity,
            content=document.archive,
            suffix=".zip",
            source_url=document.source_url,
            fetched_at=document.fetched_at,
            metadata={
                "row_schema_version": DART_DOCUMENT_ROW_SCHEMA_VERSION,
                "query_fingerprint_version": DART_QUERY_FINGERPRINT_VERSION,
                "query_parameters": query_parameters,
                "query_fingerprint": query_fingerprint,
                "raw_sha256": raw_response_sha256,
                "raw_response_sha256": raw_response_sha256,
                "member_names": document.member_names,
            },
        )
        return PersistedSnapshot(raw=raw, normalized=None)

    def persist_normalized_document(
        self, document: DocumentArchive, bundle: NormalizedDocumentBundle
    ) -> PersistedNormalizedDocument:
        """Persist only a bundle that was normalized from this exact raw ZIP."""

        raw = self.persist_document(document).raw
        if bundle.rcept_no != document.rcept_no:
            raise ValueError("Normalized document receipt number does not match the raw archive")
        if bundle.archive_sha256 != raw.sha256:
            raise ValueError("Normalized document hash does not match the persisted raw archive")

        identity = (
            f"{document.rcept_no}-{raw.sha256[:16]}"
            f"-row-schema-v{DART_DOCUMENT_ROW_SCHEMA_VERSION}"
            f"-query-v{DART_QUERY_FINGERPRINT_VERSION}-{document.query_fingerprint[:16]}"
            f"-normalizer-v{bundle.normalizer_version}"
        )
        common_metadata = {
            "rcept_no": document.rcept_no,
            "row_schema_version": DART_DOCUMENT_ROW_SCHEMA_VERSION,
            "query_fingerprint_version": DART_QUERY_FINGERPRINT_VERSION,
            "query_parameters": dict(document.query_parameters),
            "query_fingerprint": document.query_fingerprint,
            "raw_sha256": raw.sha256,
            "normalizer_version": bundle.normalizer_version,
            "entry_count": len(bundle.entries),
            "block_count": len(bundle.blocks),
        }
        entries = self._store.put_json_lines(
            provider="dart",
            collection="document_entries",
            identity=identity,
            rows=(
                {
                    "rcept_no": bundle.rcept_no,
                    "row_schema_version": DART_DOCUMENT_ROW_SCHEMA_VERSION,
                    "archive_sha256": bundle.archive_sha256,
                    "normalizer_version": bundle.normalizer_version,
                    **asdict(entry),
                }
                for entry in bundle.entries
            ),
            source_url=document.source_url,
            fetched_at=document.fetched_at,
            metadata=common_metadata,
            zone="silver",
        )
        blocks = self._store.put_json_lines(
            provider="dart",
            collection="document_blocks",
            identity=identity,
            rows=(
                {
                    "rcept_no": bundle.rcept_no,
                    "row_schema_version": DART_DOCUMENT_ROW_SCHEMA_VERSION,
                    "archive_sha256": bundle.archive_sha256,
                    "normalizer_version": bundle.normalizer_version,
                    **asdict(block),
                }
                for block in bundle.blocks
            ),
            source_url=document.source_url,
            fetched_at=document.fetched_at,
            metadata={**common_metadata, "entries_artifact_sha256": entries.sha256},
            zone="silver",
        )
        reference = DocumentBundleRef(
            rcept_no=bundle.rcept_no,
            archive_sha256=bundle.archive_sha256,
            normalizer_version=bundle.normalizer_version,
            entries_artifact_sha256=entries.sha256,
            blocks_artifact_sha256=blocks.sha256,
        )
        return PersistedNormalizedDocument(
            raw=raw,
            entries=entries,
            blocks=blocks,
            reference=reference,
        )

    def persist_fsc_stock_prices(
        self, snapshot: FscDailySnapshot
    ) -> PersistedFscStockPriceSnapshot:
        """Persist all pages before emitting a complete FSC date/market snapshot."""

        if not snapshot.pages:
            raise ValueError("A complete FSC snapshot must contain at least one raw page")

        prefix = f"{snapshot.market.value.lower()}-{snapshot.as_of_date:%Y%m%d}"
        schema_identity = f"schema-v{snapshot.source_schema_version}"
        raw_pages = tuple(
            self._store.put_raw(
                provider="fsc",
                collection="stock_price_pages",
                identity=f"{prefix}-{schema_identity}-page-{page.page_number:04d}",
                content=page.raw_response,
                suffix=".json",
                source_url=page.source_url,
                fetched_at=page.fetched_at,
                metadata={
                    "market": snapshot.market.value,
                    "as_of_date": snapshot.as_of_date.isoformat(),
                    "source_schema_version": snapshot.source_schema_version,
                    "price_basis": snapshot.price_basis,
                    "page_number": page.page_number,
                    "num_rows": page.num_rows,
                    "total_count": page.total_count,
                    "query_parameters": dict(page.query_parameters),
                },
            )
            for page in snapshot.pages
        )
        raw_page_sha256s = [artifact.sha256 for artifact in raw_pages]
        provenance_digest = hashlib.sha256(
            "\0".join(raw_page_sha256s).encode("ascii")
        ).hexdigest()[:16]
        identity = f"{prefix}-{schema_identity}-{provenance_digest}"
        fetched_at = max(page.fetched_at for page in snapshot.pages)
        source_url = snapshot.pages[0].source_url
        metadata = {
            "market": snapshot.market.value,
            "as_of_date": snapshot.as_of_date.isoformat(),
            "source_schema_version": snapshot.source_schema_version,
            "price_basis": snapshot.price_basis,
            "page_count": len(snapshot.pages),
            "total_count": snapshot.pages[0].total_count,
            "raw_page_sha256s": raw_page_sha256s,
        }
        market_bars = self._store.put_json_lines(
            provider="fsc",
            collection="market_bars",
            identity=identity,
            rows=snapshot.bars,
            source_url=source_url,
            fetched_at=fetched_at,
            metadata=metadata,
        )
        instrument_observations = self._store.put_json_lines(
            provider="fsc",
            collection="instrument_observations",
            identity=identity,
            rows=snapshot.instruments,
            source_url=source_url,
            fetched_at=fetched_at,
            metadata=metadata,
        )
        return PersistedFscStockPriceSnapshot(
            raw_pages=raw_pages,
            market_bars=market_bars,
            instrument_observations=instrument_observations,
        )
