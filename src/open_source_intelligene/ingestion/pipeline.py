"""Write source responses and their canonical companion rows as one ingestion step."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from ..document import DocumentBundleRef, NormalizedDocumentBundle

from .dart import CorpCodeSnapshot, DisclosurePage, DocumentArchive
from .krx import KrxDailySnapshot, KrxInstrumentSnapshot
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


class IngestionPipeline:
    """Persist data before any model-oriented preprocessing can mutate it."""

    def __init__(self, store: SnapshotStore) -> None:
        self._store = store

    def persist_corp_codes(self, snapshot: CorpCodeSnapshot) -> PersistedSnapshot:
        identity = f"corp-codes-{snapshot.fetched_at:%Y%m%d}"
        raw = self._store.put_raw(
            provider="dart",
            collection="corp_codes",
            identity=identity,
            content=snapshot.archive,
            suffix=".zip",
            source_url=snapshot.source_url,
            fetched_at=snapshot.fetched_at,
            metadata={"record_count": len(snapshot.records)},
        )
        normalized = self._store.put_json_lines(
            provider="dart",
            collection="corp_codes",
            identity=identity,
            rows=snapshot.records,
            source_url=snapshot.source_url,
            fetched_at=snapshot.fetched_at,
            metadata={"raw_sha256": raw.sha256},
        )
        return PersistedSnapshot(raw=raw, normalized=normalized)

    def persist_disclosure_page(
        self, page: DisclosurePage, *, identity: str
    ) -> PersistedSnapshot:
        raw = self._store.put_raw(
            provider="dart",
            collection="disclosure_index",
            identity=identity,
            content=page.raw_response,
            suffix=".json",
            source_url=page.source_url,
            fetched_at=page.fetched_at,
            metadata={
                "page_number": page.page_number,
                "total_pages": page.total_pages,
                "query_parameters": dict(page.query_parameters),
            },
        )
        normalized = self._store.put_json_lines(
            provider="dart",
            collection="disclosure_index",
            identity=identity,
            rows=page.records,
            source_url=page.source_url,
            fetched_at=page.fetched_at,
            metadata={"raw_sha256": raw.sha256},
        )
        return PersistedSnapshot(raw=raw, normalized=normalized)

    def persist_document(self, document: DocumentArchive) -> PersistedSnapshot:
        raw = self._store.put_raw(
            provider="dart",
            collection="documents",
            identity=document.rcept_no,
            content=document.archive,
            suffix=".zip",
            source_url=document.source_url,
            fetched_at=document.fetched_at,
            metadata={"member_names": document.member_names},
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

        identity = f"{document.rcept_no}-{raw.sha256[:16]}-v{bundle.normalizer_version}"
        common_metadata = {
            "rcept_no": document.rcept_no,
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

    def persist_krx_daily(self, snapshot: KrxDailySnapshot) -> PersistedSnapshot:
        identity = f"{snapshot.market.value.lower()}-{snapshot.as_of_date:%Y%m%d}"
        raw = self._store.put_raw(
            provider="krx",
            collection="daily_market",
            identity=identity,
            content=snapshot.raw_response,
            suffix=".json",
            source_url=snapshot.source_url,
            fetched_at=snapshot.fetched_at,
            metadata={"market": snapshot.market.value, "as_of_date": snapshot.as_of_date.isoformat()},
        )
        normalized = self._store.put_json_lines(
            provider="krx",
            collection="daily_market",
            identity=identity,
            rows=snapshot.bars,
            source_url=snapshot.source_url,
            fetched_at=snapshot.fetched_at,
            metadata={"raw_sha256": raw.sha256},
        )
        return PersistedSnapshot(raw=raw, normalized=normalized)

    def persist_krx_instruments(self, snapshot: KrxInstrumentSnapshot) -> PersistedSnapshot:
        identity = f"{snapshot.market.value.lower()}-{snapshot.as_of_date:%Y%m%d}"
        raw = self._store.put_raw(
            provider="krx",
            collection="instrument_master",
            identity=identity,
            content=snapshot.raw_response,
            suffix=".json",
            source_url=snapshot.source_url,
            fetched_at=snapshot.fetched_at,
            metadata={"market": snapshot.market.value, "as_of_date": snapshot.as_of_date.isoformat()},
        )
        normalized = self._store.put_json_lines(
            provider="krx",
            collection="instrument_master",
            identity=identity,
            rows=snapshot.instruments,
            source_url=snapshot.source_url,
            fetched_at=snapshot.fetched_at,
            metadata={"raw_sha256": raw.sha256},
        )
        return PersistedSnapshot(raw=raw, normalized=normalized)
