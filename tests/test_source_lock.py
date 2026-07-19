from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import date

import pytest

from open_source_intelligene.artifacts.contracts import ArtifactRef
from open_source_intelligene.artifacts.source_lock import (
    CorpusSourceLockV1,
    DartDisclosurePageLock,
    DartDocumentLock,
    DartQueryBatchLock,
    FscSnapshotLock,
    SourceLockError,
    SourceLockV1,
    canonical_query_fingerprint,
    parse_exact_source_lock,
)


def _digest(marker: str) -> str:
    return hashlib.sha256(marker.encode()).hexdigest()


def _ref(
    zone: str,
    provider: str,
    collection: str,
    identity: str,
    marker: str,
) -> ArtifactRef:
    return ArtifactRef(
        zone=zone,
        provider=provider,
        collection=collection,
        identity=identity,
        artifact_sha256=_digest(f"artifact-{marker}"),
        manifest_sha256=_digest(f"manifest-{marker}"),
    )


QUERY = {
    "bgn_de": "20240102",
    "end_de": "20240102",
    "corp_cls": "Y",
    "page_count": 100,
}
QUERY_FINGERPRINT = canonical_query_fingerprint(QUERY)


def _dart_page() -> DartDisclosurePageLock:
    identity = f"index-20240102-20240102-q{QUERY_FINGERPRINT[:16]}-page-0001-schema-v1.0"
    return DartDisclosurePageLock(
        page_number=1,
        total_pages=1,
        query_fingerprint=QUERY_FINGERPRINT,
        raw=_ref("raw", "dart", "disclosure_index", identity, "dart-index-raw"),
        normalized=_ref(
            "bronze", "dart", "disclosure_index", identity, "dart-index-bronze"
        ),
    )


def _document() -> DartDocumentLock:
    receipt = "20240102800001"
    silver_identity = f"{receipt}-{'a' * 16}-v0.2-schema-v1.0"
    return DartDocumentLock(
        rcept_no=receipt,
        raw=_ref(
            "raw",
            "dart",
            "documents",
            f"{receipt}-schema-v1.0",
            "document-raw",
        ),
        entries=_ref(
            "silver", "dart", "document_entries", silver_identity, "document-entries"
        ),
        blocks=_ref(
            "silver", "dart", "document_blocks", silver_identity, "document-blocks"
        ),
    )


def _fsc(
    market: str,
    *,
    row_count: int = 2,
    marker: str | None = None,
    trade_date: date = date(2024, 1, 2),
) -> FscSnapshotLock:
    marker = marker or market.lower()
    prefix = f"{market.lower()}-{trade_date:%Y%m%d}-schema-v1.0"
    companion_identity = f"{prefix}-{_digest(marker)[:16]}"
    return FscSnapshotLock(
        trade_date=trade_date,
        market=market,
        row_count=row_count,
        source_schema_version="1.0",
        price_basis="provider_reported_unadjusted_nominal_ohlc",
        raw_pages=(
            _ref(
                "raw",
                "fsc",
                "stock_price_pages",
                f"{prefix}-page-0001",
                f"{marker}-raw-1",
            ),
        ),
        market_bars=_ref(
            "bronze", "fsc", "market_bars", companion_identity, f"{marker}-bars"
        ),
        instrument_observations=_ref(
            "bronze",
            "fsc",
            "instrument_observations",
            companion_identity,
            f"{marker}-instruments",
        ),
    )


def _lock(*, snapshots: tuple[FscSnapshotLock, ...] | None = None) -> SourceLockV1:
    return SourceLockV1(
        pilot_start=date(2024, 1, 2),
        pilot_end=date(2024, 1, 2),
        dart_query_fingerprint=QUERY_FINGERPRINT,
        dart_disclosure_pages=(_dart_page(),),
        dart_documents=(_document(),),
        fsc_snapshots=snapshots or (_fsc("KOSPI"), _fsc("KOSDAQ")),
    )


def test_source_lock_is_order_independent_and_round_trips_canonically() -> None:
    first = _lock()
    second = _lock(snapshots=tuple(reversed(first.fsc_snapshots)))

    assert first.lock_id == second.lock_id
    assert first.canonical_bytes() == second.canonical_bytes()
    restored = SourceLockV1.from_bytes(first.canonical_bytes())
    assert restored == first
    assert restored.lock_id == first.lock_id


def test_source_lock_rejects_one_sided_or_mixed_market_days() -> None:
    with pytest.raises(SourceLockError, match="exact KOSPI/KOSDAQ"):
        _lock(snapshots=(_fsc("KOSPI"),))

    with pytest.raises(SourceLockError, match="mixes empty and non-empty"):
        _lock(snapshots=(_fsc("KOSPI", row_count=0), _fsc("KOSDAQ", row_count=2)))


def test_source_lock_rejects_ambiguous_same_market_version_instead_of_latest() -> None:
    with pytest.raises(SourceLockError, match="Ambiguous duplicate"):
        _lock(
            snapshots=(
                _fsc("KOSPI"),
                _fsc("KOSPI", marker="newer-but-not-selected"),
                _fsc("KOSDAQ"),
            )
        )


def test_source_lock_rejects_incomplete_dart_page_set() -> None:
    page = replace(_dart_page(), page_number=2, total_pages=2)

    with pytest.raises(SourceLockError, match="not contiguous and complete"):
        SourceLockV1(
            pilot_start=date(2024, 1, 2),
            pilot_end=date(2024, 1, 2),
            dart_query_fingerprint=QUERY_FINGERPRINT,
            dart_disclosure_pages=(page,),
            dart_documents=(_document(),),
            fsc_snapshots=(_fsc("KOSPI"), _fsc("KOSDAQ")),
        )


def test_source_lock_detects_tampered_canonical_contents() -> None:
    mapping = _lock().to_mapping()
    snapshots = mapping["fsc_snapshots"]
    assert isinstance(snapshots, list)
    assert isinstance(snapshots[0], dict)
    snapshots[0]["row_count"] = 3
    content = json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode()

    with pytest.raises(SourceLockError, match="ID does not match"):
        SourceLockV1.from_bytes(content)


def test_query_fingerprint_is_canonical_and_never_accepts_credentials() -> None:
    assert canonical_query_fingerprint(dict(reversed(tuple(QUERY.items())))) == QUERY_FINGERPRINT

    with pytest.raises(SourceLockError, match="Credential-bearing"):
        canonical_query_fingerprint({**QUERY, "crtfc_key": "do-not-record"})


def test_source_lock_strict_json_rejects_duplicate_keys_and_floats() -> None:
    with pytest.raises(SourceLockError, match="Duplicate JSON key"):
        SourceLockV1.from_bytes(b'{"schema_version":1,"schema_version":1}')
    with pytest.raises(SourceLockError, match="Floating-point"):
        SourceLockV1.from_bytes(b'{"schema_version":1.0}')


def test_source_lock_rejects_unclassified_weekday_inside_fsc_coverage() -> None:
    snapshots = tuple(
        _fsc(market, trade_date=trade_date)
        for trade_date in (date(2024, 1, 2), date(2024, 1, 4))
        for market in ("KOSPI", "KOSDAQ")
    )

    with pytest.raises(SourceLockError, match="unclassified weekday"):
        SourceLockV1(
            pilot_start=date(2024, 1, 2),
            pilot_end=date(2024, 1, 4),
            dart_query_fingerprint=QUERY_FINGERPRINT,
            dart_disclosure_pages=(_dart_page(),),
            dart_documents=(_document(),),
            fsc_snapshots=snapshots,
        )


def test_fsc_snapshot_lock_rejects_non_contiguous_raw_pages() -> None:
    first = _fsc("KOSDAQ")
    prefix = "kosdaq-20240102-schema-v1.0"
    page_three = _ref(
        "raw",
        "fsc",
        "stock_price_pages",
        f"{prefix}-page-0003",
        "kosdaq-page-three",
    )

    with pytest.raises(SourceLockError, match="not contiguous and complete"):
        replace(first, raw_pages=(first.raw_pages[0], page_three))


def _corpus_query(corporate_class: str) -> DartQueryBatchLock:
    query = {
        "bgn_de": "20240105",
        "end_de": "20240106",
        "corp_cls": corporate_class,
        "page_count": 100,
    }
    fingerprint = canonical_query_fingerprint(query)
    identity = (
        f"index-20240105-20240106-{corporate_class.lower()}-"
        f"q{fingerprint[:16]}-page-0001-schema-v1.0"
    )
    page = DartDisclosurePageLock(
        page_number=1,
        total_pages=1,
        query_fingerprint=fingerprint,
        raw=_ref(
            "raw",
            "dart",
            "disclosure_index",
            identity,
            f"corpus-{corporate_class}-raw",
        ),
        normalized=_ref(
            "bronze",
            "dart",
            "disclosure_index",
            identity,
            f"corpus-{corporate_class}-bronze",
        ),
    )
    return DartQueryBatchLock(
        start_date=date(2024, 1, 5),
        end_date=date(2024, 1, 6),
        corporate_class=corporate_class,
        query_fingerprint=fingerprint,
        pages=(page,),
    )


def _corpus_document(receipt: str = "20240105800001") -> DartDocumentLock:
    identity = f"{receipt}-{'b' * 16}-v0.2-schema-v1.0"
    return DartDocumentLock(
        rcept_no=receipt,
        raw=_ref("raw", "dart", "documents", f"{receipt}-schema-v1.0", "corpus-doc"),
        entries=_ref(
            "silver", "dart", "document_entries", identity, "corpus-entries"
        ),
        blocks=_ref("silver", "dart", "document_blocks", identity, "corpus-blocks"),
    )


def _corpus_lock() -> CorpusSourceLockV1:
    trade_dates = (date(2024, 1, 4), date(2024, 1, 5), date(2024, 1, 8))
    snapshots = tuple(
        _fsc(
            market,
            trade_date=trade_date,
            marker=f"{trade_date.isoformat()}-{market}",
        )
        for trade_date in trade_dates
        for market in ("KOSPI", "KOSDAQ")
    )
    return CorpusSourceLockV1(
        corpus_plan_id="c" * 64,
        disclosure_start=date(2024, 1, 5),
        disclosure_end=date(2024, 1, 6),
        market_start=date(2024, 1, 4),
        market_end=date(2024, 1, 8),
        dart_query_batches=(_corpus_query("Y"), _corpus_query("K")),
        dart_documents=(_corpus_document(),),
        fsc_snapshots=snapshots,
    )


def test_corpus_query_separates_plan_id_from_page_level_query_provenance() -> None:
    original = _corpus_query("Y")
    first = replace(original.pages[0], total_pages=2)
    second_fingerprint = canonical_query_fingerprint(
        {
            "bgn_de": "20240105",
            "end_de": "20240106",
            "corp_cls": "Y",
            "page_count": 100,
            "page_no": 2,
        }
    )
    identity = (
        f"index-20240105-20240106-y-q{second_fingerprint[:16]}-"
        "page-0002-schema-v1.0"
    )
    second = DartDisclosurePageLock(
        page_number=2,
        total_pages=2,
        query_fingerprint=second_fingerprint,
        raw=_ref("raw", "dart", "disclosure_index", identity, "multi-raw"),
        normalized=_ref(
            "bronze", "dart", "disclosure_index", identity, "multi-bronze"
        ),
    )

    batch = DartQueryBatchLock(
        start_date=original.start_date,
        end_date=original.end_date,
        corporate_class="Y",
        query_fingerprint=_digest("result-independent-query-plan"),
        pages=(first, second),
    )

    assert batch.pages[0].query_fingerprint != batch.pages[1].query_fingerprint
    assert batch.query_fingerprint not in {
        item.query_fingerprint for item in batch.pages
    }


def test_corpus_source_lock_round_trips_multiple_queries_and_shared_calendar() -> None:
    lock = _corpus_lock()

    restored = CorpusSourceLockV1.from_bytes(lock.canonical_bytes())
    parsed = parse_exact_source_lock(lock.canonical_bytes())

    assert restored == lock
    assert parsed == lock
    assert len(lock.dart_query_batches) == 2
    assert len(lock.fsc_snapshots) == 6
    assert len(lock.lock_id) == 64


def test_corpus_source_lock_treats_receipt_number_as_opaque_identifier() -> None:
    lock = _corpus_lock()
    document = _corpus_document("20240104800001")

    restored = CorpusSourceLockV1(
        corpus_plan_id=lock.corpus_plan_id,
        disclosure_start=lock.disclosure_start,
        disclosure_end=lock.disclosure_end,
        market_start=lock.market_start,
        market_end=lock.market_end,
        dart_query_batches=lock.dart_query_batches,
        dart_documents=(document,),
        fsc_snapshots=lock.fsc_snapshots,
    )

    assert restored.dart_documents == (document,)


def test_corpus_source_lock_rejects_missing_corporate_class() -> None:
    lock = _corpus_lock()

    with pytest.raises(SourceLockError, match="required DART corporate class"):
        CorpusSourceLockV1(
            corpus_plan_id=lock.corpus_plan_id,
            disclosure_start=lock.disclosure_start,
            disclosure_end=lock.disclosure_end,
            market_start=lock.market_start,
            market_end=lock.market_end,
            dart_query_batches=(_corpus_query("Y"),),
            dart_documents=lock.dart_documents,
            fsc_snapshots=lock.fsc_snapshots,
        )
