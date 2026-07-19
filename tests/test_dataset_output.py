from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pytest

from open_source_intelligene.artifacts import (
    ArtifactRef,
    DartDisclosurePageLock,
    FscSnapshotLock,
    SourceLockV1,
)
from open_source_intelligene.dataset import (
    DatasetArtifactWriter,
    DatasetBuildResult,
    DatasetBuildSpecV1,
    DatasetOutputContractError,
    ModelReadyExampleV1,
)
from open_source_intelligene.document import (
    BlockKind,
    DocumentBlock,
    DocumentBundleRef,
)
from open_source_intelligene.ingestion.fsc_stock_price import (
    FSC_PRICE_BASIS,
    FSC_STOCK_PRICE_SOURCE_SCHEMA_VERSION,
)
from open_source_intelligene.ingestion.models import (
    DisclosureRecord,
    InstrumentSnapshot,
    MarketBar,
)
from open_source_intelligene.models import MARKET_CHANNELS_V1, ModelInputAdapter
from open_source_intelligene.pit import (
    AvailabilityStamp,
    DisclosureMarketObservation,
    DocumentMarketExample,
    ExecutionPathLabel,
)


KST = timezone(timedelta(hours=9), "KST")
CALENDAR_FINGERPRINT = "f" * 64


def _ref(
    *,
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
        artifact_sha256=marker * 64,
        manifest_sha256=marker.upper().lower() * 64,
    )


def _source_lock() -> SourceLockV1:
    query_fingerprint = "1" * 64
    dart_identity = f"query-{query_fingerprint}-page-0001"
    page = DartDisclosurePageLock(
        page_number=1,
        total_pages=1,
        query_fingerprint=query_fingerprint,
        raw=_ref(
            zone="raw",
            provider="dart",
            collection="disclosure_index",
            identity=dart_identity,
            marker="2",
        ),
        normalized=_ref(
            zone="bronze",
            provider="dart",
            collection="disclosure_index",
            identity=dart_identity,
            marker="3",
        ),
    )
    snapshots: list[FscSnapshotLock] = []
    for index, market in enumerate(("KOSPI", "KOSDAQ"), start=4):
        prefix = (
            f"{market.lower()}-20240105-"
            f"schema-v{FSC_STOCK_PRICE_SOURCE_SCHEMA_VERSION}"
        )
        snapshots.append(
            FscSnapshotLock(
                trade_date=date(2024, 1, 5),
                market=market,
                row_count=1,
                source_schema_version=FSC_STOCK_PRICE_SOURCE_SCHEMA_VERSION,
                price_basis=FSC_PRICE_BASIS,
                raw_pages=(
                    _ref(
                        zone="raw",
                        provider="fsc",
                        collection="stock_price_pages",
                        identity=f"{prefix}-page-0001",
                        marker=str(index),
                    ),
                ),
                market_bars=_ref(
                    zone="bronze",
                    provider="fsc",
                    collection="market_bars",
                    identity=f"{prefix}-fixture",
                    marker=str(index + 2),
                ),
                instrument_observations=_ref(
                    zone="bronze",
                    provider="fsc",
                    collection="instrument_observations",
                    identity=f"{prefix}-fixture",
                    marker=str(index + 3),
                ),
            )
        )
    return SourceLockV1(
        pilot_start=date(2024, 1, 5),
        pilot_end=date(2024, 1, 5),
        dart_query_fingerprint=query_fingerprint,
        dart_disclosure_pages=(page,),
        dart_documents=(),
        fsc_snapshots=tuple(snapshots),
    )


def _instrument(observed_on: date) -> InstrumentSnapshot:
    return InstrumentSnapshot(
        as_of_date=observed_on,
        market="KOSPI",
        isin="KR7000000001",
        ticker="000001",
        name="ANONYMISED_ISSUER",
        listing_date=None,
        security_group=None,
        listed_shares=100,
    )


def _bar(observed_on: date, close: str) -> MarketBar:
    return MarketBar(
        trade_date=observed_on,
        market="KOSPI",
        ticker="000001",
        name="ANONYMISED_ISSUER",
        open_price=Decimal("100"),
        high_price=Decimal("110"),
        low_price=Decimal("90"),
        close_price=Decimal(close),
        volume=100,
        turnover_krw=Decimal("10000"),
        market_cap_krw=Decimal("100000"),
        listed_shares=100,
    )


def _example(source_lock_id: str, build_spec_id: str) -> ModelReadyExampleV1:
    disclosure = DisclosureRecord(
        rcept_no="20240105000001",
        receipt_date=date(2024, 1, 5),
        corp_code="00126380",
        corp_name="ANONYMISED_ISSUER",
        stock_code="000001",
        report_name="Synthetic filing",
        corporate_class="Y",
        filer_name="ANONYMISED_ISSUER",
        remarks=None,
    )
    context_date = date(2024, 1, 4)
    entry_date = date(2024, 1, 8)
    context_identity = _instrument(context_date)
    label_identity = _instrument(entry_date)
    availability = AvailabilityStamp(
        data_date=context_date,
        publication_business_date=date(2024, 1, 5),
        available_at=datetime(2024, 1, 5, 13, tzinfo=KST),
        policy_id="next-complete-business-session-1300-kst/v1",
        calendar_fingerprint=CALENDAR_FINGERPRINT,
    )
    observation = DisclosureMarketObservation(
        disclosure=disclosure,
        instrument=context_identity,
        instrument_availability=availability,
        first_execution_at=datetime(2024, 1, 8, 9, tzinfo=KST),
        market_context=(_bar(context_date, "101.25"),),
        market_context_instruments=(context_identity,),
        market_context_availability=(availability,),
    )
    label = ExecutionPathLabel(
        entry_at=observation.first_execution_at,
        entry_open_price=Decimal("100"),
        bars=(_bar(entry_date, "102.50"),),
        instruments=(label_identity,),
        horizons=(1,),
    )
    document = DocumentBundleRef(
        rcept_no=disclosure.rcept_no,
        archive_sha256="a" * 64,
        normalizer_version="0.2",
        entries_artifact_sha256="b" * 64,
        blocks_artifact_sha256="c" * 64,
    )
    return ModelReadyExampleV1(
        observation_id="d" * 64,
        source_lock_id=source_lock_id,
        build_spec_id=build_spec_id,
        calendar_fingerprint=CALENDAR_FINGERPRINT,
        document_blocks=(
            DocumentBlock(
                source_entry="document.html",
                entry_index=0,
                block_index=0,
                kind=BlockKind.PARAGRAPH,
                text="Synthetic disclosure block",
                dom_path="/html/body/p[1]",
                path_namespace="html",
            ),
        ),
        example=DocumentMarketExample(
            document=document,
            observation=observation,
            label=label,
        ),
    )


def _result(source_lock: SourceLockV1) -> DatasetBuildResult:
    spec = DatasetBuildSpecV1(lookback_sessions=1, horizons=(1,))
    return DatasetBuildResult(
        source_lock_id=source_lock.lock_id,
        build_spec=spec,
        calendar_fingerprint=CALENDAR_FINGERPRINT,
        examples=(_example(source_lock.lock_id, spec.spec_id),),
        exclusions=(),
    )


def test_dataset_writer_emits_byte_identical_complete_build(tmp_path) -> None:
    source_lock = _source_lock()
    result = _result(source_lock)
    writer = DatasetArtifactWriter(tmp_path)

    first = writer.write(source_lock, result)
    first_bytes = {
        path.name: path.read_bytes() for path in first.directory.iterdir()
    }
    second = writer.write(source_lock, result)
    second_bytes = {
        path.name: path.read_bytes() for path in second.directory.iterdir()
    }

    assert first.build_id == second.build_id == result.build_id
    assert first_bytes == second_bytes
    assert set(first_bytes) == {
        "source-lock.json",
        "build-spec.json",
        "examples.jsonl",
        "exclusions.jsonl",
        "quality-summary.json",
        "build-manifest.json",
    }
    example = json.loads(first_bytes["examples.jsonl"])
    assert example["observation_id"] == "d" * 64
    assert example["example"]["label"]["entry_open_price"] == "100"
    assert example["document_blocks"][0]["text"] == "Synthetic disclosure block"
    manifest = json.loads(first_bytes["build-manifest.json"])
    assert manifest["build_id"] == result.build_id
    assert {record["name"] for record in manifest["outputs"]} == {
        "source-lock.json",
        "build-spec.json",
        "examples.jsonl",
        "exclusions.jsonl",
        "quality-summary.json",
    }


def test_dataset_writer_rejects_existing_output_drift(tmp_path) -> None:
    source_lock = _source_lock()
    result = _result(source_lock)
    writer = DatasetArtifactWriter(tmp_path)
    persisted = writer.write(source_lock, result)
    (persisted.directory / "quality-summary.json").write_text("{}\n", encoding="utf-8")

    with pytest.raises(DatasetOutputContractError, match="differs on disk"):
        writer.write(source_lock, result)


def test_model_input_adapter_keeps_features_labels_and_provenance_separate() -> None:
    source_lock = _source_lock()
    source = _result(source_lock).examples[0]

    prepared = ModelInputAdapter().prepare(source)

    assert len(prepared.document.blocks) == len(source.document_blocks) == 1
    assert prepared.document.blocks[0].text == "Synthetic disclosure block"
    assert not hasattr(prepared.document, "report_name")
    assert not hasattr(prepared.document, "receipt_date")
    assert prepared.market.channel_names == MARKET_CHANNELS_V1
    assert len(prepared.market.sessions) == 1
    assert prepared.market.sessions[0].values[3] == Decimal("101.25")
    assert prepared.label is source.example.label
    assert prepared.provenance.rcept_no == source.rcept_no
    assert prepared.provenance.context_dates == ("2024-01-04",)
    assert prepared.provenance.entry_at.startswith("2024-01-08T09:00:00")
