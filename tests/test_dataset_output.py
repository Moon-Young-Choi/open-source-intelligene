from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pytest
import torch

from open_source_intelligene.artifacts import (
    ArtifactRef,
    CorpusSourceLockV1,
    DartDisclosurePageLock,
    DartDocumentLock,
    DartQueryBatchLock,
    FscSnapshotLock,
    SourceLockV1,
)
from open_source_intelligene.dataset import (
    DatasetArtifactReader,
    DatasetArtifactWriter,
    DatasetBuildResult,
    DatasetBuildSpecV1,
    ExclusionReason,
    ExclusionRecordV1,
    DatasetOutputContractError,
    DatasetOutputArtifact,
    ModelReadyExampleV1,
    RestoredDatasetBuild,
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
from open_source_intelligene.evaluation import (
    CorrectionFamilyAssignment,
    CorrectionFamilyRegistry,
    EvaluationPartition,
    FixedSplitExclusionReason,
    build_fixed_dataset_split,
)
from open_source_intelligene.models import (
    MARKET_CHANNELS_V1,
    ModelContractError,
    ModelInputAdapter,
    build_model_training_batches,
)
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
        dart_documents=(
            DartDocumentLock(
                rcept_no="20240105000001",
                raw=_ref(
                    zone="raw",
                    provider="dart",
                    collection="documents",
                    identity="document-20240105000001",
                    marker="a",
                ),
                entries=_ref(
                    zone="silver",
                    provider="dart",
                    collection="document_entries",
                    identity="document-20240105000001",
                    marker="b",
                ),
                blocks=_ref(
                    zone="silver",
                    provider="dart",
                    collection="document_blocks",
                    identity="document-20240105000001",
                    marker="c",
                ),
            ),
        ),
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


def test_dataset_reader_restores_lossless_typed_build(tmp_path) -> None:
    source_lock = _source_lock()
    result = _result(source_lock)
    persisted = DatasetArtifactWriter(tmp_path).write(source_lock, result)

    restored = DatasetArtifactReader(tmp_path).read(
        expected_build_id=persisted.build_id,
        expected_manifest_sha256=persisted.manifest.sha256,
    )

    assert restored.source_lock == source_lock
    assert restored.result == result
    assert restored.build_id == result.build_id
    assert restored.manifest_sha256 == persisted.manifest.sha256
    assert restored.quality_summary["example_count"] == 1


def test_dataset_reader_accepts_provider_receipt_date_over_number_prefix(tmp_path) -> None:
    source_lock = _corpus_source_lock("d" * 64)
    spec = DatasetBuildSpecV1(lookback_sessions=1, horizons=(1,))
    exclusion = ExclusionRecordV1(
        rcept_no="20240104000002",
        receipt_date=date(2024, 1, 5),
        reason=ExclusionReason.MISSING_DOCUMENT,
        source_lock_id=source_lock.lock_id,
        build_spec_id=spec.spec_id,
    )
    result = DatasetBuildResult(
        source_lock_id=source_lock.lock_id,
        build_spec=spec,
        calendar_fingerprint=CALENDAR_FINGERPRINT,
        examples=(_example(source_lock.lock_id, spec.spec_id),),
        exclusions=(exclusion,),
    )
    persisted = DatasetArtifactWriter(tmp_path).write(source_lock, result)

    restored = DatasetArtifactReader(tmp_path).read(
        expected_build_id=persisted.build_id,
        expected_manifest_sha256=persisted.manifest.sha256,
    )

    assert restored.result.exclusions == (exclusion,)


def test_dataset_reader_rejects_receipt_date_outside_source_lock(tmp_path) -> None:
    source_lock = _corpus_source_lock("d" * 64)
    spec = DatasetBuildSpecV1(lookback_sessions=1, horizons=(1,))
    exclusion = ExclusionRecordV1(
        rcept_no="20240105000002",
        receipt_date=date(2024, 1, 6),
        reason=ExclusionReason.MISSING_DOCUMENT,
        source_lock_id=source_lock.lock_id,
        build_spec_id=spec.spec_id,
    )
    result = DatasetBuildResult(
        source_lock_id=source_lock.lock_id,
        build_spec=spec,
        calendar_fingerprint=CALENDAR_FINGERPRINT,
        examples=(_example(source_lock.lock_id, spec.spec_id),),
        exclusions=(exclusion,),
    )
    persisted = DatasetArtifactWriter(tmp_path).write(source_lock, result)

    with pytest.raises(DatasetOutputContractError, match="source-lock coverage"):
        DatasetArtifactReader(tmp_path).read(
            expected_build_id=persisted.build_id,
            expected_manifest_sha256=persisted.manifest.sha256,
        )


def test_dataset_reader_requires_externally_bound_manifest_hash(tmp_path) -> None:
    source_lock = _source_lock()
    result = _result(source_lock)
    persisted = DatasetArtifactWriter(tmp_path).write(source_lock, result)

    with pytest.raises(DatasetOutputContractError, match="expected SHA-256"):
        DatasetArtifactReader(tmp_path).read(
            expected_build_id=persisted.build_id,
            expected_manifest_sha256="0" * 64,
        )


def test_dataset_reader_rejects_output_drift_even_with_valid_json(tmp_path) -> None:
    source_lock = _source_lock()
    result = _result(source_lock)
    persisted = DatasetArtifactWriter(tmp_path).write(source_lock, result)
    examples_path = persisted.directory / "examples.jsonl"
    example = json.loads(examples_path.read_bytes())
    example["document_blocks"][0]["text"] = "changed but valid text"
    examples_path.write_text(
        json.dumps(example, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(DatasetOutputContractError, match="differs"):
        DatasetArtifactReader(tmp_path).read(
            expected_build_id=persisted.build_id,
            expected_manifest_sha256=persisted.manifest.sha256,
        )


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


def test_model_training_batch_builder_preserves_ids_horizons_and_targets() -> None:
    source_lock = _source_lock()
    source = _result(source_lock).examples[0]

    batches = build_model_training_batches(
        (source,),
        partition=EvaluationPartition.TRAIN,
        horizons=(1,),
        batch_size=1,
    )

    assert len(batches) == 1
    assert batches[0].observation_ids == (source.observation_id,)
    assert batches[0].horizons == (1,)
    assert batches[0].batch.targets.shape == (1, 1)
    assert batches[0].batch.targets.dtype == torch.float32
    assert batches[0].batch.targets.item() == pytest.approx(0.025)


def test_model_training_batch_builder_rejects_test_before_conversion() -> None:
    with pytest.raises(ModelContractError, match="final-test"):
        build_model_training_batches(
            (),
            partition=EvaluationPartition.TEST,
            horizons=(1,),
            batch_size=1,
        )


@dataclass(frozen=True)
class _EntryWindow:
    start_date: date
    end_date: date


@dataclass(frozen=True)
class _FixedPlan:
    plan_id: str
    entry_train: _EntryWindow
    entry_validation: _EntryWindow
    entry_test: _EntryWindow
    lookback_sessions: int = 1
    horizons: tuple[int, ...] = (1,)
    minimum_train_examples: int = 1
    minimum_validation_examples: int = 1
    minimum_test_examples: int = 1

    def entry_partition(self, value: date) -> str | None:
        for name, window in (
            ("train", self.entry_train),
            ("validation", self.entry_validation),
            ("test", self.entry_test),
        ):
            if window.start_date <= value <= window.end_date:
                return name
        return None


def _corpus_source_lock(plan_id: str) -> CorpusSourceLockV1:
    batches = []
    for marker, corporate_class in (("1", "Y"), ("2", "K")):
        fingerprint = marker * 64
        identity = f"index-20240105-{corporate_class.lower()}-page-0001"
        page = DartDisclosurePageLock(
            page_number=1,
            total_pages=1,
            query_fingerprint=fingerprint,
            raw=_ref(
                zone="raw",
                provider="dart",
                collection="disclosure_index",
                identity=identity,
                marker=marker,
            ),
            normalized=_ref(
                zone="bronze",
                provider="dart",
                collection="disclosure_index",
                identity=identity,
                marker=str(int(marker) + 2),
            ),
        )
        batches.append(
            DartQueryBatchLock(
                start_date=date(2024, 1, 5),
                end_date=date(2024, 1, 5),
                corporate_class=corporate_class,
                query_fingerprint=fingerprint,
                pages=(page,),
            )
        )
    snapshots = []
    for date_index, observed_on in enumerate(
        (date(2024, 1, 4), date(2024, 1, 5), date(2024, 1, 8)), start=4
    ):
        for market_index, market in enumerate(("KOSPI", "KOSDAQ")):
            marker = format(date_index + market_index, "x")[-1]
            prefix = f"{market.lower()}-{observed_on:%Y%m%d}-schema-v1.0"
            snapshots.append(
                FscSnapshotLock(
                    trade_date=observed_on,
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
                            marker=marker,
                        ),
                    ),
                    market_bars=_ref(
                        zone="bronze",
                        provider="fsc",
                        collection="market_bars",
                        identity=f"{prefix}-fixture-{marker}",
                        marker=marker,
                    ),
                    instrument_observations=_ref(
                        zone="bronze",
                        provider="fsc",
                        collection="instrument_observations",
                        identity=f"{prefix}-fixture-{marker}",
                        marker=marker,
                    ),
                )
            )
    return CorpusSourceLockV1(
        corpus_plan_id=plan_id,
        disclosure_start=date(2024, 1, 5),
        disclosure_end=date(2024, 1, 5),
        market_start=date(2024, 1, 4),
        market_end=date(2024, 1, 8),
        dart_query_batches=tuple(batches),
        dart_documents=_source_lock().dart_documents,
        fsc_snapshots=tuple(snapshots),
    )


def _split_example(
    *,
    ordinal: int,
    source_lock_id: str,
    build_spec_id: str,
    entry_date: date,
    label_dates: tuple[date, ...] | None = None,
    horizons: tuple[int, ...] = (1,),
) -> ModelReadyExampleV1:
    receipt = f"20240105{ordinal:06d}"
    disclosure = DisclosureRecord(
        rcept_no=receipt,
        receipt_date=date(2024, 1, 5),
        corp_code=f"{ordinal:08d}",
        corp_name="ANONYMISED_ISSUER",
        stock_code="000001",
        report_name="Synthetic filing",
        corporate_class="Y",
        filer_name="ANONYMISED_ISSUER",
        remarks=None,
    )
    context_date = date(2024, 1, 4)
    context_identity = _instrument(context_date)
    label_dates = label_dates or (entry_date,)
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
        first_execution_at=datetime.combine(entry_date, datetime.min.time(), tzinfo=KST).replace(
            hour=9
        ),
        market_context=(_bar(context_date, "101.25"),),
        market_context_instruments=(context_identity,),
        market_context_availability=(availability,),
    )
    label = ExecutionPathLabel(
        entry_at=observation.first_execution_at,
        entry_open_price=Decimal("100"),
        bars=tuple(_bar(label_date, "102.50") for label_date in label_dates),
        instruments=tuple(_instrument(label_date) for label_date in label_dates),
        horizons=horizons,
    )
    return ModelReadyExampleV1(
        observation_id=f"{ordinal:064x}",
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
            document=DocumentBundleRef(
                rcept_no=receipt,
                archive_sha256="a" * 64,
                normalizer_version="0.2",
                entries_artifact_sha256="b" * 64,
                blocks_artifact_sha256="c" * 64,
            ),
            observation=observation,
            label=label,
        ),
    )


def test_fixed_split_uses_entry_dates_and_keeps_family_in_latest_holdout(tmp_path) -> None:
    plan_id = "d" * 64
    source_lock = _corpus_source_lock(plan_id)
    spec = DatasetBuildSpecV1(lookback_sessions=1, horizons=(1,))
    examples = (
        _split_example(
            ordinal=1,
            source_lock_id=source_lock.lock_id,
            build_spec_id=spec.spec_id,
            entry_date=date(2024, 1, 8),
        ),
        _split_example(
            ordinal=2,
            source_lock_id=source_lock.lock_id,
            build_spec_id=spec.spec_id,
            entry_date=date(2024, 1, 8),
        ),
        _split_example(
            ordinal=3,
            source_lock_id=source_lock.lock_id,
            build_spec_id=spec.spec_id,
            entry_date=date(2024, 1, 10),
        ),
        _split_example(
            ordinal=4,
            source_lock_id=source_lock.lock_id,
            build_spec_id=spec.spec_id,
            entry_date=date(2024, 1, 12),
        ),
    )
    result = DatasetBuildResult(
        source_lock_id=source_lock.lock_id,
        build_spec=spec,
        calendar_fingerprint=CALENDAR_FINGERPRINT,
        examples=examples,
        exclusions=(),
    )
    manifest = DatasetOutputArtifact(
        name="build-manifest.json",
        path=tmp_path / "build-manifest.json",
        sha256="e" * 64,
        byte_count=0,
    )
    restored = RestoredDatasetBuild(
        build_id=result.build_id,
        manifest_sha256=manifest.sha256,
        directory=tmp_path,
        source_lock=source_lock,
        result=result,
        quality_summary={},
        artifacts=(),
        manifest=manifest,
    )
    plan = _FixedPlan(
        plan_id=plan_id,
        entry_train=_EntryWindow(date(2024, 1, 8), date(2024, 1, 8)),
        entry_validation=_EntryWindow(date(2024, 1, 10), date(2024, 1, 10)),
        entry_test=_EntryWindow(date(2024, 1, 12), date(2024, 1, 12)),
    )
    shared_family = "a" * 64
    registry = CorrectionFamilyRegistry(
        lineage_source_sha256="f" * 64,
        derivation_policy_id="fixture/v1",
        assignments=tuple(
            CorrectionFamilyAssignment(
                example.rcept_no,
                shared_family if example in {examples[0], examples[3]} else f"{index:064x}",
            )
            for index, example in enumerate(examples, start=1)
        ),
    )

    split = build_fixed_dataset_split(restored, plan, registry)

    assert tuple(item.rcept_no for item in split.train) == (examples[1].rcept_no,)
    assert split.validation == (examples[2],)
    assert split.test == (examples[3],)
    assert split.exclusions[0].observation_id == examples[0].observation_id
    assert split.exclusions[0].reason is FixedSplitExclusionReason.EARLIER_CORRECTION_FAMILY
    assert len(split.split_id) == 64


def test_fixed_split_purges_labels_that_reach_the_next_partition(tmp_path) -> None:
    plan_id = "d" * 64
    source_lock = _corpus_source_lock(plan_id)
    spec = DatasetBuildSpecV1(lookback_sessions=1, horizons=(1, 3))
    entries = (
        (date(2024, 1, 8), (date(2024, 1, 8), date(2024, 1, 9), date(2024, 1, 10))),
        (date(2024, 1, 12), (date(2024, 1, 12), date(2024, 1, 13), date(2024, 1, 15))),
        (date(2024, 1, 15), (date(2024, 1, 15), date(2024, 1, 16), date(2024, 1, 17))),
        (date(2024, 1, 19), (date(2024, 1, 19), date(2024, 1, 20), date(2024, 1, 21))),
    )
    examples = tuple(
        _split_example(
            ordinal=index,
            source_lock_id=source_lock.lock_id,
            build_spec_id=spec.spec_id,
            entry_date=entry_date,
            label_dates=label_dates,
            horizons=(1, 3),
        )
        for index, (entry_date, label_dates) in enumerate(entries, start=1)
    )
    result = DatasetBuildResult(
        source_lock_id=source_lock.lock_id,
        build_spec=spec,
        calendar_fingerprint=CALENDAR_FINGERPRINT,
        examples=examples,
        exclusions=(),
    )
    manifest = DatasetOutputArtifact(
        "build-manifest.json", tmp_path / "manifest.json", "e" * 64, 0
    )
    restored = RestoredDatasetBuild(
        result.build_id,
        manifest.sha256,
        tmp_path,
        source_lock,
        result,
        {},
        (),
        manifest,
    )
    plan = _FixedPlan(
        plan_id=plan_id,
        entry_train=_EntryWindow(date(2024, 1, 8), date(2024, 1, 12)),
        entry_validation=_EntryWindow(date(2024, 1, 15), date(2024, 1, 15)),
        entry_test=_EntryWindow(date(2024, 1, 19), date(2024, 1, 19)),
        horizons=(1, 3),
    )
    registry = CorrectionFamilyRegistry(
        lineage_source_sha256="f" * 64,
        derivation_policy_id="fixture/v1",
        assignments=tuple(
            CorrectionFamilyAssignment(item.rcept_no, f"{index:064x}")
            for index, item in enumerate(examples, start=1)
        ),
    )

    split = build_fixed_dataset_split(restored, plan, registry)

    assert split.train == (examples[0],)
    crossing = next(
        item for item in split.exclusions if item.observation_id == examples[1].observation_id
    )
    assert crossing.reason is FixedSplitExclusionReason.LABEL_CROSSES_PARTITION
