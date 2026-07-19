from __future__ import annotations

import io
import zipfile
from dataclasses import replace
from datetime import date, datetime, timezone
from decimal import Decimal

import pytest

from open_source_intelligene.artifacts import LockedArtifactLoader, PersistedArtifactReader
from open_source_intelligene.corpus import (
    CollectionBudgetV1,
    CollectionLedgerError,
    CollectionLedgerV1,
    CorpusCollector,
    CorpusPlanV1,
    CorpusSplitPeriod,
)
from open_source_intelligene.corpus.contracts import CorpusSplitName
from open_source_intelligene.ingestion.dart import DisclosurePage, DocumentArchive
from open_source_intelligene.ingestion.fsc_stock_price import (
    FscDailySnapshot,
    FscMarket,
    FscRawPage,
)
from open_source_intelligene.ingestion.models import (
    DisclosureRecord,
    InstrumentSnapshot,
    MarketBar,
)
from open_source_intelligene.ingestion.pipeline import IngestionPipeline
from open_source_intelligene.ingestion.storage import SnapshotStore
from open_source_intelligene.interview import (
    InterviewCollectionBudgetV1,
    InterviewDateWindow,
    InterviewEncoderPlanV1,
    InterviewEvaluationPlanV1,
    InterviewModelPlanV1,
    InterviewSelectionPlanV1,
    InterviewSlicePlanV1,
    InterviewTrainingPlanV1,
)


FETCHED_AT = datetime(2024, 1, 6, tzinfo=timezone.utc)
RECEIPT = "20240102000001"


def _plan() -> CorpusPlanV1:
    return CorpusPlanV1(
        train=CorpusSplitPeriod(
            CorpusSplitName.TRAIN, date(2024, 1, 2), date(2024, 1, 2)
        ),
        validation=CorpusSplitPeriod(
            CorpusSplitName.VALIDATION, date(2024, 1, 3), date(2024, 1, 3)
        ),
        sealed_test=CorpusSplitPeriod(
            CorpusSplitName.SEALED_TEST, date(2024, 1, 4), date(2024, 1, 4)
        ),
        market_start=date(2024, 1, 1),
        market_end=date(2024, 1, 5),
        budget=CollectionBudgetV1(
            maximum_dart_index_pages=10,
            maximum_disclosures=5,
            maximum_document_requests=5,
            maximum_fsc_weekdays=5,
            maximum_external_requests=25,
            maximum_raw_bytes=1_000_000,
        ),
        minimum_train_examples=1,
        minimum_validation_examples=1,
        minimum_test_examples=1,
    )


def _reuse_parent_plan() -> CorpusPlanV1:
    return replace(
        _plan(),
        market_end=date(2024, 1, 19),
        budget=CollectionBudgetV1(
            maximum_dart_index_pages=10,
            maximum_disclosures=5,
            maximum_document_requests=5,
            maximum_fsc_weekdays=15,
            maximum_external_requests=50,
            maximum_raw_bytes=2_000_000,
        ),
    )


def _interview_plan(fsc_reuse_source_lock_id: str) -> InterviewSlicePlanV1:
    return InterviewSlicePlanV1(
        receipt_train=InterviewDateWindow(
            "train", date(2024, 1, 2), date(2024, 1, 2)
        ),
        receipt_validation=InterviewDateWindow(
            "validation", date(2024, 1, 10), date(2024, 1, 10)
        ),
        receipt_test=InterviewDateWindow(
            "test", date(2024, 1, 18), date(2024, 1, 18)
        ),
        entry_train=InterviewDateWindow(
            "train", date(2024, 1, 3), date(2024, 1, 3)
        ),
        entry_validation=InterviewDateWindow(
            "validation", date(2024, 1, 11), date(2024, 1, 11)
        ),
        entry_test=InterviewDateWindow(
            "test", date(2024, 1, 19), date(2024, 1, 19)
        ),
        market_start=date(2024, 1, 1),
        market_end=date(2024, 1, 19),
        selection=InterviewSelectionPlanV1(1, 1, 1, 1),
        budget=InterviewCollectionBudgetV1(
            maximum_dart_index_pages=10,
            maximum_disclosures=10,
            maximum_document_requests=3,
            maximum_fsc_weekdays=15,
            maximum_external_requests=20,
            maximum_raw_bytes=2_000_000,
        ),
        fsc_reuse_source_lock_id=fsc_reuse_source_lock_id,
        minimum_train_examples=1,
        minimum_validation_examples=1,
        minimum_test_examples=1,
        encoder=InterviewEncoderPlanV1(
            kobigbird_chunk_length=4096,
            kobigbird_max_chunks=1,
            kobigbird_chunk_batch_size=1,
            patchtst_patch_length=12,
            patchtst_stride=6,
            patchtst_d_model=16,
            patchtst_n_heads=4,
            patchtst_n_layers=1,
            patchtst_d_ff=32,
            patchtst_dropout=Decimal("0.1"),
            patchtst_revin=True,
            patchtst_initialization_seed=1729,
            patchtst_weight_policy="deterministic-random-frozen/v1",
        ),
        model=InterviewModelPlanV1(
            k_max=2,
            slot_n_heads=2,
            fusion_hidden_size=16,
            fusion_n_heads=2,
            minimum_scale=Decimal("0.0001"),
        ),
        training=InterviewTrainingPlanV1(
            seed=1729,
            batch_size=1,
            maximum_epochs=1,
            learning_rate=Decimal("0.001"),
            weight_decay=Decimal("0"),
            gradient_clip_norm=Decimal("1"),
            early_stopping_patience=0,
            sparsity_coefficient=Decimal("0"),
            diversity_coefficient=Decimal("0"),
            maximum_minutes=1,
            maximum_memory_gib=1,
        ),
        evaluation=InterviewEvaluationPlanV1(
            baselines=("zero_return", "train_historical_mean"),
            metrics=(
                "gaussian_nll",
                "crps",
                "mae",
                "direction_accuracy",
                "interval_coverage_80",
            ),
            interval_level=Decimal("0.8"),
            test_evaluations=1,
        ),
    )


def _archive() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "document.html",
            "<html><body><h1>Title</h1><p>Synthetic filing</p></body></html>",
        )
    return buffer.getvalue()


class _DartClient:
    def __init__(self, extra_records: tuple[DisclosureRecord, ...] = ()) -> None:
        self.index_calls = 0
        self.document_calls = 0
        self.extra_records = extra_records

    def iter_disclosure_pages(
        self,
        *,
        start_date: date,
        end_date: date,
        corporate_class: str,
        before_request,
    ):
        before_request()
        self.index_calls += 1
        records = ()
        if corporate_class == "Y":
            records = (
                DisclosureRecord(
                    rcept_no=RECEIPT,
                    receipt_date=date(2024, 1, 2),
                    corp_code="00146232",
                    corp_name="ANONYMISED_ISSUER",
                    stock_code="000001",
                    report_name="Synthetic filing",
                    corporate_class="Y",
                    filer_name="ANONYMISED_ISSUER",
                    remarks=None,
                ),
                *self.extra_records,
            )
        yield DisclosurePage(
            records=records,
            page_number=1,
            total_pages=1,
            query_parameters={
                "bgn_de": start_date.strftime("%Y%m%d"),
                "end_de": end_date.strftime("%Y%m%d"),
                "last_reprt_at": "N",
                "corp_cls": corporate_class,
                "sort": "date",
                "sort_mth": "asc",
                "page_no": 1,
                "page_count": 100,
            },
            raw_response=(f'{{"class":"{corporate_class}","synthetic":true}}').encode(),
            source_url="https://example.test/list.json",
            fetched_at=FETCHED_AT,
        )

    def fetch_document_archive(self, rcept_no: str) -> DocumentArchive:
        self.document_calls += 1
        return DocumentArchive(
            rcept_no=rcept_no,
            archive=_archive(),
            member_names=("document.html",),
            source_url="https://example.test/document.xml",
            fetched_at=FETCHED_AT,
        )


class _FscClient:
    def __init__(self) -> None:
        self.calls = 0

    def fetch_daily_snapshot(
        self,
        market: FscMarket,
        observed_on: date,
        *,
        before_request,
    ) -> FscDailySnapshot:
        before_request()
        self.calls += 1
        ticker = "000001" if market is FscMarket.KOSPI else "000002"
        name = f"ANONYMISED_{market.value}"
        bar = MarketBar(
            trade_date=observed_on,
            market=market.value,
            ticker=ticker,
            name=name,
            open_price=Decimal("100"),
            high_price=Decimal("110"),
            low_price=Decimal("90"),
            close_price=Decimal("105"),
            volume=100,
            turnover_krw=Decimal("10000"),
            market_cap_krw=Decimal("100000"),
            listed_shares=100,
        )
        instrument = InstrumentSnapshot(
            as_of_date=observed_on,
            market=market.value,
            isin="KR7000000001" if market is FscMarket.KOSPI else "KR7000000002",
            ticker=ticker,
            name=name,
            listing_date=None,
            security_group=None,
            listed_shares=100,
        )
        raw = (
            f'{{"date":"{observed_on.isoformat()}",'
            f'"market":"{market.value}","synthetic":true}}'
        ).encode()
        return FscDailySnapshot(
            market=market,
            as_of_date=observed_on,
            bars=(bar,),
            instruments=(instrument,),
            pages=(
                FscRawPage(
                    page_number=1,
                    num_rows=1000,
                    total_count=1,
                    raw_response=raw,
                    source_url="https://example.test/getStockPriceInfo",
                    query_parameters={
                        "basDt": observed_on.strftime("%Y%m%d"),
                        "mrktCls": market.value,
                        "pageNo": 1,
                    },
                    fetched_at=FETCHED_AT,
                ),
            ),
        )


def test_corpus_collector_finalizes_and_resumes_without_network(tmp_path) -> None:
    plan = _plan()
    dart = _DartClient()
    fsc = _FscClient()
    collector = CorpusCollector(
        dart_client=dart,  # type: ignore[arg-type]
        fsc_client=fsc,  # type: ignore[arg-type]
        pipeline=IngestionPipeline(SnapshotStore(tmp_path)),
        data_root=tmp_path,
        ledger_path=tmp_path / "collection-ledger.json",
    )

    first = collector.collect(plan)
    calls = (dart.index_calls, dart.document_calls, fsc.calls)
    second = collector.collect(plan)

    assert calls == (2, 1, 10)
    assert (dart.index_calls, dart.document_calls, fsc.calls) == calls
    assert second.source_lock.lock_id == first.source_lock.lock_id
    assert first.summary["disclosure_count"] == 1
    assert first.summary["fsc_snapshot_count"] == 10
    assert first.ledger.usage.external_requests == 13
    restored = CollectionLedgerV1.from_bytes(
        (tmp_path / "collection-ledger.json").read_bytes()
    )
    assert restored == first.ledger
    loaded = LockedArtifactLoader(PersistedArtifactReader(tmp_path)).load_corpus(
        first.source_lock
    )
    assert len(loaded.disclosures) == 1


def test_corpus_collector_reserves_request_then_aborts_before_raw_budget(tmp_path) -> None:
    plan = _plan()
    plan = replace(
        plan,
        budget=replace(plan.budget, maximum_raw_bytes=1),
    )
    dart = _DartClient()
    collector = CorpusCollector(
        dart_client=dart,  # type: ignore[arg-type]
        fsc_client=_FscClient(),  # type: ignore[arg-type]
        pipeline=IngestionPipeline(SnapshotStore(tmp_path)),
        data_root=tmp_path,
        ledger_path=tmp_path / "collection-ledger.json",
    )

    with pytest.raises(CollectionLedgerError, match="raw byte budget"):
        collector.collect(plan)

    ledger = CollectionLedgerV1.from_bytes(
        (tmp_path / "collection-ledger.json").read_bytes()
    )
    assert dart.index_calls == 1
    assert ledger.usage.external_requests == 1
    assert ledger.usage.dart_index_pages == 1
    assert ledger.usage.raw_bytes == 0
    assert ledger.dart_query_batches == ()


def test_interview_collector_reuses_fsc_and_collects_only_selected_scope(
    tmp_path,
) -> None:
    parent = CorpusCollector(
        dart_client=_DartClient(),  # type: ignore[arg-type]
        fsc_client=_FscClient(),  # type: ignore[arg-type]
        pipeline=IngestionPipeline(SnapshotStore(tmp_path)),
        data_root=tmp_path,
        ledger_path=tmp_path / "parent-ledger.json",
    ).collect(_reuse_parent_plan())
    extra_records = (
        DisclosureRecord(
            rcept_no="20240110000002",
            receipt_date=date(2024, 1, 10),
            corp_code="00000002",
            corp_name="ANONYMISED_LISTED_TWO",
            stock_code="000002",
            report_name="Synthetic filing two",
            corporate_class="Y",
            filer_name=None,
            remarks=None,
        ),
        DisclosureRecord(
            rcept_no="20240118000003",
            receipt_date=date(2024, 1, 18),
            corp_code="00000003",
            corp_name="ANONYMISED_LISTED_THREE",
            stock_code="000003",
            report_name="Synthetic filing three",
            corporate_class="Y",
            filer_name=None,
            remarks=None,
        ),
        DisclosureRecord(
            rcept_no="20240102000004",
            receipt_date=date(2024, 1, 2),
            corp_code="00000004",
            corp_name="ANONYMISED_UNLISTED",
            stock_code=None,
            report_name="Synthetic unlisted filing",
            corporate_class="Y",
            filer_name=None,
            remarks=None,
        ),
    )
    dart = _DartClient(extra_records)
    plan = _interview_plan(parent.source_lock.lock_id)
    collector = CorpusCollector(
        dart_client=dart,  # type: ignore[arg-type]
        fsc_client=None,
        pipeline=IngestionPipeline(SnapshotStore(tmp_path)),
        data_root=tmp_path,
        ledger_path=tmp_path / "interview-ledger.json",
        fsc_source_lock=parent.source_lock,
    )

    first = collector.collect(plan)
    calls = (dart.index_calls, dart.document_calls)
    second = collector.collect(plan)

    assert calls == (2, 3)
    assert (dart.index_calls, dart.document_calls) == calls
    assert first.summary["disclosure_count"] == 4
    assert first.summary["selected_disclosure_count"] == 3
    assert first.summary["selected_issuer_count"] == 3
    assert first.summary["fsc_reused_snapshot_count"] == 30
    assert first.ledger.usage.fsc_weekdays == 15
    assert first.ledger.usage.external_requests == 5
    assert len(first.source_lock.dart_documents) == 3
    assert second.source_lock.lock_id == first.source_lock.lock_id
