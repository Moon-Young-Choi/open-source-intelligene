from __future__ import annotations

import json
from datetime import date

import pytest

from open_source_intelligene.corpus import (
    CollectionBudgetV1,
    CorpusPlanV1,
    CorpusPlanWriter,
    CorpusPlanningError,
    CorpusSplitPeriod,
)
from open_source_intelligene.corpus.cli import main
from open_source_intelligene.corpus.contracts import CorpusSplitName


def _plan(**changes: object) -> CorpusPlanV1:
    values: dict[str, object] = {
        "train": CorpusSplitPeriod(
            CorpusSplitName.TRAIN, date(2024, 1, 1), date(2024, 1, 31)
        ),
        "validation": CorpusSplitPeriod(
            CorpusSplitName.VALIDATION, date(2024, 2, 1), date(2024, 2, 15)
        ),
        "sealed_test": CorpusSplitPeriod(
            CorpusSplitName.SEALED_TEST, date(2024, 2, 16), date(2024, 2, 29)
        ),
        "market_start": date(2023, 10, 2),
        "market_end": date(2024, 3, 8),
        "budget": CollectionBudgetV1(
            maximum_dart_index_pages=20,
            maximum_disclosures=100,
            maximum_document_requests=100,
            maximum_fsc_weekdays=120,
            maximum_external_requests=360,
            maximum_raw_bytes=10_000_000,
        ),
        "minimum_train_examples": 20,
        "minimum_validation_examples": 5,
        "minimum_test_examples": 5,
        "maximum_dart_query_days": 20,
    }
    values.update(changes)
    return CorpusPlanV1(**values)  # type: ignore[arg-type]


def test_corpus_plan_round_trip_and_result_independent_batches() -> None:
    plan = _plan()

    restored = CorpusPlanV1.from_bytes(plan.canonical_bytes())

    assert restored == plan
    assert restored.plan_id == plan.plan_id
    assert len(plan.dart_queries()) == 6
    assert {query.corporate_class for query in plan.dart_queries()} == {"Y", "K"}
    assert all((query.end_date - query.start_date).days < 20 for query in plan.dart_queries())
    assert all(item.observed_on.weekday() < 5 for item in plan.fsc_dates())


def test_corpus_plan_rejects_tampered_id_and_insufficient_budget() -> None:
    payload = json.loads(_plan().canonical_bytes())
    payload["plan_id"] = "0" * 64
    with pytest.raises(CorpusPlanningError, match="plan ID"):
        CorpusPlanV1.from_bytes(json.dumps(payload).encode())

    with pytest.raises(CorpusPlanningError, match="first page"):
        _plan(
            budget=CollectionBudgetV1(
                maximum_dart_index_pages=1,
                maximum_disclosures=100,
                maximum_document_requests=100,
                maximum_fsc_weekdays=120,
                maximum_external_requests=341,
                maximum_raw_bytes=10_000_000,
            )
        )


def test_plan_writer_is_byte_identical_and_rejects_drift(tmp_path) -> None:
    plan = _plan()
    writer = CorpusPlanWriter(tmp_path)
    first = writer.write(plan)
    second = writer.write(plan)
    assert first == second

    (first.directory / "fsc-date-plan.jsonl").write_text("drift", encoding="utf-8")
    with pytest.raises(CorpusPlanningError, match="differs"):
        writer.write(plan)


def test_corpus_plan_cli_writes_immutable_bundle(tmp_path, capsys) -> None:
    main(
        [
            "--output-root",
            str(tmp_path),
            "--train-start",
            "20240101",
            "--train-end",
            "20240131",
            "--validation-start",
            "20240201",
            "--validation-end",
            "20240215",
            "--test-start",
            "20240216",
            "--test-end",
            "20240229",
            "--market-start",
            "20231002",
            "--market-end",
            "20240308",
            "--maximum-dart-index-pages",
            "20",
            "--maximum-disclosures",
            "100",
            "--maximum-document-requests",
            "100",
            "--maximum-fsc-weekdays",
            "120",
            "--maximum-external-requests",
            "360",
            "--maximum-raw-bytes",
            "10000000",
            "--minimum-train-examples",
            "20",
            "--minimum-validation-examples",
            "5",
            "--minimum-test-examples",
            "5",
            "--maximum-dart-query-days",
            "20",
        ]
    )
    result = json.loads(capsys.readouterr().out)
    directory = tmp_path / f"plan-{result['plan_id'][:20]}"
    assert directory.is_dir()
    assert {item.name for item in directory.iterdir()} == {
        "corpus-plan.json",
        "dart-query-plan.jsonl",
        "fsc-date-plan.jsonl",
        "plan-manifest.json",
    }
