from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from open_source_intelligene.ingestion.models import DisclosureRecord
from open_source_intelligene.interview import InterviewPlanError, InterviewSlicePlanV1


PLAN_PATH = Path("configs/interview-research-slice.json")


def _plan() -> InterviewSlicePlanV1:
    return InterviewSlicePlanV1.from_bytes(PLAN_PATH.read_bytes())


def _record(
    *, receipt_date: date, issuer_number: int, receipt_suffix: int, listed: bool = True
) -> DisclosureRecord:
    return DisclosureRecord(
        rcept_no=f"{receipt_date:%Y%m%d}{receipt_suffix:06d}",
        receipt_date=receipt_date,
        corp_code=f"{issuer_number:08d}",
        corp_name=f"issuer-{issuer_number}",
        stock_code=f"{issuer_number % 1_000_000:06d}" if listed else None,
        report_name="fixed-synthetic-report",
        corporate_class="Y" if issuer_number % 2 else "K",
        filer_name=None,
        remarks=None,
    )


def test_checked_in_interview_plan_is_canonical_and_bounded() -> None:
    content = PLAN_PATH.read_bytes()
    plan = InterviewSlicePlanV1.from_bytes(content)

    assert plan.canonical_bytes() == content
    assert plan.plan_id == "a6d2007505dfab90146c4fb3ac8b1a1e4e0130570658a56fd33bc315dd366a33"
    assert len(plan.dart_queries()) == 2
    assert len(plan.fsc_dates()) == 93
    assert plan.selection.maximum_selected_documents == 100
    assert plan.entry_partition(date(2023, 12, 19)) == "validation"
    assert plan.receipt_partition(date(2023, 12, 30)) is None


def test_interview_sampling_is_seeded_listed_and_partition_bounded() -> None:
    plan = _plan()
    records: list[DisclosureRecord] = []
    suffix = 1
    partition_sources = (
        (date(2023, 12, 4), range(1, 16)),
        (date(2023, 12, 18), range(101, 107)),
        (date(2024, 1, 2), range(201, 207)),
    )
    for receipt_date, issuers in partition_sources:
        for issuer in issuers:
            for _ in range(6):
                records.append(
                    _record(
                        receipt_date=receipt_date,
                        issuer_number=issuer,
                        receipt_suffix=suffix,
                    )
                )
                suffix += 1
    records.append(
        _record(
            receipt_date=date(2023, 12, 4),
            issuer_number=999,
            receipt_suffix=suffix,
            listed=False,
        )
    )

    selected = plan.select_disclosures(tuple(reversed(records)))
    repeated = plan.select_disclosures(records)

    assert [item.rcept_no for item in selected] == [item.rcept_no for item in repeated]
    assert len(selected) == 100
    assert len({item.corp_code for item in selected}) == 20
    assert all(item.stock_code is not None for item in selected)
    assert all(plan.receipt_partition(item.receipt_date) is not None for item in selected)
    assert max(
        sum(
            other.corp_code == item.corp_code
            and plan.receipt_partition(other.receipt_date)
            == plan.receipt_partition(item.receipt_date)
            for other in selected
        )
        for item in selected
    ) == 5


def test_interview_sampling_keeps_issuer_partitions_disjoint_and_fails_underquota() -> None:
    plan = _plan()
    records: list[DisclosureRecord] = []
    suffix = 1
    for receipt_date, issuers in (
        (date(2023, 12, 4), range(1, 14)),
        (date(2023, 12, 18), range(101, 106)),
        (date(2024, 1, 2), range(201, 206)),
    ):
        for issuer in issuers:
            records.append(
                _record(
                    receipt_date=receipt_date,
                    issuer_number=issuer,
                    receipt_suffix=suffix,
                )
            )
            suffix += 1
    first = plan.select_disclosures(records)
    train_issuer = next(
        item.corp_code
        for item in first
        if plan.receipt_partition(item.receipt_date) == "train"
    )
    records.append(
        DisclosureRecord(
            rcept_no=f"20231218{suffix:06d}",
            receipt_date=date(2023, 12, 18),
            corp_code=train_issuer,
            corp_name="repeated-issuer",
            stock_code="999999",
            report_name="fixed-synthetic-report",
            corporate_class="Y",
            filer_name=None,
            remarks=None,
        )
    )

    selected = plan.select_disclosures(tuple(reversed(records)))
    by_partition = {
        name: {
            item.corp_code
            for item in selected
            if plan.receipt_partition(item.receipt_date) == name
        }
        for name in ("train", "validation", "test")
    }
    assert len(by_partition["train"]) == 12
    assert len(by_partition["validation"]) == 4
    assert len(by_partition["test"]) == 4
    assert not (by_partition["train"] & by_partition["validation"])
    assert not (by_partition["train"] & by_partition["test"])
    assert not (by_partition["validation"] & by_partition["test"])

    with pytest.raises(InterviewPlanError, match="issuer quota"):
        plan.select_disclosures(tuple(item for item in records if item.receipt_date.year == 2023))


def test_interview_plan_rejects_id_drift_and_json_floats() -> None:
    mapping = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    mapping["budget"]["maximum_raw_bytes"] += 1
    drifted = (json.dumps(mapping, separators=(",", ":")) + "\n").encode()
    with pytest.raises(InterviewPlanError, match="plan ID"):
        InterviewSlicePlanV1.from_bytes(drifted)

    floating = PLAN_PATH.read_bytes().replace(b'"batch_size":4', b'"batch_size":4.0')
    with pytest.raises(InterviewPlanError, match="Floating-point"):
        InterviewSlicePlanV1.from_bytes(floating)
