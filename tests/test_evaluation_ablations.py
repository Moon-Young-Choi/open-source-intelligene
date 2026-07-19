from __future__ import annotations

import pytest

from open_source_intelligene.document import BlockKind
from open_source_intelligene.evaluation import (
    REQUIRED_ABLATIONS,
    AblationKind,
    AblationScore,
    EvaluationContractError,
    EvaluationPartition,
    compare_ablation_scores,
    remove_document_structure,
    required_ablation_plan,
    train_only_timing_derangement,
)
from open_source_intelligene.models import DocumentBlockModelInput, DocumentModelInput


def test_required_ablation_plan_and_timing_shuffle_are_deterministic() -> None:
    plan = required_ablation_plan("a" * 64, seed=1729)
    identifiers = tuple(f"{index:064x}" for index in range(8))

    first = train_only_timing_derangement(identifiers, seed=plan.seed)
    second = train_only_timing_derangement(identifiers, seed=plan.seed)

    assert tuple(spec.kind for spec in plan.specs) == REQUIRED_ABLATIONS
    assert len(plan.plan_id) == 64
    assert first == second
    assert {source for source, _ in first} == set(identifiers)
    assert {target for _, target in first} == set(identifiers)
    assert all(source != target for source, target in first)


def test_structure_ablation_keeps_text_but_neutralizes_native_fields() -> None:
    document = DocumentModelInput(
        blocks=(
            DocumentBlockModelInput(
                source_entry="document.html",
                entry_index=2,
                block_index=9,
                kind=BlockKind.TABLE_CELL,
                text="retained text",
                dom_path="/html/body/table[1]/tr[1]/td[1]",
                path_namespace="html",
                table_id="table-1",
                parent_table_id=None,
                row_index=0,
                column_index=0,
                rowspan=1,
                colspan=1,
                cell_tag="td",
            ),
        )
    )

    stripped = remove_document_structure(document)

    assert stripped.blocks[0].text == "retained text"
    assert stripped.blocks[0].kind is BlockKind.PARAGRAPH
    assert stripped.blocks[0].source_entry == "structure-removed"
    assert stripped.blocks[0].table_id is None
    assert stripped.blocks[0].row_index is None


def _score(kind: AblationKind, nll: float, direction: float) -> AblationScore:
    return AblationScore(
        kind=kind,
        fold_id="b" * 64,
        partition=EvaluationPartition.TEST,
        sample_count=20,
        gaussian_nll=nll,
        direction_accuracy=direction,
    )


def test_ablation_comparison_requires_same_sealed_test_support() -> None:
    scores = tuple(
        _score(kind, 0.5 + index * 0.1, 0.7 - index * 0.05)
        for index, kind in enumerate(REQUIRED_ABLATIONS)
    )

    deltas = compare_ablation_scores(scores)

    assert tuple(delta.kind for delta in deltas) == REQUIRED_ABLATIONS[1:]
    assert deltas[0].gaussian_nll_delta_from_full == pytest.approx(0.1)
    assert deltas[0].direction_accuracy_delta_from_full == pytest.approx(-0.05)


def test_ablation_comparison_rejects_validation_scores() -> None:
    score = AblationScore(
        kind=AblationKind.FULL,
        fold_id="b" * 64,
        partition=EvaluationPartition.VALIDATION,
        sample_count=20,
        gaussian_nll=0.5,
        direction_accuracy=0.7,
    )

    with pytest.raises(EvaluationContractError, match="sealed-test"):
        compare_ablation_scores((score,))
