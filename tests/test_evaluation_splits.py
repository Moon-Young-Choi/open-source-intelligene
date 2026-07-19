from __future__ import annotations

import pytest

from open_source_intelligene.evaluation import (
    CandidateScore,
    CorrectionFamilyAssignment,
    CorrectionFamilyRegistry,
    EvaluationContractError,
    EvaluationPartition,
    ModelCandidate,
    SelectionPolicy,
    TemporalSample,
    WalkForwardConfig,
    build_walk_forward_plan,
    select_candidate,
)


def _sample(index: int, *, family: str | None = None) -> TemporalSample:
    return TemporalSample(
        observation_id=f"{index:064x}",
        correction_family_id=family or f"family-{index}",
        entry_session_index=index,
        label_end_session_index=index + 2,
    )


def test_walk_forward_applies_label_purge_embargo_and_family_isolation() -> None:
    samples = [_sample(index) for index in range(40)]
    samples[0] = _sample(0, family="correction-family")
    samples[16] = _sample(16, family="correction-family")

    plan = build_walk_forward_plan(
        tuple(samples),
        WalkForwardConfig(
            minimum_train_sessions=10,
            validation_sessions=4,
            test_sessions=3,
            step_sessions=5,
            purge_sessions=2,
            embargo_sessions=2,
        ),
    )

    first = plan.folds[0]
    assert first.validation_start_session == 10
    assert first.validation_end_session == 13
    assert first.test_start_session == 16
    assert first.test_end_session == 18
    assert first.purged_train_count == 4
    assert first.family_excluded_count == 1
    assert _sample(0, family="correction-family").observation_id not in first.train
    assert _sample(16, family="correction-family").observation_id in first.test
    assert len(plan.plan_id) == 64


def _candidate(k_max: int) -> ModelCandidate:
    return ModelCandidate(
        k_max=k_max,
        gate_parameterization="sigmoid-cross-attention/v1",
        sparsity_coefficient=0.01,
        diversity_coefficient=0.02,
        patch_length=12,
        patch_stride=6,
        configuration_json="{}",
    )


def _score(
    candidate: ModelCandidate,
    fold_marker: str,
    nll: float,
    *,
    partition: EvaluationPartition = EvaluationPartition.VALIDATION,
    sample_count: int = 10,
) -> CandidateScore:
    return CandidateScore(
        candidate_id=candidate.candidate_id,
        fold_id=fold_marker * 64,
        partition=partition,
        sample_count=sample_count,
        negative_log_likelihood=nll,
        calibration_error=0.1,
        compute_units=float(candidate.k_max),
    )


def test_selector_uses_identical_validation_folds_and_selects_k_max() -> None:
    small = _candidate(2)
    large = _candidate(4)

    result = select_candidate(
        (small, large),
        (
            _score(small, "a", 0.8),
            _score(small, "b", 0.9),
            _score(large, "a", 0.7),
            _score(large, "b", 0.6),
        ),
        SelectionPolicy(calibration_weight=0.5, log_compute_weight=0.01),
    )

    assert result.selected_candidate_id == large.candidate_id
    assert result.selected_k_max == 4
    assert len(result.selection_id) == 64


def test_selector_rejects_final_test_metrics() -> None:
    candidate = _candidate(2)

    with pytest.raises(EvaluationContractError, match="validation scores only"):
        select_candidate(
            (candidate,),
            (_score(candidate, "a", 0.5, partition=EvaluationPartition.TEST),),
        )


def test_selector_rejects_unequal_fold_sets() -> None:
    small = _candidate(2)
    large = _candidate(4)

    with pytest.raises(EvaluationContractError, match="identical validation folds"):
        select_candidate(
            (small, large),
            (
                _score(small, "a", 0.8),
                _score(small, "b", 0.9),
                _score(large, "a", 0.7),
            ),
        )


def test_selector_rejects_unequal_fold_sample_counts() -> None:
    small = _candidate(2)
    large = _candidate(4)

    with pytest.raises(EvaluationContractError, match="identical validation support"):
        select_candidate(
            (small, large),
            (
                _score(small, "a", 0.8, sample_count=10),
                _score(large, "a", 0.7, sample_count=11),
            ),
        )


def test_correction_family_registry_is_exact_and_fails_on_missing_receipt() -> None:
    registry = CorrectionFamilyRegistry(
        lineage_source_sha256="c" * 64,
        derivation_policy_id="source-linked-receipt-family/v1",
        assignments=(
            CorrectionFamilyAssignment("20240101000001", "d" * 64),
            CorrectionFamilyAssignment("20240102000001", "d" * 64),
        ),
    )

    assert registry.family_for("20240102000001") == "d" * 64
    assert len(registry.registry_id) == 64
    with pytest.raises(EvaluationContractError, match="missing"):
        registry.family_for("20240103000001")
