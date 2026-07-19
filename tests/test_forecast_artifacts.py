from __future__ import annotations

import hashlib
import math
from decimal import Decimal
from typing import cast

import pytest
import torch
from safetensors.torch import save as save_safetensors

from open_source_intelligene.document import BlockKind
from open_source_intelligene.models import (
    ComponentRevision,
    DocumentBlockModelInput,
    DocumentModelInput,
    MARKET_CHANNELS_V1,
    MarketModelInput,
    MarketSessionModelInput,
    ModelContractError,
    ModelInputProvenance,
    ModelCodeFile,
    ModelCodeLock,
    PreparedModelExample,
    PretrainedWeightRevision,
)
from open_source_intelligene.models.provenance import (
    CheckpointManifest,
    SelectedExperimentManifest,
)
from open_source_intelligene.pit import ExecutionPathLabel
from open_source_intelligene.reporting import (
    ForecastArtifactWriter,
    ForecastEvidenceError,
    ReportOutputError,
    build_forecast_evidence_card,
)


def _prepared() -> PreparedModelExample:
    blocks = tuple(
        DocumentBlockModelInput(
            source_entry="document.html",
            entry_index=0,
            block_index=index,
            kind=BlockKind.PARAGRAPH,
            text=text,
            dom_path=f"/html/body/p[{index + 1}]",
            path_namespace="html",
            table_id=None,
            parent_table_id=None,
            row_index=None,
            column_index=None,
            rowspan=None,
            colspan=None,
            cell_tag=None,
        )
        for index, text in enumerate(("private source text one", "private source text two"))
    )
    session_values = tuple(
        Decimal(index + 1) for index in range(len(MARKET_CHANNELS_V1))
    )
    market = MarketModelInput(
        sessions=tuple(
            MarketSessionModelInput(
                values=session_values,
                observed_mask=(True,) * len(session_values),
            )
            for _ in range(4)
        )
    )
    provenance = ModelInputProvenance(
        observation_id="1" * 64,
        source_lock_id="2" * 64,
        build_spec_id="3" * 64,
        calendar_fingerprint="4" * 64,
        rcept_no="20240105000001",
        archive_sha256="5" * 64,
        entries_artifact_sha256="6" * 64,
        blocks_artifact_sha256="7" * 64,
        context_dates=("2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"),
        context_available_at=(
            "2024-01-02T13:00:00+09:00",
            "2024-01-03T13:00:00+09:00",
            "2024-01-04T13:00:00+09:00",
            "2024-01-05T13:00:00+09:00",
        ),
        entry_at="2024-01-08T09:00:00+09:00",
    )
    return PreparedModelExample(
        document=DocumentModelInput(blocks=blocks),
        market=market,
        label=cast(ExecutionPathLabel, object()),
        provenance=provenance,
    )


def _code_lock() -> ModelCodeLock:
    return ModelCodeLock(
        files=(
            ModelCodeFile(
                relative_path="src/open_source_intelligene/models/test.py",
                sha256="c" * 64,
                byte_count=10,
            ),
        )
    )


def _experiment() -> SelectedExperimentManifest:
    component = ComponentRevision(
        component="test",
        repository="https://example.invalid/test.git",
        source_revision="a" * 40,
        license_id="Apache-2.0",
    )
    weights = PretrainedWeightRevision(model_id="local/test", revision="b" * 40)
    return SelectedExperimentManifest(
        source_lock_ids=("2" * 64,),
        dataset_build_ids=("8" * 64,),
        walk_forward_plan_id="9" * 64,
        selection_id="a" * 64,
        selected_candidate_id="b" * 64,
        main_model_code_sha256=_code_lock().tree_sha256,
        component_revisions=(component,),
        weight_revisions=(weights,),
        training_fold_ids=("d" * 64,),
        seed=1729,
        horizons=(1, 3, 5),
        k_max=2,
        gate_reporting_threshold=0.5,
        sparsity_coefficient=0.01,
        diversity_coefficient=0.02,
        configuration_json="{}",
    )


def _card_and_checkpoint() -> tuple[object, CheckpointManifest, bytes]:
    experiment = _experiment()
    checkpoint_bytes = save_safetensors({"weight": torch.zeros(1)})
    checkpoint = CheckpointManifest.from_checkpoint(
        experiment,
        checkpoint_bytes,
        best_epoch=2,
        best_validation_nll=0.4,
        framework_versions=(
            ("numpy", "2.2.6"),
            ("pytorch", "2.7.0"),
            ("transformers", "4.57.1"),
        ),
    )
    market_row = tuple([1 / 48] * 48)
    card = build_forecast_evidence_card(
        _prepared(),
        experiment,
        checkpoint,
        calibration_id="e" * 64,
        means=(0.01, 0.02, 0.03),
        scale_tril=((0.10, 0.0, 0.0), (0.01, 0.20, 0.0), (0.02, 0.03, 0.30)),
        gate_weights=(0.7, 0.2),
        source_attention=((0.8, 0.2), (0.1, 0.9)),
        market_attention=(market_row, market_row),
        patch_length=2,
        patch_stride=1,
        evidence_limit=3,
    )
    return card, checkpoint, checkpoint_bytes


def test_forecast_card_links_source_model_gate_and_attention_without_raw_text() -> None:
    card, checkpoint, _ = _card_and_checkpoint()

    assert len(card.forecast_id) == 64
    assert card.checkpoint_sha256 == checkpoint.checkpoint_sha256
    assert card.gate_profile.active_slot_indices == (0,)
    assert len(card.document_evidence) == 2
    assert card.document_evidence[0].text_sha256 == hashlib.sha256(
        b"private source text one"
    ).hexdigest()
    assert not hasattr(card.document_evidence[0], "text")
    assert len(card.market_evidence) == 3
    assert card.context_available_through == "2024-01-05T13:00:00+09:00"


def test_forecast_artifact_writer_is_byte_identical_and_rejects_drift(tmp_path) -> None:
    card, checkpoint, checkpoint_bytes = _card_and_checkpoint()
    experiment = _experiment()
    writer = ForecastArtifactWriter(tmp_path)

    first = writer.write(experiment, checkpoint, checkpoint_bytes, (card,), _code_lock())
    first_bytes = {path.name: path.read_bytes() for path in first.directory.iterdir()}
    second = writer.write(experiment, checkpoint, checkpoint_bytes, (card,), _code_lock())
    second_bytes = {path.name: path.read_bytes() for path in second.directory.iterdir()}

    assert first.report_id == second.report_id
    assert first_bytes == second_bytes
    assert set(first_bytes) == {
        "experiment-manifest.json",
        "checkpoint-manifest.json",
        "model-code-lock.json",
        "model.safetensors",
        "forecast-cards.jsonl",
        "report-manifest.json",
    }
    (first.directory / "forecast-cards.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ReportOutputError, match="differs"):
        writer.write(experiment, checkpoint, checkpoint_bytes, (card,), _code_lock())


def test_forecast_card_rejects_nonfinite_distribution_or_attention() -> None:
    experiment = _experiment()
    checkpoint_bytes = save_safetensors({"weight": torch.zeros(1)})
    checkpoint = CheckpointManifest.from_checkpoint(
        experiment,
        checkpoint_bytes,
        best_epoch=2,
        best_validation_nll=0.4,
        framework_versions=(("pytorch", "2.7.0"),),
    )
    market_row = tuple([1 / 48] * 48)
    kwargs = {
        "prepared": _prepared(),
        "experiment": experiment,
        "checkpoint": checkpoint,
        "calibration_id": "e" * 64,
        "scale_tril": ((0.10, 0.0, 0.0), (0.01, 0.20, 0.0), (0.02, 0.03, 0.30)),
        "gate_weights": (0.7, 0.2),
        "source_attention": ((0.8, 0.2), (0.1, 0.9)),
        "market_attention": (market_row, market_row),
        "patch_length": 2,
        "patch_stride": 1,
    }

    with pytest.raises(ForecastEvidenceError, match="finite"):
        build_forecast_evidence_card(means=(math.nan, 0.0, 0.0), **kwargs)
    with pytest.raises(ForecastEvidenceError, match="finite"):
        build_forecast_evidence_card(
            means=(0.0, 0.0, 0.0),
            source_attention=((math.nan, 0.0), (0.0, 1.0)),
            **{key: value for key, value in kwargs.items() if key != "source_attention"},
        )


def test_checkpoint_manifest_rejects_non_safetensors_bytes() -> None:
    with pytest.raises(ModelContractError, match="valid safetensors"):
        CheckpointManifest.from_checkpoint(
            _experiment(),
            b"not a safetensors checkpoint",
            best_epoch=0,
            best_validation_nll=1.0,
            framework_versions=(("pytorch", "2.7.0"),),
        )
