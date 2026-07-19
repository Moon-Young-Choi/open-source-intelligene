from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import pytest
import torch
from torch import nn

from open_source_intelligene.evaluation.selection import EvaluationPartition
from open_source_intelligene.interview.evaluation import ForecastPartition
from open_source_intelligene.interview.predictions import (
    EncodedInferenceBatch,
    InterviewPredictionArtifactReader,
    InterviewPredictionArtifactWriter,
    InterviewPredictionError,
    PredictionArtifactIdentity,
    collate_encoded_inference_batch,
    predict_cached_irvs5,
)
from open_source_intelligene.models.cached_model import CachedDisclosureMarketModel
from open_source_intelligene.models.cached_training import (
    CachedTrainingConfig,
    collate_encoded_training_batch,
    train_cached_head,
)
from open_source_intelligene.models.contracts import ModelContractError
from open_source_intelligene.models.embedding_cache import CachedEmbedding
from open_source_intelligene.models.revisions import KOBIGBIRD_REVISION, PATCHTST_REVISION
from open_source_intelligene.models.torch_components import (
    CrossModalFusion,
    InputConditionedSlotAllocator,
    ProbabilisticPathDecoder,
)


def _observation_id(index: int) -> str:
    return hashlib.sha256(f"prediction-observation-{index}".encode()).hexdigest()


def _embedding(index: int, *, cache_id: str = "a" * 64) -> CachedEmbedding:
    generator = torch.Generator().manual_seed(20_000 + index)
    document_positions = 2 + index % 3
    return CachedEmbedding(
        observation_id=_observation_id(index),
        embedding_cache_id=cache_id,
        document_states=torch.randn(document_positions, 4, generator=generator),
        document_valid_mask=torch.ones(document_positions, dtype=torch.bool),
        market_states=torch.randn(5, 4, generator=generator),
        market_valid_mask=torch.ones(5, dtype=torch.bool),
        document_revision=KOBIGBIRD_REVISION,
        market_revision=PATCHTST_REVISION,
    )


def _batch(
    indices: tuple[int, ...],
    partition: EvaluationPartition,
    *,
    cache_id: str = "a" * 64,
    horizons: tuple[int, ...] = (1, 3, 5),
) -> EncodedInferenceBatch:
    targets = [[index / 100.0 + horizon / 1000.0 for horizon in horizons] for index in indices]
    return collate_encoded_inference_batch(
        [_embedding(index, cache_id=cache_id) for index in indices],
        targets,
        horizons=horizons,
        partition=partition,
    )


class _RecordingHead(CachedDisclosureMarketModel):
    def __init__(self) -> None:
        super().__init__(
            slot_allocator=InputConditionedSlotAllocator(
                hidden_size=4,
                k_max=2,
                n_heads=2,
                revision=KOBIGBIRD_REVISION,
            ),
            fusion=CrossModalFusion(
                document_hidden_size=4,
                market_hidden_size=4,
                fusion_hidden_size=4,
                n_heads=2,
            ),
            decoder=ProbabilisticPathDecoder(hidden_size=4, horizons=(1, 3, 5)),
        )
        self.inference_calls: list[tuple[bool, bool]] = []

    def forward(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        self.inference_calls.append((torch.is_inference_mode_enabled(), self.training))
        return super().forward(*args, **kwargs)


def _inputs() -> tuple[
    tuple[EncodedInferenceBatch, ...],
    tuple[EncodedInferenceBatch, ...],
    tuple[EncodedInferenceBatch, ...],
]:
    return (
        (
            _batch((1, 2), EvaluationPartition.TRAIN),
            _batch((3,), EvaluationPartition.TRAIN),
        ),
        (_batch((4, 5), EvaluationPartition.VALIDATION),),
        (_batch((6, 7), EvaluationPartition.TEST),),
    )


def _prediction_set():
    torch.manual_seed(1729)
    model = _RecordingHead().train()
    train, validation, test = _inputs()
    return model, predict_cached_irvs5(
        model,
        train_batches=train,
        validation_batches=validation,
        test_batches=test,
    )


def _identity() -> PredictionArtifactIdentity:
    return PredictionArtifactIdentity(
        plan_id="1" * 64,
        dataset_manifest_sha256="2" * 64,
        fixed_split_id="3" * 64,
        lineage_lock_id="4" * 64,
        embedding_cache_id="a" * 64,
        training_run_id="5" * 64,
        checkpoint_sha256="6" * 64,
    )


def test_prediction_boundary_preserves_rows_and_uses_inference_mode() -> None:
    model, predictions = _prediction_set()

    assert not model.training
    assert model.inference_calls and set(model.inference_calls) == {(True, False)}
    assert predictions.horizons == (1, 3, 5)
    assert predictions.train.observation_ids == tuple(_observation_id(index) for index in (1, 2, 3))
    assert predictions.validation.observation_ids == tuple(
        _observation_id(index) for index in (4, 5)
    )
    assert predictions.test.observation_ids == tuple(_observation_id(index) for index in (6, 7))
    assert predictions.train.partition is ForecastPartition.TRAIN
    assert predictions.validation.partition is ForecastPartition.VALIDATION
    assert predictions.test.partition is ForecastPartition.TEST
    for partition in (predictions.train, predictions.validation, predictions.test):
        assert len(partition.support_sha256) == 64
        assert len(partition.source_order_sha256) == 64
        assert all(len(row.model_mean) == 3 for row in partition.observations)
        assert all(len(row.model_scale_tril) == 3 for row in partition.observations)


def test_prediction_boundary_rejects_partition_cache_horizon_overlap_and_encoder_state() -> None:
    train, validation, test = _inputs()
    model = _RecordingHead()

    with pytest.raises(InterviewPredictionError, match="Expected train"):
        predict_cached_irvs5(
            model,
            train_batches=validation,
            validation_batches=validation,
            test_batches=test,
        )

    mixed_cache_test = (_batch((6, 7), EvaluationPartition.TEST, cache_id="b" * 64),)
    with pytest.raises(InterviewPredictionError, match="partitions mix embedding cache"):
        predict_cached_irvs5(
            model,
            train_batches=train,
            validation_batches=validation,
            test_batches=mixed_cache_test,
        )

    wrong_horizons = (_batch((6, 7), EvaluationPartition.TEST, horizons=(1, 5)),)
    with pytest.raises(InterviewPredictionError, match="horizons"):
        predict_cached_irvs5(
            model,
            train_batches=train,
            validation_batches=validation,
            test_batches=wrong_horizons,
        )

    overlap = (_batch((5, 6), EvaluationPartition.TEST),)
    with pytest.raises(InterviewPredictionError, match="overlap"):
        predict_cached_irvs5(
            model,
            train_batches=train,
            validation_batches=validation,
            test_batches=overlap,
        )

    model.kobigbird = nn.Linear(1, 1)
    with pytest.raises(InterviewPredictionError, match="head-only"):
        predict_cached_irvs5(
            model,
            train_batches=train,
            validation_batches=validation,
            test_batches=test,
        )


def test_prediction_boundary_rejects_duplicate_and_attached_rows() -> None:
    train, validation, test = _inputs()
    duplicate_train = (train[0], _batch((2, 3), EvaluationPartition.TRAIN))
    with pytest.raises(InterviewPredictionError, match="repeats an ID"):
        predict_cached_irvs5(
            _RecordingHead(),
            train_batches=duplicate_train,
            validation_batches=validation,
            test_batches=test,
        )

    attached = _batch((8,), EvaluationPartition.TRAIN)
    attached.document_state.states.requires_grad_(True)
    with pytest.raises(InterviewPredictionError, match="detached"):
        predict_cached_irvs5(
            _RecordingHead(),
            train_batches=(attached,),
            validation_batches=validation,
            test_batches=test,
        )


def test_inference_batch_type_does_not_weaken_training_test_firewall() -> None:
    embeddings = [_embedding(10), _embedding(11)]
    targets = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    with pytest.raises(ModelContractError, match="final-test"):
        collate_encoded_training_batch(
            embeddings,
            targets,
            partition=EvaluationPartition.TEST,
        )

    training_batch = collate_encoded_training_batch(
        embeddings,
        targets,
        partition=EvaluationPartition.TRAIN,
    )
    _, validation, test = _inputs()
    with pytest.raises(InterviewPredictionError, match="EncodedInferenceBatch"):
        predict_cached_irvs5(
            _RecordingHead(),
            train_batches=(training_batch,),  # type: ignore[arg-type]
            validation_batches=validation,
            test_batches=test,
        )

    inference_train, inference_validation, _ = _inputs()
    config = CachedTrainingConfig(
        seed=1729,
        maximum_epochs=1,
        maximum_seconds=1.0,
        maximum_tensor_bytes_per_batch=1_000_000,
        learning_rate=0.001,
        weight_decay=0.0,
        gradient_clip_norm=1.0,
        early_stopping_patience=0,
        sparsity_coefficient=0.0,
        diversity_coefficient=0.0,
    )
    with pytest.raises(ModelContractError, match="EncodedTrainingBatch"):
        train_cached_head(
            _RecordingHead,
            inference_train,  # type: ignore[arg-type]
            inference_validation,  # type: ignore[arg-type]
            config,
            embedding_cache_id="a" * 64,
        )


def test_prediction_artifact_is_canonical_immutable_strict_and_lineage_bound(tmp_path) -> None:
    _, predictions = _prediction_set()
    identity = _identity()
    writer = InterviewPredictionArtifactWriter(tmp_path)

    first = writer.write(predictions, identity)
    before = {path.name: path.read_bytes() for path in first.directory.iterdir()}
    second = writer.write(predictions, identity)
    restored = InterviewPredictionArtifactReader(first.directory).read(
        expected_identity=identity
    )

    assert first == second == restored
    assert before == {path.name: path.read_bytes() for path in first.directory.iterdir()}
    assert set(before) == {
        "prediction-identity.json",
        "prediction-manifest.json",
        "test-predictions.jsonl",
        "train-actuals.jsonl",
        "validation-predictions.jsonl",
    }
    manifest = json.loads(before["prediction-manifest.json"])
    assert manifest["identity_sha256"] == hashlib.sha256(
        before["prediction-identity.json"]
    ).hexdigest()
    assert [item["partition"] for item in manifest["supports"]] == [
        "train",
        "validation",
        "test",
    ]
    assert manifest["supports"][1]["support_sha256"] == predictions.validation.support_sha256
    assert restored.identity.training_run_id == "5" * 64
    assert restored.identity.checkpoint_sha256 == "6" * 64
    assert restored.validation.observation_ids == predictions.validation.observation_ids
    assert restored.test.observation_ids == predictions.test.observation_ids
    assert b"model_mean" not in before["train-actuals.jsonl"]
    assert b"model_scale_tril" not in before["train-actuals.jsonl"]
    assert b"provider" not in b"".join(before.values()).lower()


def test_prediction_artifact_reader_rejects_extra_or_corrupt_files(tmp_path) -> None:
    _, predictions = _prediction_set()
    artifact = InterviewPredictionArtifactWriter(tmp_path).write(predictions, _identity())
    extra = artifact.directory / "provider-row.json"
    extra.write_text("{}\n", encoding="utf-8")
    with pytest.raises(InterviewPredictionError, match="file set"):
        InterviewPredictionArtifactReader(artifact.directory).read()
    extra.unlink()

    validation_path = artifact.directory / "validation-predictions.jsonl"
    validation_path.write_bytes(validation_path.read_bytes() + b"{}\n")
    with pytest.raises(InterviewPredictionError, match="integrity failed"):
        InterviewPredictionArtifactReader(artifact.directory).read()


def test_prediction_artifact_rejects_identity_cache_mismatch(tmp_path) -> None:
    _, predictions = _prediction_set()
    with pytest.raises(InterviewPredictionError, match="cache IDs differ"):
        InterviewPredictionArtifactWriter(tmp_path).write(
            predictions,
            replace(_identity(), embedding_cache_id="f" * 64),
        )
