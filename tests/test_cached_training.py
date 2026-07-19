from __future__ import annotations

import hashlib
from dataclasses import replace

import pytest
import torch
from safetensors.torch import load as load_safetensors

from open_source_intelligene.evaluation import EvaluationPartition
from open_source_intelligene.models.cached_model import CachedDisclosureMarketModel
from open_source_intelligene.models.cached_training import (
    CachedTrainingConfig,
    EncodedTrainingBatch,
    collate_encoded_training_batch,
    load_cached_head_checkpoint,
    train_cached_head,
)
from open_source_intelligene.models.contracts import ModelContractError
from open_source_intelligene.models.embedding_cache import CachedEmbedding
from open_source_intelligene.models.revisions import (
    KOBIGBIRD_REVISION,
    PATCHTST_REVISION,
)
from open_source_intelligene.models.torch_components import (
    CrossModalFusion,
    InputConditionedSlotAllocator,
    ProbabilisticPathDecoder,
)


def _embedding(index: int, *, document_positions: int = 3) -> CachedEmbedding:
    generator = torch.Generator().manual_seed(10_000 + index)
    return CachedEmbedding(
        observation_id=hashlib.sha256(f"observation-{index}".encode()).hexdigest(),
        embedding_cache_id="a" * 64,
        document_states=torch.randn(
            document_positions,
            4,
            generator=generator,
        ),
        document_valid_mask=torch.ones(document_positions, dtype=torch.bool),
        market_states=torch.randn(5, 4, generator=generator),
        market_valid_mask=torch.ones(5, dtype=torch.bool),
        document_revision=KOBIGBIRD_REVISION,
        market_revision=PATCHTST_REVISION,
    )


def _model() -> CachedDisclosureMarketModel:
    return CachedDisclosureMarketModel(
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


def _batches() -> tuple[EncodedTrainingBatch, EncodedTrainingBatch]:
    train = collate_encoded_training_batch(
        [_embedding(1, document_positions=2), _embedding(2, document_positions=4)],
        [[0.01, 0.02, 0.03], [-0.02, 0.01, 0.00]],
        partition=EvaluationPartition.TRAIN,
    )
    validation = collate_encoded_training_batch(
        [_embedding(3), _embedding(4)],
        [[0.00, 0.01, 0.02], [-0.01, 0.00, 0.01]],
        partition=EvaluationPartition.VALIDATION,
    )
    return train, validation


def _config(**overrides: object) -> CachedTrainingConfig:
    values: dict[str, object] = {
        "seed": 1729,
        "maximum_epochs": 8,
        "maximum_seconds": 30.0,
        "maximum_tensor_bytes_per_batch": 1_000_000,
        "learning_rate": 0.02,
        "weight_decay": 0.0,
        "gradient_clip_norm": 1.0,
        "early_stopping_patience": 8,
        "sparsity_coefficient": 0.01,
        "diversity_coefficient": 0.01,
    }
    values.update(overrides)
    return CachedTrainingConfig(**values)  # type: ignore[arg-type]


def test_cached_trainer_is_deterministic_and_checkpoint_is_head_only() -> None:
    train, validation = _batches()
    first = train_cached_head(
        _model,
        (train,),
        (validation,),
        _config(),
        embedding_cache_id="a" * 64,
    )
    second = train_cached_head(
        _model,
        (train,),
        (validation,),
        _config(),
        embedding_cache_id="a" * 64,
    )

    assert first.history == second.history
    assert first.checkpoint_bytes == second.checkpoint_bytes
    assert first.checkpoint_sha256 == second.checkpoint_sha256
    assert first.run_manifest.training_run_id == second.run_manifest.training_run_id
    assert first.history[-1].train_loss < first.history[0].train_loss
    tensors = load_safetensors(first.checkpoint_bytes)
    assert tensors
    assert all("encoder" not in name.lower() for name in tensors)
    assert all("kobigbird" not in name.lower() for name in tensors)
    assert all("patchtst" not in name.lower() for name in tensors)
    assert first.run_manifest.embedding_cache_id == "a" * 64
    assert first.run_manifest.trainable_parameter_count > 0


def test_cached_checkpoint_round_trip_restores_identical_prediction() -> None:
    train, validation = _batches()
    result = train_cached_head(
        _model,
        (train,),
        (validation,),
        _config(maximum_epochs=3),
        embedding_cache_id="a" * 64,
    )
    torch.manual_seed(1)
    first = _model().eval()
    torch.manual_seed(2)
    second = _model().eval()
    load_cached_head_checkpoint(first, result.checkpoint_bytes)
    load_cached_head_checkpoint(second, result.checkpoint_bytes)

    with torch.no_grad():
        first_output = first(validation.document_state, validation.market_state)
        second_output = second(validation.document_state, validation.market_state)

    assert torch.equal(first_output.forecast.mean, second_output.forecast.mean)
    assert torch.equal(first_output.forecast.scale_tril, second_output.forecast.scale_tril)


def test_cached_training_rejects_test_partition_tensor_budget_and_overlap() -> None:
    embeddings = [_embedding(5), _embedding(6)]
    with pytest.raises(ModelContractError, match="final-test"):
        collate_encoded_training_batch(
            embeddings,
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            partition=EvaluationPartition.TEST,
        )

    train, validation = _batches()
    with pytest.raises(ModelContractError, match="tensor-byte budget"):
        train_cached_head(
            _model,
            (train,),
            (validation,),
            _config(maximum_tensor_bytes_per_batch=1),
            embedding_cache_id="a" * 64,
        )

    with pytest.raises(ModelContractError, match="supports overlap"):
        overlap = collate_encoded_training_batch(
            [_embedding(1), _embedding(2)],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            partition=EvaluationPartition.VALIDATION,
        )
        train_cached_head(
            _model,
            (train,),
            (overlap,),
            _config(maximum_epochs=1),
            embedding_cache_id="a" * 64,
        )

    with pytest.raises(ModelContractError, match="mixes embedding caches"):
        collate_encoded_training_batch(
            [embeddings[0], replace(embeddings[1], embedding_cache_id="b" * 64)],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            partition=EvaluationPartition.TRAIN,
        )


def test_cached_training_fails_if_time_budget_expires_before_checkpoint() -> None:
    train, validation = _batches()

    with pytest.raises(ModelContractError, match="budget expired"):
        train_cached_head(
            _model,
            (train,),
            (validation,),
            _config(maximum_seconds=1e-12),
            embedding_cache_id="a" * 64,
        )
