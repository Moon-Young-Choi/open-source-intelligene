from __future__ import annotations

import hashlib
from decimal import Decimal

import pytest
import torch
from torch import nn

from open_source_intelligene.document import BlockKind
from open_source_intelligene.evaluation import EvaluationPartition
from open_source_intelligene.models import (
    ComponentRevision,
    DocumentBlockModelInput,
    DocumentModelInput,
    EncoderState,
    MARKET_CHANNELS_V1,
    MarketModelInput,
    MarketSessionModelInput,
    ModelContractError,
)
from open_source_intelligene.models.torch_components import (
    CrossModalFusion,
    DisclosureMarketModel,
    InputConditionedSlotAllocator,
    ProbabilisticPathDecoder,
)
from open_source_intelligene.models.training import (
    FoldTrainingConfig,
    ModelTrainingBatch,
    train_one_fold,
)


REVISION = ComponentRevision(
    component="training-test",
    repository="https://example.invalid/training-test.git",
    source_revision="c" * 40,
    license_id="Apache-2.0",
)


class SmallEncoder(nn.Module):
    def __init__(self, positions: int, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.states = nn.Parameter(torch.randn(1, positions, hidden_size) * 0.1)

    def encode(self, inputs: tuple[object, ...]) -> EncoderState[torch.Tensor]:
        states = self.states.expand(len(inputs), -1, -1)
        mask = torch.ones(states.shape[:2], dtype=torch.bool)
        return EncoderState(states, mask, self.hidden_size, REVISION)


def _document() -> DocumentModelInput:
    return DocumentModelInput(
        blocks=(
            DocumentBlockModelInput(
                source_entry="doc.html",
                entry_index=0,
                block_index=0,
                kind=BlockKind.PARAGRAPH,
                text="synthetic",
                dom_path="/html/body/p[1]",
                path_namespace="html",
                table_id=None,
                parent_table_id=None,
                row_index=None,
                column_index=None,
                rowspan=None,
                colspan=None,
                cell_tag=None,
            ),
        )
    )


def _market() -> MarketModelInput:
    values = tuple(Decimal(index + 1) for index in range(len(MARKET_CHANNELS_V1)))
    return MarketModelInput(
        sessions=(
            MarketSessionModelInput(
                values=values,
                observed_mask=(True,) * len(values),
            ),
        )
    )


def _model() -> DisclosureMarketModel:
    return DisclosureMarketModel(
        document_encoder=SmallEncoder(positions=2, hidden_size=4),
        market_encoder=SmallEncoder(positions=3, hidden_size=4),
        slot_allocator=InputConditionedSlotAllocator(
            hidden_size=4,
            k_max=2,
            n_heads=2,
            revision=REVISION,
        ),
        fusion=CrossModalFusion(
            document_hidden_size=4,
            market_hidden_size=4,
            fusion_hidden_size=4,
            n_heads=2,
        ),
        decoder=ProbabilisticPathDecoder(hidden_size=4, horizons=(1, 3, 5)),
    )


def _batch(partition: EvaluationPartition) -> ModelTrainingBatch:
    return ModelTrainingBatch(
        documents=(_document(), _document()),
        markets=(_market(), _market()),
        targets=torch.tensor([[0.01, 0.02, 0.03], [-0.02, 0.01, 0.00]]),
        partition=partition,
    )


def test_fold_trainer_early_stops_and_restores_hashed_checkpoint() -> None:
    result = train_one_fold(
        _model,
        (_batch(EvaluationPartition.TRAIN),),
        (_batch(EvaluationPartition.VALIDATION),),
        FoldTrainingConfig(
            seed=1729,
            maximum_epochs=4,
            learning_rate=0.01,
            weight_decay=0.0,
            gradient_clip_norm=1.0,
            early_stopping_patience=1,
            sparsity_coefficient=0.01,
            diversity_coefficient=0.01,
        ),
    )

    assert 0 <= result.best_epoch < len(result.history) <= 4
    assert result.best_validation_nll == min(
        record.validation_nll for record in result.history
    )
    assert result.checkpoint_sha256 == hashlib.sha256(result.checkpoint_bytes).hexdigest()
    assert len(result.checkpoint_bytes) > 0


def test_fold_trainer_seeds_before_model_construction() -> None:
    config = FoldTrainingConfig(
        seed=1729,
        maximum_epochs=2,
        learning_rate=0.01,
        weight_decay=0.0,
        gradient_clip_norm=1.0,
        early_stopping_patience=1,
        sparsity_coefficient=0.01,
        diversity_coefficient=0.01,
    )
    first = train_one_fold(
        _model,
        (_batch(EvaluationPartition.TRAIN),),
        (_batch(EvaluationPartition.VALIDATION),),
        config,
    )
    second = train_one_fold(
        _model,
        (_batch(EvaluationPartition.TRAIN),),
        (_batch(EvaluationPartition.VALIDATION),),
        config,
    )

    assert first.history == second.history
    assert first.checkpoint_sha256 == second.checkpoint_sha256
    assert first.checkpoint_bytes == second.checkpoint_bytes


def test_training_batch_rejects_final_test_partition() -> None:
    with pytest.raises(ModelContractError, match="final-test"):
        _batch(EvaluationPartition.TEST)
