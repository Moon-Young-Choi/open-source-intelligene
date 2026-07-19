from __future__ import annotations

import os
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from open_source_intelligene.document import BlockKind
from open_source_intelligene.models import (
    ComponentRevision,
    DocumentBlockModelInput,
    DocumentModelInput,
    EncoderState,
    MARKET_CHANNELS_V1,
    MarketModelInput,
    MarketSessionModelInput,
    ModelContractError,
    PretrainedWeightRevision,
)
from open_source_intelligene.models.kobigbird_adapter import (
    KoBigBirdAdapterConfig,
    KoBigBirdDocumentEncoder,
)
from open_source_intelligene.models.patchtst_adapter import (
    PatchTSTAdapterConfig,
    PatchTSTMarketEncoder,
)
from open_source_intelligene.models.torch_components import (
    CrossModalFusion,
    DisclosureMarketModel,
    InputConditionedSlotAllocator,
    ProbabilisticPathDecoder,
)


REVISION = ComponentRevision(
    component="test component",
    repository="https://example.invalid/test.git",
    source_revision="a" * 40,
    license_id="Apache-2.0",
)


def _document() -> DocumentModelInput:
    blocks = []
    for index, text in enumerate(("공시 본문", "표 안의 값")):
        blocks.append(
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
        )
    return DocumentModelInput(blocks=tuple(blocks))


def _market(length: int) -> MarketModelInput:
    sessions = []
    for index in range(length):
        values = (
            Decimal(100 + index),
            Decimal(105 + index),
            Decimal(95 + index),
            Decimal(102 + index),
            1000 + index,
            Decimal(100_000 + index),
            Decimal(1_000_000 + index),
            10_000 + index,
        )
        sessions.append(
            MarketSessionModelInput(
                values=values,
                observed_mask=(True,) * len(MARKET_CHANNELS_V1),
            )
        )
    return MarketModelInput(sessions=tuple(sessions))


def _zero_market(length: int, *, observed: bool) -> MarketModelInput:
    sessions = tuple(
        MarketSessionModelInput(
            values=tuple(
                Decimal(0) if observed else None for _ in MARKET_CHANNELS_V1
            ),
            observed_mask=(observed,) * len(MARKET_CHANNELS_V1),
        )
        for _ in range(length)
    )
    return MarketModelInput(sessions=sessions)


class TinyTokenizer:
    pad_token_id = 0

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return [(ord(character) % 250) + 3 for character in text]

    def num_special_tokens_to_add(self, *, pair: bool) -> int:
        assert not pair
        return 2

    def prepare_for_model(
        self,
        ids: list[int],
        *,
        add_special_tokens: bool,
        padding: bool,
        truncation: bool,
        return_attention_mask: bool,
        return_special_tokens_mask: bool,
    ) -> dict[str, list[int]]:
        assert add_special_tokens and not padding and not truncation
        assert return_attention_mask and return_special_tokens_mask
        return {
            "input_ids": [1, *ids, 2],
            "attention_mask": [1] * (len(ids) + 2),
            "special_tokens_mask": [1, *([0] * len(ids)), 1],
        }


class TinyBigBird(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(max_position_embeddings=64)
        self.embedding = nn.Embedding(256, 8)

    def forward(self, *, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> object:
        assert input_ids.shape == attention_mask.shape
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


def test_kobigbird_adapter_restores_all_block_states_and_gradients() -> None:
    encoder = KoBigBirdDocumentEncoder(
        tokenizer=TinyTokenizer(),
        model=TinyBigBird(),
        weights=PretrainedWeightRevision(model_id="local/test", revision="b" * 40),
        config=KoBigBirdAdapterConfig(
            chunk_length=32,
            max_chunks=None,
            inference_chunk_batch_size=3,
        ),
    )

    state = encoder.encode((_document(),))

    assert state.states.shape == (1, 2, 8)
    assert state.valid_mask.tolist() == [[True, True]]
    state.states.sum().backward()
    assert encoder.model.embedding.weight.grad is not None


def test_patchtst_adapter_exposes_pinned_pre_head_states() -> None:
    workspace_root = Path(__file__).resolve().parents[2]
    fork_root = Path(
        os.environ.get(
            "OPEN_SOURCE_INTELLIGENE_PATCHTST_FORK_ROOT",
            workspace_root / "forks" / "PatchTST",
        )
    )
    if not fork_root.is_dir():
        pytest.skip("Pinned adjacent PatchTST fork is not present in this clean clone")
    encoder = PatchTSTMarketEncoder.from_adjacent_fork(
        fork_root,
        config=PatchTSTAdapterConfig(
            context_sessions=6,
            patch_length=3,
            stride=2,
            d_model=8,
            n_heads=2,
            n_layers=1,
            d_ff=16,
            dropout=0.0,
        ),
    )

    state = encoder.encode((_market(6),))

    assert state.states.ndim == 3
    assert state.states.shape[0] == 1
    assert state.states.shape[-1] == 8
    assert state.valid_mask.all()
    state.states.sum().backward()
    assert any(parameter.grad is not None for parameter in encoder.parameters())

    missingness_state = encoder.encode(
        (_zero_market(6, observed=True), _zero_market(6, observed=False))
    )
    assert not torch.equal(missingness_state.states[0], missingness_state.states[1])


class FixedEncoder(nn.Module):
    def __init__(self, *, positions: int, hidden_size: int) -> None:
        super().__init__()
        self.positions = positions
        self.hidden_size = hidden_size
        self.value = nn.Parameter(torch.randn(1, positions, hidden_size))

    def encode(self, inputs: tuple[object, ...]) -> EncoderState[torch.Tensor]:
        states = self.value.expand(len(inputs), -1, -1)
        mask = torch.ones(states.shape[:2], dtype=torch.bool, device=states.device)
        return EncoderState(
            states=states,
            valid_mask=mask,
            hidden_size=self.hidden_size,
            revision=REVISION,
        )


def test_dynamic_slots_fusion_and_correlated_decoder_train_end_to_end() -> None:
    document_encoder = FixedEncoder(positions=4, hidden_size=8)
    market_encoder = FixedEncoder(positions=6, hidden_size=6)
    allocator = InputConditionedSlotAllocator(
        hidden_size=8,
        k_max=3,
        n_heads=2,
        revision=REVISION,
    )
    model = DisclosureMarketModel(
        document_encoder=document_encoder,
        market_encoder=market_encoder,
        slot_allocator=allocator,
        fusion=CrossModalFusion(
            document_hidden_size=8,
            market_hidden_size=6,
            fusion_hidden_size=10,
            n_heads=2,
        ),
        decoder=ProbabilisticPathDecoder(hidden_size=10, horizons=(1, 3, 5)),
    )

    output = model((_document(), _document()), (_market(1), _market(1)))
    target = torch.tensor([[0.01, 0.02, -0.01], [-0.02, 0.01, 0.03]])
    loss = model.loss(
        output,
        target,
        sparsity_coefficient=0.01,
        diversity_coefficient=0.02,
    )
    loss.backward()

    assert output.slots.slots.shape == (2, 3, 8)
    assert output.slots.gate_weights.shape == (2, 3)
    assert torch.all((output.slots.gate_weights > 0) & (output.slots.gate_weights < 1))
    assert output.slots.source_attention is not None
    assert output.slots.source_attention.shape == (2, 3, 4)
    assert output.fusion.states.shape == (2, 10)
    assert output.fusion.slot_market_attention.shape == (2, 3, 6)
    assert output.forecast.mean.shape == (2, 3)
    assert output.forecast.scale_tril.shape == (2, 3, 3)
    assert torch.all(torch.diagonal(output.forecast.scale_tril, dim1=-2, dim2=-1) > 0)
    assert output.forecast.sample(7).shape == (2, 7, 3)
    assert torch.isfinite(loss)
    assert allocator.slot_queries.grad is not None


def test_decoder_rejects_target_shape_mismatch() -> None:
    decoder = ProbabilisticPathDecoder(hidden_size=4, horizons=(1, 3, 5))
    fusion = SimpleNamespace(states=torch.zeros(1, 4))
    forecast = decoder(fusion)

    with pytest.raises(ModelContractError, match="target shape"):
        forecast.negative_log_likelihood(torch.zeros(1, 2))
