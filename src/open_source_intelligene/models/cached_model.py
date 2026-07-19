"""Head-only disclosure model for detached frozen-encoder embeddings."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .contracts import EncoderState, ModelContractError
from .torch_components import (
    CrossModalFusion,
    DisclosureMarketModel,
    DisclosureMarketModelOutput,
    InputConditionedSlotAllocator,
    ProbabilisticPathDecoder,
)


class CachedDisclosureMarketModel(nn.Module):
    """Train slots/fusion/decoder without owning or checkpointing an encoder."""

    def __init__(
        self,
        *,
        slot_allocator: InputConditionedSlotAllocator,
        fusion: CrossModalFusion,
        decoder: ProbabilisticPathDecoder,
    ) -> None:
        super().__init__()
        self.slot_allocator = slot_allocator
        self.fusion = fusion
        self.decoder = decoder

    def forward(
        self,
        document_state: EncoderState[Tensor],
        market_state: EncoderState[Tensor],
    ) -> DisclosureMarketModelOutput:
        if not isinstance(document_state.states, Tensor) or not isinstance(
            market_state.states, Tensor
        ):
            raise ModelContractError("Cached model requires torch encoder states")
        if document_state.states.shape[0] != market_state.states.shape[0]:
            raise ModelContractError("Cached document and market batches differ")
        if document_state.states.device != market_state.states.device:
            raise ModelContractError("Cached document and market devices differ")
        if document_state.states.requires_grad or market_state.states.requires_grad:
            raise ModelContractError("Cached encoder states must remain detached")
        slots = self.slot_allocator.allocate(document_state)
        fusion = self.fusion(slots, market_state)
        forecast = self.decoder(fusion)
        regularization = self.slot_allocator.regularization(slots)
        return DisclosureMarketModelOutput(
            forecast=forecast,
            slots=slots,
            fusion=fusion,
            regularization=regularization,
        )

    @staticmethod
    def loss(
        output: DisclosureMarketModelOutput,
        target: Tensor,
        *,
        sparsity_coefficient: float,
        diversity_coefficient: float,
    ) -> Tensor:
        return DisclosureMarketModel.loss(
            output,
            target,
            sparsity_coefficient=sparsity_coefficient,
            diversity_coefficient=diversity_coefficient,
        )

    @property
    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def assert_head_only_state(self) -> None:
        forbidden = ("document_encoder", "market_encoder", "kobigbird", "patchtst")
        names = tuple(self.state_dict())
        if not names or any(token in name.lower() for name in names for token in forbidden):
            raise ModelContractError("Cached model state contains an encoder parameter")
        if any(not torch.isfinite(tensor).all() for tensor in self.state_dict().values()):
            raise ModelContractError("Cached model state contains a non-finite tensor")
