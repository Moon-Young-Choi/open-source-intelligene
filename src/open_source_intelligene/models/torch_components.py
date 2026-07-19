"""Trainable dynamic-slot, fusion, and probabilistic decoder components."""

from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import Tensor, nn
from torch.nn import functional as functional

from .contracts import (
    ComponentRevision,
    DocumentModelInput,
    DynamicSlotState,
    EncoderState,
    MarketModelInput,
    ModelContractError,
)


@dataclass(frozen=True, slots=True)
class SlotRegularization:
    """Unweighted diagnostic terms; the training config owns coefficients."""

    sparsity: Tensor
    diversity: Tensor


@dataclass(frozen=True, slots=True)
class FusionState:
    """One fused observation state plus auditable cross-modal attention."""

    states: Tensor
    slot_market_attention: Tensor


@dataclass(frozen=True, slots=True)
class GaussianPathForecast:
    """Correlated Gaussian distribution over raw 1/3/5-session returns."""

    mean: Tensor
    scale_tril: Tensor
    horizons: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.mean.ndim != 2:
            raise ModelContractError("Forecast mean must have shape [batch, horizon]")
        expected = (*self.mean.shape, self.mean.shape[-1])
        if tuple(self.scale_tril.shape) != expected:
            raise ModelContractError("Forecast scale must be a square lower-triangular batch")
        if len(self.horizons) != self.mean.shape[-1]:
            raise ModelContractError("Forecast horizons and tensor width differ")

    @property
    def distribution(self) -> torch.distributions.MultivariateNormal:
        return torch.distributions.MultivariateNormal(
            loc=self.mean,
            scale_tril=self.scale_tril,
        )

    @property
    def marginal_scale(self) -> Tensor:
        return torch.sqrt(torch.sum(self.scale_tril.square(), dim=-1))

    def negative_log_likelihood(self, target: Tensor) -> Tensor:
        if tuple(target.shape) != tuple(self.mean.shape):
            raise ModelContractError("Forecast target shape differs from the mean")
        return -self.distribution.log_prob(target).mean()

    def sample(self, sample_count: int) -> Tensor:
        if sample_count <= 0:
            raise ModelContractError("Forecast sample count must be positive")
        return self.distribution.rsample((sample_count,)).permute(1, 0, 2)


@dataclass(frozen=True, slots=True)
class DisclosureMarketModelOutput:
    """All train-time and forecast-time evidence from one forward pass."""

    forecast: GaussianPathForecast
    slots: DynamicSlotState[Tensor]
    fusion: FusionState
    regularization: SlotRegularization


class InputConditionedSlotAllocator(nn.Module):
    """Learn candidate slots and differentiable gates for each document."""

    def __init__(
        self,
        *,
        hidden_size: int,
        k_max: int,
        n_heads: int,
        revision: ComponentRevision,
    ) -> None:
        super().__init__()
        if hidden_size <= 0 or k_max <= 0 or n_heads <= 0:
            raise ModelContractError("Slot allocator dimensions must be positive")
        if hidden_size % n_heads:
            raise ModelContractError("Slot hidden size must be divisible by n_heads")
        self.hidden_size = hidden_size
        self.k_max = k_max
        self.revision = revision
        self.slot_queries = nn.Parameter(torch.empty(k_max, hidden_size))
        nn.init.normal_(self.slot_queries, mean=0.0, std=hidden_size**-0.5)
        self.attention = nn.MultiheadAttention(hidden_size, n_heads, batch_first=True)
        self.normalization = nn.LayerNorm(hidden_size)
        self.gate_network = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, 1),
        )

    @staticmethod
    def _masked_mean(states: Tensor, valid_mask: Tensor) -> Tensor:
        weights = valid_mask.to(states.dtype).unsqueeze(-1)
        denominator = weights.sum(dim=1).clamp_min(1.0)
        return (states * weights).sum(dim=1) / denominator

    def allocate(self, document_state: EncoderState[Tensor]) -> DynamicSlotState[Tensor]:
        states = document_state.states
        valid_mask = document_state.valid_mask
        if states.ndim != 3 or valid_mask.shape != states.shape[:2]:
            raise ModelContractError("Document encoder state shape is invalid")
        if states.shape[-1] != self.hidden_size:
            raise ModelContractError("Document and slot hidden sizes differ")
        if not torch.all(valid_mask.any(dim=1)):
            raise ModelContractError("Every document requires one valid source state")
        queries = self.slot_queries.unsqueeze(0).expand(states.shape[0], -1, -1)
        attended, source_attention = self.attention(
            queries,
            states,
            states,
            key_padding_mask=~valid_mask,
            need_weights=True,
            average_attn_weights=True,
        )
        slots = self.normalization(queries + attended)
        document_summary = self._masked_mean(states, valid_mask)
        context = document_summary.unsqueeze(1).expand(-1, self.k_max, -1)
        gates = torch.sigmoid(self.gate_network(torch.cat((slots, context), dim=-1)).squeeze(-1))
        return DynamicSlotState(
            slots=slots,
            gate_weights=gates,
            k_max=self.k_max,
            revision=self.revision,
            source_attention=source_attention,
        )

    @staticmethod
    def regularization(slots: DynamicSlotState[Tensor]) -> SlotRegularization:
        gates = slots.gate_weights
        sparsity = gates.mean()
        if slots.k_max == 1:
            diversity = gates.new_zeros(())
        else:
            normalized = functional.normalize(slots.slots, dim=-1)
            similarity = torch.matmul(normalized, normalized.transpose(-1, -2)).square()
            diagonal = torch.eye(slots.k_max, dtype=torch.bool, device=gates.device)
            gate_pairs = gates.unsqueeze(-1) * gates.unsqueeze(-2)
            weighted = similarity * gate_pairs
            diversity = weighted.masked_select(~diagonal.unsqueeze(0)).mean()
        return SlotRegularization(sparsity=sparsity, diversity=diversity)


class CrossModalFusion(nn.Module):
    """Let gated document slots attend only to the historical market state."""

    def __init__(
        self,
        *,
        document_hidden_size: int,
        market_hidden_size: int,
        fusion_hidden_size: int,
        n_heads: int,
    ) -> None:
        super().__init__()
        dimensions = (document_hidden_size, market_hidden_size, fusion_hidden_size, n_heads)
        if any(value <= 0 for value in dimensions):
            raise ModelContractError("Fusion dimensions must be positive")
        if fusion_hidden_size % n_heads:
            raise ModelContractError("Fusion hidden size must be divisible by n_heads")
        self.document_projection = nn.Linear(document_hidden_size, fusion_hidden_size)
        self.market_projection = nn.Linear(market_hidden_size, fusion_hidden_size)
        self.attention = nn.MultiheadAttention(
            fusion_hidden_size,
            n_heads,
            batch_first=True,
        )
        self.slot_normalization = nn.LayerNorm(fusion_hidden_size)
        self.output = nn.Sequential(
            nn.Linear(fusion_hidden_size * 2, fusion_hidden_size),
            nn.GELU(),
            nn.LayerNorm(fusion_hidden_size),
        )

    def forward(
        self,
        slots: DynamicSlotState[Tensor],
        market_state: EncoderState[Tensor],
    ) -> FusionState:
        if slots.slots.ndim != 3 or slots.gate_weights.shape != slots.slots.shape[:2]:
            raise ModelContractError("Dynamic slot shape is invalid")
        if market_state.states.ndim != 3:
            raise ModelContractError("Market encoder states must be rank three")
        if market_state.valid_mask.shape != market_state.states.shape[:2]:
            raise ModelContractError("Market encoder mask shape is invalid")
        document = self.document_projection(slots.slots)
        market = self.market_projection(market_state.states)
        attended, attention = self.attention(
            document,
            market,
            market,
            key_padding_mask=~market_state.valid_mask,
            need_weights=True,
            average_attn_weights=True,
        )
        fused_slots = self.slot_normalization(document + attended)
        weights = slots.gate_weights / slots.gate_weights.sum(dim=-1, keepdim=True).clamp_min(
            1e-6
        )
        document_summary = torch.sum(fused_slots * weights.unsqueeze(-1), dim=1)
        market_weights = market_state.valid_mask.to(market.dtype).unsqueeze(-1)
        market_summary = torch.sum(market * market_weights, dim=1) / market_weights.sum(
            dim=1
        ).clamp_min(1.0)
        states = self.output(torch.cat((document_summary, market_summary), dim=-1))
        return FusionState(states=states, slot_market_attention=attention)


class ProbabilisticPathDecoder(nn.Module):
    """Decode a positive-definite correlated multi-horizon return distribution."""

    def __init__(
        self,
        *,
        hidden_size: int,
        horizons: tuple[int, ...] = (1, 3, 5),
        minimum_scale: float = 1e-4,
    ) -> None:
        super().__init__()
        if hidden_size <= 0 or not horizons:
            raise ModelContractError("Decoder dimensions must be positive")
        if tuple(sorted(set(horizons))) != horizons or any(value <= 0 for value in horizons):
            raise ModelContractError("Decoder horizons must be sorted unique positives")
        if minimum_scale <= 0:
            raise ModelContractError("Decoder minimum scale must be positive")
        self.horizons = horizons
        self.minimum_scale = minimum_scale
        width = len(horizons)
        self.parameter_head = nn.Linear(hidden_size, width + width * (width + 1) // 2)

    def forward(self, fused: FusionState) -> GaussianPathForecast:
        parameters = self.parameter_head(fused.states)
        width = len(self.horizons)
        mean = parameters[:, :width]
        raw_scale = parameters[:, width:]
        rows, columns = torch.tril_indices(width, width, device=parameters.device)
        diagonal = rows == columns
        scale_values = torch.where(
            diagonal.unsqueeze(0),
            functional.softplus(raw_scale) + self.minimum_scale,
            raw_scale,
        )
        scale_tril = parameters.new_zeros((parameters.shape[0], width, width))
        scale_tril[:, rows, columns] = scale_values
        return GaussianPathForecast(
            mean=mean,
            scale_tril=scale_tril,
            horizons=self.horizons,
        )


class DisclosureMarketModel(nn.Module):
    """End-to-end trainable model over already point-in-time-safe inputs."""

    def __init__(
        self,
        *,
        document_encoder: nn.Module,
        market_encoder: nn.Module,
        slot_allocator: InputConditionedSlotAllocator,
        fusion: CrossModalFusion,
        decoder: ProbabilisticPathDecoder,
    ) -> None:
        super().__init__()
        self.document_encoder = document_encoder
        self.market_encoder = market_encoder
        self.slot_allocator = slot_allocator
        self.fusion = fusion
        self.decoder = decoder

    def forward(
        self,
        documents: tuple[DocumentModelInput, ...],
        markets: tuple[MarketModelInput, ...],
    ) -> DisclosureMarketModelOutput:
        if len(documents) != len(markets) or not documents:
            raise ModelContractError("Document and market batches must be non-empty and aligned")
        document_state = self.document_encoder.encode(documents)
        market_state = self.market_encoder.encode(markets)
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
        if sparsity_coefficient < 0 or diversity_coefficient < 0:
            raise ModelContractError("Regularization coefficients cannot be negative")
        return (
            output.forecast.negative_log_likelihood(target)
            + sparsity_coefficient * output.regularization.sparsity
            + diversity_coefficient * output.regularization.diversity
        )
