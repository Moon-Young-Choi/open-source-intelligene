"""KoBigBird adapter that preserves every DART structural block."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .contracts import (
    DocumentModelInput,
    EncoderState,
    ModelContractError,
    PretrainedWeightRevision,
)
from .document_chunks import DocumentChunkConfig, DocumentChunkPlan, build_document_chunk_plan
from .revisions import KOBIGBIRD_REVISION

try:  # Keep source/data workflows importable without the optional model extra.
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - exercised only in a dependency-light install
    torch = None
    nn = None


_ModuleBase = nn.Module if nn is not None else object


@dataclass(frozen=True, slots=True)
class KoBigBirdAdapterConfig:
    """Long-document compute bounds; overflow is explicit and never truncates."""

    chunk_length: int = 4096
    max_chunks: int | None = None
    inference_chunk_batch_size: int = 2

    def __post_init__(self) -> None:
        if self.inference_chunk_batch_size <= 0:
            raise ModelContractError("KoBigBird chunk batch size must be positive")
        DocumentChunkConfig(self.chunk_length, self.max_chunks)


class KoBigBirdDocumentEncoder(_ModuleBase):
    """Run KoBigBird chunks and reduce token states back to source blocks."""

    revision = KOBIGBIRD_REVISION

    def __init__(
        self,
        *,
        tokenizer: Any,
        model: Any,
        weights: PretrainedWeightRevision,
        config: KoBigBirdAdapterConfig = KoBigBirdAdapterConfig(),
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.model = model
        self.weights = weights
        self.config = config
        model_limit = getattr(getattr(model, "config", None), "max_position_embeddings", None)
        if model_limit is not None and config.chunk_length > int(model_limit):
            raise ModelContractError(
                "KoBigBird chunk length exceeds the pretrained position limit"
            )
        if getattr(tokenizer, "pad_token_id", None) is None:
            raise ModelContractError("KoBigBird tokenizer requires a pad token")

    @classmethod
    def from_pretrained(
        cls,
        weights: PretrainedWeightRevision,
        *,
        config: KoBigBirdAdapterConfig = KoBigBirdAdapterConfig(),
        local_files_only: bool = True,
    ) -> KoBigBirdDocumentEncoder:
        """Load an immutable weight revision; network access is opt-in."""

        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as error:  # pragma: no cover - depends on optional environment
            raise ModelContractError(
                "Install the 'model' extra before loading KoBigBird"
            ) from error
        tokenizer = AutoTokenizer.from_pretrained(
            weights.model_id,
            revision=weights.revision,
            local_files_only=local_files_only,
            use_fast=False,
        )
        model = AutoModel.from_pretrained(
            weights.model_id,
            revision=weights.revision,
            local_files_only=local_files_only,
            use_safetensors=True,
        )
        return cls(tokenizer=tokenizer, model=model, weights=weights, config=config)

    def plan(self, document: DocumentModelInput) -> DocumentChunkPlan:
        return build_document_chunk_plan(
            document,
            self.tokenizer,
            DocumentChunkConfig(self.config.chunk_length, self.config.max_chunks),
        )

    def encode(self, inputs: tuple[DocumentModelInput, ...]) -> EncoderState[Any]:
        if torch is None:  # pragma: no cover - depends on optional environment
            raise ModelContractError("PyTorch is required to run KoBigBird")
        if not inputs:
            raise ModelContractError("KoBigBird encoder batch cannot be empty")
        plans = tuple(self.plan(document) for document in inputs)
        flat_chunks = [
            (document_index, chunk)
            for document_index, plan in enumerate(plans)
            for chunk in plan.chunks
        ]
        block_offsets: list[int] = []
        total_blocks = 0
        for document in inputs:
            block_offsets.append(total_blocks)
            total_blocks += len(document.blocks)

        parameter = next(self.model.parameters(), None)
        device = parameter.device if parameter is not None else torch.device("cpu")
        hidden_size: int | None = None
        sums: Any | None = None
        counts: Any | None = None
        batch_size = self.config.inference_chunk_batch_size
        for start in range(0, len(flat_chunks), batch_size):
            chunk_batch = flat_chunks[start : start + batch_size]
            input_rows: list[list[int]] = []
            attention_rows: list[list[int]] = []
            block_rows: list[list[int]] = []
            for document_index, chunk in chunk_batch:
                padding = self.config.chunk_length - len(chunk.input_ids)
                input_rows.append(
                    list(chunk.input_ids) + [int(self.tokenizer.pad_token_id)] * padding
                )
                attention_rows.append(list(chunk.attention_mask) + [0] * padding)
                block_rows.append(
                    [
                        -1
                        if position < 0
                        else block_offsets[document_index] + position
                        for position in chunk.block_positions
                    ]
                    + [-1] * padding
                )
            input_ids = torch.tensor(input_rows, dtype=torch.long, device=device)
            attention_mask = torch.tensor(attention_rows, dtype=torch.long, device=device)
            output = self.model(input_ids=input_ids, attention_mask=attention_mask)
            states = getattr(output, "last_hidden_state", None)
            if states is None:
                states = output[0]
            if states.ndim != 3 or states.shape[:2] != input_ids.shape:
                raise ModelContractError("KoBigBird returned an unexpected state shape")
            observed_hidden = int(states.shape[-1])
            if hidden_size is None:
                hidden_size = observed_hidden
                sums = states.new_zeros((total_blocks, hidden_size))
                counts = states.new_zeros((total_blocks, 1))
            if observed_hidden != hidden_size or sums is None or counts is None:
                raise ModelContractError("KoBigBird hidden size changed during inference")
            block_map = torch.tensor(block_rows, dtype=torch.long, device=device)
            selected = block_map >= 0
            token_states = states[selected]
            block_indices = block_map[selected]
            sums = sums.index_add(0, block_indices, token_states)
            counts = counts.index_add(
                0,
                block_indices,
                token_states.new_ones((token_states.shape[0], 1)),
            )
        if hidden_size is None or sums is None or counts is None:
            raise ModelContractError("KoBigBird produced no chunk states")
        if torch.any(counts == 0):
            raise ModelContractError("KoBigBird left a source block without token states")
        block_states = sums / counts
        max_blocks = max(len(document.blocks) for document in inputs)
        padded = block_states.new_zeros((len(inputs), max_blocks, hidden_size))
        valid_mask = torch.zeros((len(inputs), max_blocks), dtype=torch.bool, device=device)
        for document_index, document in enumerate(inputs):
            start = block_offsets[document_index]
            stop = start + len(document.blocks)
            padded[document_index, : len(document.blocks)] = block_states[start:stop]
            valid_mask[document_index, : len(document.blocks)] = True
        return EncoderState(
            states=padded,
            valid_mask=valid_mask,
            hidden_size=hidden_size,
            revision=self.revision,
        )
