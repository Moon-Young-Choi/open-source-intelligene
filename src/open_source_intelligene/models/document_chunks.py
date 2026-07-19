"""Lossless, structure-aware token chunk planning for DART documents."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Protocol

from .contracts import DocumentBlockModelInput, DocumentModelInput, ModelContractError


class TokenizerContract(Protocol):
    """Minimum Hugging Face-compatible tokenizer surface used by the planner."""

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]: ...

    def num_special_tokens_to_add(self, *, pair: bool) -> int: ...

    def prepare_for_model(
        self,
        ids: list[int],
        *,
        add_special_tokens: bool,
        padding: bool,
        truncation: bool,
        return_attention_mask: bool,
        return_special_tokens_mask: bool,
    ) -> dict[str, list[int]]: ...


@dataclass(frozen=True, slots=True)
class DocumentChunkConfig:
    """Explicit compute limit; exceeding it fails instead of truncating."""

    max_length: int = 4096
    max_chunks: int | None = None

    def __post_init__(self) -> None:
        if self.max_length <= 2:
            raise ModelContractError("Document chunk length must exceed two tokens")
        if self.max_chunks is not None and self.max_chunks <= 0:
            raise ModelContractError("Document max_chunks must be positive when set")


@dataclass(frozen=True, slots=True)
class DocumentTokenChunk:
    """One model sequence and its exact token-to-source-block mapping."""

    input_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    block_positions: tuple[int, ...]

    def __post_init__(self) -> None:
        length = len(self.input_ids)
        if length == 0 or len(self.attention_mask) != length:
            raise ModelContractError("Chunk token and attention lengths differ")
        if len(self.block_positions) != length:
            raise ModelContractError("Chunk token and block-map lengths differ")
        if any(value not in (0, 1) for value in self.attention_mask):
            raise ModelContractError("Chunk attention mask must be binary")
        if any(value < -1 for value in self.block_positions):
            raise ModelContractError("Chunk block positions cannot be below -1")


@dataclass(frozen=True, slots=True)
class DocumentChunkPlan:
    """A complete token plan whose coverage can be independently audited."""

    chunks: tuple[DocumentTokenChunk, ...]
    block_token_counts: tuple[int, ...]
    plan_sha256: str

    def __post_init__(self) -> None:
        if not self.chunks or not self.block_token_counts:
            raise ModelContractError("Document chunk plan cannot be empty")
        observed = [0] * len(self.block_token_counts)
        for chunk in self.chunks:
            for block_position in chunk.block_positions:
                if block_position >= len(observed):
                    raise ModelContractError("Chunk references an unknown document block")
                if block_position >= 0:
                    observed[block_position] += 1
        if tuple(observed) != self.block_token_counts:
            raise ModelContractError("Document chunk plan lost or duplicated block tokens")


def _block_text(block: DocumentBlockModelInput) -> str:
    table = block.table_id or "-"
    cell = (
        f"{block.row_index}:{block.column_index}"
        if block.row_index is not None and block.column_index is not None
        else "-"
    )
    header = (
        f"[block kind={block.kind.value} entry={block.entry_index} "
        f"index={block.block_index} path={block.path_namespace}:{block.dom_path} "
        f"table={table} cell={cell}]"
    )
    return f"{header}\n{block.text}"


def _prepared_chunk(
    tokenizer: TokenizerContract,
    content_ids: list[int],
    content_blocks: list[int],
) -> DocumentTokenChunk:
    prepared = tokenizer.prepare_for_model(
        content_ids,
        add_special_tokens=True,
        padding=False,
        truncation=False,
        return_attention_mask=True,
        return_special_tokens_mask=True,
    )
    input_ids = tuple(int(value) for value in prepared["input_ids"])
    attention_mask = tuple(int(value) for value in prepared["attention_mask"])
    special_mask = tuple(int(value) for value in prepared["special_tokens_mask"])
    if len(special_mask) != len(input_ids):
        raise ModelContractError("Tokenizer returned an invalid special-token mask")
    if sum(value == 0 for value in special_mask) != len(content_blocks):
        raise ModelContractError("Tokenizer changed content tokens without permission")
    block_iterator = iter(content_blocks)
    block_positions = tuple(
        -1 if is_special else next(block_iterator) for is_special in special_mask
    )
    return DocumentTokenChunk(
        input_ids=input_ids,
        attention_mask=attention_mask,
        block_positions=block_positions,
    )


def build_document_chunk_plan(
    document: DocumentModelInput,
    tokenizer: TokenizerContract,
    config: DocumentChunkConfig = DocumentChunkConfig(),
) -> DocumentChunkPlan:
    """Tokenize every block exactly once and pack all tokens without truncation."""

    special_count = int(tokenizer.num_special_tokens_to_add(pair=False))
    content_capacity = config.max_length - special_count
    if content_capacity <= 0:
        raise ModelContractError("Tokenizer special tokens exhaust the chunk length")

    tokenized_blocks: list[list[int]] = []
    for block in document.blocks:
        token_ids = [
            int(value)
            for value in tokenizer.encode(_block_text(block), add_special_tokens=False)
        ]
        if not token_ids:
            raise ModelContractError("Tokenizer produced an empty structural block")
        tokenized_blocks.append(token_ids)

    packed: list[tuple[list[int], list[int]]] = []
    current_ids: list[int] = []
    current_blocks: list[int] = []
    for block_position, token_ids in enumerate(tokenized_blocks):
        offset = 0
        while offset < len(token_ids):
            remaining = content_capacity - len(current_ids)
            if remaining == 0:
                packed.append((current_ids, current_blocks))
                current_ids, current_blocks = [], []
                remaining = content_capacity
            take = min(remaining, len(token_ids) - offset)
            current_ids.extend(token_ids[offset : offset + take])
            current_blocks.extend([block_position] * take)
            offset += take
    if current_ids:
        packed.append((current_ids, current_blocks))
    if config.max_chunks is not None and len(packed) > config.max_chunks:
        raise ModelContractError(
            f"Document requires {len(packed)} chunks, exceeding max_chunks={config.max_chunks}"
        )

    chunks = tuple(
        _prepared_chunk(tokenizer, content_ids, content_blocks)
        for content_ids, content_blocks in packed
    )
    if any(len(chunk.input_ids) > config.max_length for chunk in chunks):
        raise ModelContractError("Tokenizer exceeded the configured chunk length")
    canonical = json.dumps(
        {
            "chunks": [
                {
                    "input_ids": list(chunk.input_ids),
                    "attention_mask": list(chunk.attention_mask),
                    "block_positions": list(chunk.block_positions),
                }
                for chunk in chunks
            ],
            "block_token_counts": [len(ids) for ids in tokenized_blocks],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return DocumentChunkPlan(
        chunks=chunks,
        block_token_counts=tuple(len(ids) for ids in tokenized_blocks),
        plan_sha256=hashlib.sha256(canonical).hexdigest(),
    )
