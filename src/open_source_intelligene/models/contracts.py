"""Framework-neutral contracts owned by the main research repository."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Generic, Protocol, TypeVar, runtime_checkable

from ..document import BlockKind
from ..pit import ExecutionPathLabel


MODEL_ADAPTER_CONTRACT_VERSION = 1
MARKET_CHANNEL_SCHEMA_VERSION = 1
MARKET_CHANNELS_V1 = (
    "open_price",
    "high_price",
    "low_price",
    "close_price",
    "volume",
    "turnover_krw",
    "market_cap_krw",
    "listed_shares",
)
_SHA256 = re.compile(r"^[0-9a-f]{40,64}$")


class ModelContractError(ValueError):
    """A model input, output, revision, or shape violates the research contract."""


@dataclass(frozen=True, slots=True)
class ComponentRevision:
    """Exact source/license identity for one encoder implementation."""

    component: str
    repository: str
    source_revision: str
    license_id: str
    adapter_contract_version: int = MODEL_ADAPTER_CONTRACT_VERSION

    def __post_init__(self) -> None:
        if not all(
            value.strip()
            for value in (
                self.component,
                self.repository,
                self.source_revision,
                self.license_id,
            )
        ):
            raise ModelContractError("Component revision fields cannot be blank")
        if not _SHA256.fullmatch(self.source_revision):
            raise ModelContractError("Component source revision must be a full Git hash")
        if self.adapter_contract_version != MODEL_ADAPTER_CONTRACT_VERSION:
            raise ModelContractError("Unsupported model adapter contract version")


@dataclass(frozen=True, slots=True)
class PretrainedWeightRevision:
    """Exact immutable identity for externally hosted pretrained weights."""

    model_id: str
    revision: str

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise ModelContractError("Pretrained model ID cannot be blank")
        if not _SHA256.fullmatch(self.revision):
            raise ModelContractError(
                "Pretrained weight revision must be an immutable full Git hash"
            )


@dataclass(frozen=True, slots=True)
class DocumentBlockModelInput:
    """Text plus native DART structure; no event label or filing category."""

    source_entry: str
    entry_index: int
    block_index: int
    kind: BlockKind
    text: str
    dom_path: str
    path_namespace: str
    table_id: str | None
    parent_table_id: str | None
    row_index: int | None
    column_index: int | None
    rowspan: int | None
    colspan: int | None
    cell_tag: str | None


@dataclass(frozen=True, slots=True)
class DocumentModelInput:
    """Every structural block from one locked DART document, in source order."""

    blocks: tuple[DocumentBlockModelInput, ...]

    def __post_init__(self) -> None:
        if not self.blocks:
            raise ModelContractError("Document model input cannot be empty")
        keys = [(block.entry_index, block.block_index) for block in self.blocks]
        if keys != sorted(keys) or len(set(keys)) != len(keys):
            raise ModelContractError(
                "Document blocks must be uniquely ordered by entry and block index"
            )


MarketScalar = Decimal | int | None


@dataclass(frozen=True, slots=True)
class MarketSessionModelInput:
    """One raw daily source row in the fixed channel order."""

    values: tuple[MarketScalar, ...]
    observed_mask: tuple[bool, ...]

    def __post_init__(self) -> None:
        if len(self.values) != len(MARKET_CHANNELS_V1):
            raise ModelContractError("Market row does not match channel schema v1")
        if len(self.observed_mask) != len(self.values):
            raise ModelContractError("Market value and missingness masks differ")
        if any((value is None) == observed for value, observed in zip(
            self.values, self.observed_mask, strict=True
        )):
            raise ModelContractError("Market missingness mask disagrees with raw values")


@dataclass(frozen=True, slots=True)
class MarketModelInput:
    """Availability-gated raw path only; it contains no future label row."""

    sessions: tuple[MarketSessionModelInput, ...]
    channel_names: tuple[str, ...] = MARKET_CHANNELS_V1
    channel_schema_version: int = MARKET_CHANNEL_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.sessions:
            raise ModelContractError("Market model input cannot be empty")
        if self.channel_names != MARKET_CHANNELS_V1:
            raise ModelContractError("Market channel order must use schema v1")
        if self.channel_schema_version != MARKET_CHANNEL_SCHEMA_VERSION:
            raise ModelContractError("Unsupported market channel schema version")


@dataclass(frozen=True, slots=True)
class ModelInputProvenance:
    """Audit-only evidence kept outside the encoder feature objects."""

    observation_id: str
    source_lock_id: str
    build_spec_id: str
    calendar_fingerprint: str
    rcept_no: str
    archive_sha256: str
    entries_artifact_sha256: str
    blocks_artifact_sha256: str
    context_dates: tuple[str, ...]
    context_available_at: tuple[str, ...]
    entry_at: str

    def __post_init__(self) -> None:
        for name, value in (
            ("observation_id", self.observation_id),
            ("source_lock_id", self.source_lock_id),
            ("build_spec_id", self.build_spec_id),
            ("calendar_fingerprint", self.calendar_fingerprint),
            ("archive_sha256", self.archive_sha256),
            ("entries_artifact_sha256", self.entries_artifact_sha256),
            ("blocks_artifact_sha256", self.blocks_artifact_sha256),
        ):
            if not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ModelContractError(f"{name} must be a full SHA-256")
        if len(self.context_dates) != len(self.context_available_at):
            raise ModelContractError("Context dates and availability provenance differ")


@dataclass(frozen=True, slots=True)
class PreparedModelExample:
    """Separated encoder inputs, future target, and non-feature provenance."""

    document: DocumentModelInput
    market: MarketModelInput
    label: ExecutionPathLabel
    provenance: ModelInputProvenance


TensorT = TypeVar("TensorT")


@dataclass(frozen=True, slots=True)
class EncoderState(Generic[TensorT]):
    """Token/session states with an explicit valid-position mask."""

    states: TensorT
    valid_mask: TensorT
    hidden_size: int
    revision: ComponentRevision

    def __post_init__(self) -> None:
        if self.hidden_size <= 0:
            raise ModelContractError("Encoder hidden size must be positive")


@dataclass(frozen=True, slots=True)
class DynamicSlotState(Generic[TensorT]):
    """Finite candidate slots plus differentiable per-observation gate weights."""

    slots: TensorT
    gate_weights: TensorT
    k_max: int
    revision: ComponentRevision
    source_attention: TensorT | None = None

    def __post_init__(self) -> None:
        if self.k_max <= 0:
            raise ModelContractError("K_max must be a positive compute bound")


@runtime_checkable
class DocumentEncoder(Protocol[TensorT]):
    revision: ComponentRevision

    def encode(self, inputs: tuple[DocumentModelInput, ...]) -> EncoderState[TensorT]: ...


@runtime_checkable
class MarketEncoder(Protocol[TensorT]):
    revision: ComponentRevision

    def encode(self, inputs: tuple[MarketModelInput, ...]) -> EncoderState[TensorT]: ...


@runtime_checkable
class DynamicSlotAllocator(Protocol[TensorT]):
    revision: ComponentRevision
    k_max: int

    def allocate(self, document_state: EncoderState[TensorT]) -> DynamicSlotState[TensorT]: ...
