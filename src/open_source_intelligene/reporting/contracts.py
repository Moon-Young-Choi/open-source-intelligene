"""Per-forecast evidence links without copying provider text or market rows."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass

from ..models import MARKET_CHANNELS_V1, PreparedModelExample
from ..models.provenance import CheckpointManifest, SelectedExperimentManifest


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ForecastEvidenceError(ValueError):
    """A forecast cannot be traced to its source/model evidence."""


@dataclass(frozen=True, slots=True)
class GateProfile:
    gate_weights: tuple[float, ...]
    reporting_threshold: float
    active_slot_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.gate_weights or any(
            not math.isfinite(value) or not 0 <= value <= 1 for value in self.gate_weights
        ):
            raise ForecastEvidenceError("Gate weights must be finite probabilities")
        expected = tuple(
            index
            for index, value in enumerate(self.gate_weights)
            if value >= self.reporting_threshold
        )
        if not 0 < self.reporting_threshold < 1 or self.active_slot_indices != expected:
            raise ForecastEvidenceError("Active slot summary differs from its threshold")
        if sum(self.gate_weights) <= 0:
            raise ForecastEvidenceError("All-zero gate profiles are forbidden")


@dataclass(frozen=True, slots=True)
class DocumentEvidencePointer:
    source_entry: str
    entry_index: int
    block_index: int
    block_kind: str
    dom_path: str
    text_sha256: str
    attention_weight: float

    def __post_init__(self) -> None:
        if (
            not self.source_entry.strip()
            or self.entry_index < 0
            or self.block_index < 0
            or not _SHA256.fullmatch(self.text_sha256)
            or not math.isfinite(self.attention_weight)
            or self.attention_weight < 0
        ):
            raise ForecastEvidenceError("Document evidence pointer is invalid")


@dataclass(frozen=True, slots=True)
class MarketPatchEvidencePointer:
    channel_name: str
    patch_index: int
    context_start_date: str
    context_end_date: str
    attention_weight: float

    def __post_init__(self) -> None:
        if (
            self.channel_name not in MARKET_CHANNELS_V1
            and not self.channel_name.startswith("observed_mask:")
        ):
            raise ForecastEvidenceError("Market evidence channel is invalid")
        if (
            self.patch_index < 0
            or not self.context_start_date
            or not self.context_end_date
            or not math.isfinite(self.attention_weight)
            or self.attention_weight < 0
        ):
            raise ForecastEvidenceError("Market evidence pointer is invalid")


@dataclass(frozen=True, slots=True)
class ForecastEvidenceCard:
    observation_id: str
    source_lock_id: str
    build_spec_id: str
    calendar_fingerprint: str
    rcept_no: str
    archive_sha256: str
    entries_artifact_sha256: str
    blocks_artifact_sha256: str
    cutoff_at: str
    context_available_through: str
    model_run_id: str
    checkpoint_sha256: str
    calibration_id: str
    horizons: tuple[int, ...]
    means: tuple[float, ...]
    marginal_scales: tuple[float, ...]
    scale_tril: tuple[tuple[float, ...], ...]
    gate_profile: GateProfile
    document_evidence: tuple[DocumentEvidencePointer, ...]
    market_evidence: tuple[MarketPatchEvidencePointer, ...]

    def __post_init__(self) -> None:
        hashes = (
            self.observation_id,
            self.source_lock_id,
            self.build_spec_id,
            self.calendar_fingerprint,
            self.archive_sha256,
            self.entries_artifact_sha256,
            self.blocks_artifact_sha256,
            self.model_run_id,
            self.checkpoint_sha256,
            self.calibration_id,
        )
        if any(not _SHA256.fullmatch(value) for value in hashes):
            raise ForecastEvidenceError("Forecast evidence hashes must be SHA-256 values")
        width = len(self.horizons)
        if width == 0 or len(self.means) != width or len(self.marginal_scales) != width:
            raise ForecastEvidenceError("Forecast distribution widths differ")
        if len(self.scale_tril) != width or any(len(row) != width for row in self.scale_tril):
            raise ForecastEvidenceError("Forecast scale matrix is not square")
        distribution_values = (
            *self.means,
            *self.marginal_scales,
            *(value for row in self.scale_tril for value in row),
        )
        if any(not math.isfinite(value) for value in distribution_values):
            raise ForecastEvidenceError("Forecast distribution values must be finite")
        if any(value <= 0 for value in self.marginal_scales) or any(
            self.scale_tril[index][index] <= 0 for index in range(width)
        ):
            raise ForecastEvidenceError("Forecast scales must be positive")
        if any(
            self.scale_tril[row][column] != 0
            for row in range(width)
            for column in range(row + 1, width)
        ):
            raise ForecastEvidenceError("Forecast scale matrix must be lower triangular")
        if len(self.gate_profile.gate_weights) == 0:
            raise ForecastEvidenceError("Forecast gate profile cannot be empty")
        if not self.document_evidence or not self.market_evidence:
            raise ForecastEvidenceError("Forecast requires document and market evidence")

    def to_mapping(self) -> dict[str, object]:
        value = asdict(self)
        return value

    @property
    def forecast_id(self) -> str:
        return hashlib.sha256(
            (
                json.dumps(
                    self.to_mapping(),
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=True,
                )
                + "\n"
            ).encode("utf-8")
        ).hexdigest()


def _weighted_attention(
    gates: tuple[float, ...],
    attention: tuple[tuple[float, ...], ...],
) -> tuple[float, ...]:
    if len(attention) != len(gates) or not attention:
        raise ForecastEvidenceError("Attention rows and gate profile differ")
    width = len(attention[0])
    if width == 0 or any(len(row) != width for row in attention):
        raise ForecastEvidenceError("Attention matrix is ragged or empty")
    if any(
        not math.isfinite(value) or value < 0
        for row in attention
        for value in row
    ):
        raise ForecastEvidenceError("Attention values must be finite and nonnegative")
    denominator = sum(gates)
    return tuple(
        sum(gate * row[index] for gate, row in zip(gates, attention, strict=True))
        / denominator
        for index in range(width)
    )


def build_forecast_evidence_card(
    prepared: PreparedModelExample,
    experiment: SelectedExperimentManifest,
    checkpoint: CheckpointManifest,
    *,
    calibration_id: str,
    means: tuple[float, ...],
    scale_tril: tuple[tuple[float, ...], ...],
    gate_weights: tuple[float, ...],
    source_attention: tuple[tuple[float, ...], ...],
    market_attention: tuple[tuple[float, ...], ...],
    patch_length: int,
    patch_stride: int,
    evidence_limit: int = 5,
) -> ForecastEvidenceCard:
    """Build top evidence pointers while keeping raw source values out of the card."""

    if checkpoint.model_run_id != experiment.model_run_id:
        raise ForecastEvidenceError("Checkpoint and experiment run IDs differ")
    if calibration_id and not _SHA256.fullmatch(calibration_id):
        raise ForecastEvidenceError("Calibration ID must be SHA-256")
    if len(gate_weights) != experiment.k_max:
        raise ForecastEvidenceError("Gate profile length differs from selected K_max")
    if patch_length <= 0 or patch_stride <= 0 or evidence_limit <= 0:
        raise ForecastEvidenceError("Patch/evidence dimensions must be positive")
    profile = GateProfile(
        gate_weights=gate_weights,
        reporting_threshold=experiment.gate_reporting_threshold,
        active_slot_indices=tuple(
            index
            for index, value in enumerate(gate_weights)
            if value >= experiment.gate_reporting_threshold
        ),
    )
    block_weights = _weighted_attention(gate_weights, source_attention)
    if len(block_weights) != len(prepared.document.blocks):
        raise ForecastEvidenceError("Source attention does not cover every DART block")
    top_blocks = sorted(
        range(len(block_weights)),
        key=lambda index: (-block_weights[index], index),
    )[:evidence_limit]
    document_evidence = tuple(
        DocumentEvidencePointer(
            source_entry=prepared.document.blocks[index].source_entry,
            entry_index=prepared.document.blocks[index].entry_index,
            block_index=prepared.document.blocks[index].block_index,
            block_kind=prepared.document.blocks[index].kind.value,
            dom_path=prepared.document.blocks[index].dom_path,
            text_sha256=hashlib.sha256(
                prepared.document.blocks[index].text.encode("utf-8")
            ).hexdigest(),
            attention_weight=block_weights[index],
        )
        for index in top_blocks
    )

    market_weights = _weighted_attention(gate_weights, market_attention)
    channel_names = MARKET_CHANNELS_V1 + tuple(
        f"observed_mask:{name}" for name in MARKET_CHANNELS_V1
    )
    if len(market_weights) % len(channel_names):
        raise ForecastEvidenceError("Market attention width does not match channel schema")
    patch_count = len(market_weights) // len(channel_names)
    context_dates = prepared.provenance.context_dates
    market_candidates: list[MarketPatchEvidencePointer] = []
    for flat_index, weight in enumerate(market_weights):
        channel_index = flat_index // patch_count
        patch_index = flat_index % patch_count
        start = patch_index * patch_stride
        stop = min(start + patch_length, len(context_dates)) - 1
        if start >= len(context_dates) or stop < start:
            raise ForecastEvidenceError("Market patch lies outside the context window")
        market_candidates.append(
            MarketPatchEvidencePointer(
                channel_name=channel_names[channel_index],
                patch_index=patch_index,
                context_start_date=context_dates[start],
                context_end_date=context_dates[stop],
                attention_weight=weight,
            )
        )
    market_evidence = tuple(
        sorted(
            market_candidates,
            key=lambda pointer: (
                -pointer.attention_weight,
                pointer.channel_name,
                pointer.patch_index,
            ),
        )[:evidence_limit]
    )
    width = len(scale_tril)
    marginal_scales = tuple(
        math.sqrt(sum(scale_tril[row][column] ** 2 for column in range(width)))
        for row in range(width)
    )
    return ForecastEvidenceCard(
        observation_id=prepared.provenance.observation_id,
        source_lock_id=prepared.provenance.source_lock_id,
        build_spec_id=prepared.provenance.build_spec_id,
        calendar_fingerprint=prepared.provenance.calendar_fingerprint,
        rcept_no=prepared.provenance.rcept_no,
        archive_sha256=prepared.provenance.archive_sha256,
        entries_artifact_sha256=prepared.provenance.entries_artifact_sha256,
        blocks_artifact_sha256=prepared.provenance.blocks_artifact_sha256,
        cutoff_at=prepared.provenance.entry_at,
        context_available_through=max(prepared.provenance.context_available_at),
        model_run_id=experiment.model_run_id,
        checkpoint_sha256=checkpoint.checkpoint_sha256,
        calibration_id=calibration_id,
        horizons=experiment.horizons,
        means=means,
        marginal_scales=marginal_scales,
        scale_tril=scale_tril,
        gate_profile=profile,
        document_evidence=document_evidence,
        market_evidence=market_evidence,
    )
