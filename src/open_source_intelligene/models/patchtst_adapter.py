"""Adapter exposing pre-head PatchTST states for availability-gated raw paths."""

from __future__ import annotations

import hashlib
import importlib
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contracts import MARKET_CHANNELS_V1, EncoderState, MarketModelInput, ModelContractError
from .revisions import APACHE_2_LICENSE_SHA256, PATCHTST_REVISION

try:  # Keep source/data workflows importable without the optional model extra.
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - exercised only in a dependency-light install
    torch = None
    nn = None


_ModuleBase = nn.Module if nn is not None else object


@dataclass(frozen=True, slots=True)
class PatchTSTAdapterConfig:
    """PatchTST shape choices that must be selected on chronological validation."""

    context_sessions: int
    patch_length: int
    stride: int
    d_model: int
    n_heads: int
    n_layers: int
    d_ff: int
    dropout: float = 0.1
    padding_patch: str | None = "end"
    revin: bool = True

    def __post_init__(self) -> None:
        integers = (
            self.context_sessions,
            self.patch_length,
            self.stride,
            self.d_model,
            self.n_heads,
            self.n_layers,
            self.d_ff,
        )
        if any(value <= 0 for value in integers):
            raise ModelContractError("PatchTST dimensions must be positive")
        if self.patch_length > self.context_sessions:
            raise ModelContractError("Patch length cannot exceed the market context")
        if self.d_model % self.n_heads:
            raise ModelContractError("PatchTST d_model must be divisible by n_heads")
        if not 0 <= self.dropout < 1:
            raise ModelContractError("PatchTST dropout must be in [0, 1)")
        if self.padding_patch not in (None, "end"):
            raise ModelContractError("PatchTST padding_patch must be None or 'end'")


def _verify_fork(repo_root: Path) -> Path:
    root = repo_root.resolve(strict=True)
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if result.stdout.strip() != PATCHTST_REVISION.source_revision:
        raise ModelContractError("PatchTST fork HEAD differs from the pinned revision")
    status = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain=v1", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if status.stdout:
        raise ModelContractError("PatchTST fork worktree differs from the pinned commit")
    license_path = root / "LICENSE"
    if hashlib.sha256(license_path.read_bytes()).hexdigest() != APACHE_2_LICENSE_SHA256:
        raise ModelContractError("PatchTST fork license bytes differ from the audited license")
    source_root = root / "PatchTST_supervised"
    if not (source_root / "layers" / "PatchTST_backbone.py").is_file():
        raise ModelContractError("PatchTST backbone is absent from the pinned fork")
    return source_root


class PatchTSTMarketEncoder(_ModuleBase):
    """Return channel-independent patch states before PatchTST's forecast head."""

    revision = PATCHTST_REVISION

    def __init__(self, *, backbone: Any, config: PatchTSTAdapterConfig) -> None:
        super().__init__()
        self.backbone = backbone
        self.config = config
        expected_channels = len(MARKET_CHANNELS_V1) * 2
        if getattr(backbone, "n_vars", None) != expected_channels:
            raise ModelContractError(
                "PatchTST backbone must accept raw values plus observed-mask channels"
            )

    @classmethod
    def from_adjacent_fork(
        cls,
        repo_root: Path,
        *,
        config: PatchTSTAdapterConfig,
    ) -> PatchTSTMarketEncoder:
        """Load only the pinned fork backbone; its legacy requirements are ignored."""

        if torch is None:  # pragma: no cover - depends on optional environment
            raise ModelContractError("Install the 'model' extra before loading PatchTST")
        source_root = _verify_fork(repo_root)
        source_text = str(source_root)
        if source_text not in sys.path:
            sys.path.insert(0, source_text)
        module = importlib.import_module("layers.PatchTST_backbone")
        module_path = Path(module.__file__).resolve()
        if source_root not in module_path.parents:
            raise ModelContractError("Imported PatchTST module came from an unpinned path")
        backbone_type = module.PatchTST_backbone
        channels = len(MARKET_CHANNELS_V1) * 2
        backbone = backbone_type(
            c_in=channels,
            context_window=config.context_sessions,
            target_window=1,
            patch_len=config.patch_length,
            stride=config.stride,
            n_layers=config.n_layers,
            d_model=config.d_model,
            n_heads=config.n_heads,
            d_ff=config.d_ff,
            norm="LayerNorm",
            dropout=config.dropout,
            attn_dropout=config.dropout,
            padding_patch=config.padding_patch,
            head_type="flatten",
            # The adapter applies mask-aware normalization to raw channels only.
            # Upstream RevIN would normalize constant binary masks to zero and make
            # fully observed zero paths indistinguishable from fully missing paths.
            revin=False,
        )
        return cls(backbone=backbone, config=config)

    def _mask_aware_normalize(self, values: Any) -> Any:
        channel_count = len(MARKET_CHANNELS_V1)
        raw = values[..., :channel_count]
        observed = values[..., channel_count:]
        if not self.config.revin:
            return values
        count = observed.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean = (raw * observed).sum(dim=1, keepdim=True) / count
        centered = (raw - mean) * observed
        variance = centered.square().sum(dim=1, keepdim=True) / count
        normalized = centered / torch.sqrt(variance + 1e-5)
        return torch.cat((normalized, observed), dim=-1)

    def _row(self, source: MarketModelInput) -> list[list[float]]:
        if len(source.sessions) != self.config.context_sessions:
            raise ModelContractError("Market path length differs from PatchTST configuration")
        rows: list[list[float]] = []
        for session in source.sessions:
            values = [0.0 if value is None else float(value) for value in session.values]
            mask = [1.0 if observed else 0.0 for observed in session.observed_mask]
            rows.append(values + mask)
        return rows

    def encode(self, inputs: tuple[MarketModelInput, ...]) -> EncoderState[Any]:
        if torch is None:  # pragma: no cover - depends on optional environment
            raise ModelContractError("PyTorch is required to run PatchTST")
        if not inputs:
            raise ModelContractError("PatchTST encoder batch cannot be empty")
        parameter = next(self.backbone.parameters(), None)
        device = parameter.device if parameter is not None else torch.device("cpu")
        values = torch.tensor(
            [self._row(source) for source in inputs],
            dtype=torch.float32,
            device=device,
        )
        values = self._mask_aware_normalize(values)
        z = values.permute(0, 2, 1)
        if self.backbone.padding_patch == "end":
            z = self.backbone.padding_patch_layer(z)
        z = z.unfold(
            dimension=-1,
            size=self.backbone.patch_len,
            step=self.backbone.stride,
        ).permute(0, 1, 3, 2)
        z = self.backbone.backbone(z)
        if z.ndim != 4 or z.shape[1] != len(MARKET_CHANNELS_V1) * 2:
            raise ModelContractError("PatchTST returned an unexpected pre-head shape")
        states = z.permute(0, 1, 3, 2).reshape(z.shape[0], -1, z.shape[2])
        valid_mask = torch.ones(states.shape[:2], dtype=torch.bool, device=device)
        return EncoderState(
            states=states,
            valid_mask=valid_mask,
            hidden_size=int(states.shape[-1]),
            revision=self.revision,
        )
