"""Strict frozen pre-head adapter for the audited IBM Granite PatchTST."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .contracts import MARKET_CHANNELS_V1, EncoderState, MarketModelInput, ModelContractError
from .revisions import IBM_PATCHTST_REVISION

try:  # Keep source/data workflows importable without the optional model extra.
    import torch
    from safetensors.torch import load_file
    from torch import nn
    from transformers import PatchTSTConfig, PatchTSTModel
except ImportError:  # pragma: no cover - dependency-light installations
    torch = None
    load_file = None
    nn = None
    PatchTSTConfig = None
    PatchTSTModel = None


_ModuleBase = nn.Module if nn is not None else object
_HEAD_TENSORS = {"head.projection.bias", "head.projection.weight"}
_POSITION_NAME = "encoder.positional_encoder.position_enc"


@dataclass(frozen=True, slots=True)
class IBMGranitePatchTSTAdapterConfig:
    context_sessions: int = 60
    input_channels: int = 8
    patch_length: int = 12
    patch_stride: int = 12
    d_model: int = 128
    num_attention_heads: int = 16
    num_hidden_layers: int = 3
    ffn_dim: int = 512
    source_context_length: int = 512
    source_position_count: int = 43
    position_row_indices: tuple[int, ...] = (0, 38, 39, 40, 41, 42)
    output_token_count: int = 48
    all_observed_support_required: bool = True

    def __post_init__(self) -> None:
        if (
            self.context_sessions != 60
            or self.input_channels != len(MARKET_CHANNELS_V1)
            or self.patch_length != 12
            or self.patch_stride != 12
            or self.d_model != 128
            or self.num_attention_heads != 16
            or self.num_hidden_layers != 3
            or self.ffn_dim != 512
            or self.source_context_length != 512
            or self.source_position_count != 43
            or self.position_row_indices != (0, 38, 39, 40, 41, 42)
            or self.output_token_count != 48
            or self.all_observed_support_required is not True
        ):
            raise ModelContractError("IBM PatchTST adapter differs from its amendment")


def _require_source_config(value: Mapping[str, object], config: IBMGranitePatchTSTAdapterConfig) -> None:
    expected = {
        "model_type": "patchtst",
        "context_length": config.source_context_length,
        "num_input_channels": 7,
        "patch_length": config.patch_length,
        "patch_stride": config.patch_stride,
        "d_model": config.d_model,
        "num_attention_heads": config.num_attention_heads,
        "num_hidden_layers": config.num_hidden_layers,
        "ffn_dim": config.ffn_dim,
        "positional_encoding_type": "sincos",
        "use_cls_token": True,
        "share_embedding": True,
        "channel_attention": False,
        "norm_type": "batchnorm",
        "scaling": "std",
        "prediction_length": 96,
    }
    if any(value.get(name) != expected_value for name, expected_value in expected.items()):
        raise ModelContractError("IBM PatchTST source configuration differs from audit")


def _checkpoint_state(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    if load_file is None:
        raise ModelContractError("Install the model dependencies before loading IBM PatchTST")
    try:
        state = load_file(path, device="cpu")
    except (OSError, ValueError, RuntimeError) as error:
        raise ModelContractError("IBM PatchTST safetensors is unreadable") from error
    names = set(state)
    if len(state) != 72 or names.intersection(_HEAD_TENSORS) != _HEAD_TENSORS:
        raise ModelContractError("IBM PatchTST checkpoint tensor inventory differs")
    if names - _HEAD_TENSORS != {name for name in names if name.startswith("model.")}:
        raise ModelContractError("IBM PatchTST checkpoint contains an unexpected tensor")
    encoder = {
        name.removeprefix("model."): tensor
        for name, tensor in state.items()
        if name.startswith("model.")
    }
    if len(encoder) != 70:
        raise ModelContractError("IBM PatchTST encoder tensor count differs")
    return state, encoder


class IBMGranitePatchTSTMarketEncoder(_ModuleBase):
    """Expose the IBM model's channel/patch states and discard its forecast head."""

    revision = IBM_PATCHTST_REVISION

    def __init__(self, *, model: Any, config: IBMGranitePatchTSTAdapterConfig) -> None:
        super().__init__()
        self.model = model
        self.config = config

    @classmethod
    def from_local_snapshot(
        cls,
        snapshot_root: Path,
        *,
        config: IBMGranitePatchTSTAdapterConfig = IBMGranitePatchTSTAdapterConfig(),
    ) -> IBMGranitePatchTSTMarketEncoder:
        if torch is None or PatchTSTConfig is None or PatchTSTModel is None:
            raise ModelContractError("Install the model dependencies before loading IBM PatchTST")
        try:
            root = snapshot_root.expanduser().resolve(strict=True)
            if not root.is_dir() or root.is_symlink():
                raise ModelContractError("IBM PatchTST snapshot must be a real directory")
            source_mapping = json.loads((root / "config.json").read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ModelContractError("IBM PatchTST configuration is unreadable") from error
        if not isinstance(source_mapping, Mapping):
            raise ModelContractError("IBM PatchTST configuration must be an object")
        _require_source_config(source_mapping, config)
        _, checkpoint = _checkpoint_state(root / "model.safetensors")

        adapted_mapping = dict(source_mapping)
        adapted_mapping["context_length"] = config.context_sessions
        adapted_mapping["num_input_channels"] = config.input_channels
        model = PatchTSTModel(PatchTSTConfig.from_dict(adapted_mapping))
        current = model.state_dict()
        if set(current) != set(checkpoint):
            raise ModelContractError("IBM PatchTST adapted encoder tensor names differ")
        shape_mismatches = {
            name
            for name, tensor in checkpoint.items()
            if tensor.shape != current[name].shape
        }
        if shape_mismatches != {_POSITION_NAME}:
            raise ModelContractError("IBM PatchTST learned tensor shape differs")
        loadable = {
            name: tensor
            for name, tensor in checkpoint.items()
            if name != _POSITION_NAME
        }
        incompatible = model.load_state_dict(loadable, strict=False)
        if set(incompatible.missing_keys) != {_POSITION_NAME} or incompatible.unexpected_keys:
            raise ModelContractError("IBM PatchTST learned weight coverage differs")
        learned_names = {
            name for name, parameter in model.named_parameters() if parameter.requires_grad
        }
        if not learned_names.issubset(loadable):
            raise ModelContractError("IBM PatchTST has an unloaded learned parameter")
        source_position = checkpoint[_POSITION_NAME]
        if tuple(source_position.shape) != (
            config.source_position_count,
            config.d_model,
        ):
            raise ModelContractError("IBM PatchTST source position table differs")
        rows = torch.tensor(config.position_row_indices, dtype=torch.long)
        adapted_position = source_position.index_select(0, rows)
        if tuple(adapted_position.shape) != tuple(current[_POSITION_NAME].shape):
            raise ModelContractError("IBM PatchTST adapted position table differs")
        with torch.no_grad():
            model.encoder.positional_encoder.position_enc.copy_(adapted_position)
        for name, tensor in loadable.items():
            if not torch.equal(model.state_dict()[name], tensor):
                raise ModelContractError("IBM PatchTST loaded tensor bytes differ")
        model.requires_grad_(False)
        model.eval()
        if model.training or any(parameter.requires_grad for parameter in model.parameters()):
            raise ModelContractError("IBM PatchTST encoder could not be frozen")
        return cls(model=model, config=config)

    def _row(self, source: MarketModelInput) -> list[list[float]]:
        if len(source.sessions) != self.config.context_sessions:
            raise ModelContractError("Market path length differs from IBM PatchTST")
        rows: list[list[float]] = []
        for session in source.sessions:
            if self.config.all_observed_support_required and not all(session.observed_mask):
                raise ModelContractError("IBM IRVS support contains a missing market value")
            values = [float(value) for value in session.values if value is not None]
            if len(values) != self.config.input_channels:
                raise ModelContractError("IBM PatchTST market channel count differs")
            rows.append(values)
        return rows

    def encode(self, inputs: tuple[MarketModelInput, ...]) -> EncoderState[Any]:
        if torch is None:
            raise ModelContractError("PyTorch is required to run IBM PatchTST")
        if not inputs:
            raise ModelContractError("IBM PatchTST encoder batch cannot be empty")
        parameter = next(self.model.parameters(), None)
        device = parameter.device if parameter is not None else torch.device("cpu")
        values = torch.tensor(
            [self._row(source) for source in inputs],
            dtype=torch.float32,
            device=device,
        )
        if not torch.isfinite(values).all():
            raise ModelContractError("IBM PatchTST input is non-finite")
        observed = torch.ones_like(values, dtype=torch.bool)
        with torch.inference_mode():
            hidden = self.model(
                past_values=values,
                past_observed_mask=observed,
                return_dict=True,
            ).last_hidden_state
        expected = (
            len(inputs),
            self.config.input_channels,
            len(self.config.position_row_indices),
            self.config.d_model,
        )
        if tuple(hidden.shape) != expected or not torch.isfinite(hidden).all():
            raise ModelContractError("IBM PatchTST returned an invalid pre-head state")
        states = hidden.reshape(
            len(inputs),
            self.config.output_token_count,
            self.config.d_model,
        )
        valid_mask = torch.ones(states.shape[:2], dtype=torch.bool, device=device)
        return EncoderState(
            states=states,
            valid_mask=valid_mask,
            hidden_size=self.config.d_model,
            revision=self.revision,
        )


def checkpoint_tensor_names(snapshot_root: Path) -> Sequence[str]:
    """Return only names for audit/tests; never tensor values."""

    state, _ = _checkpoint_state(
        snapshot_root.expanduser().resolve(strict=True) / "model.safetensors"
    )
    return tuple(sorted(state))
