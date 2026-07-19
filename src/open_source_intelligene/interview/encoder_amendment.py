"""Result-blind parent-bound encoder amendment for the fixed IRVS support."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from ..models.revisions import IBM_PATCHTST_WEIGHT_POLICY_V1
from .contracts import InterviewPlanError


ENCODER_AMENDMENT_SCHEMA_VERSION = 2
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_REVISION = re.compile(r"^[0-9a-f]{40,64}$")
_REQUIRED_FILES = (
    "README.md",
    "config.json",
    "generation_config.json",
    "model.safetensors",
)
_POSITION_ROWS = (0, 38, 39, 40, 41, 42)
DOCUMENT_RESOURCE_EXCLUSION_POLICY_V1 = "maximum-32-kobigbird-chunks-label-free/v1"
_DOCUMENT_RESOURCE_EXCLUDED_OBSERVATION_IDS = (
    "0d36c3907a3652923ecf7cd916cbed8d78e577686f10593995f053f41ed5dd0c",
    "d1d797629587d0bef9f9c9fbccd64fbe784240fa41b7560b26ecd12392ac9770",
)


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _require_sha256(name: str, value: str) -> None:
    if not _SHA256.fullmatch(value):
        raise InterviewPlanError(f"{name} must be a full SHA-256")


@dataclass(frozen=True, slots=True)
class EncoderAssetFileV1:
    relative_path: str
    byte_count: int
    sha256: str

    def __post_init__(self) -> None:
        if self.relative_path not in _REQUIRED_FILES:
            raise InterviewPlanError("IBM amendment contains an unexpected asset path")
        if type(self.byte_count) is not int or self.byte_count <= 0:
            raise InterviewPlanError("IBM amendment asset bytes must be positive")
        _require_sha256("IBM amendment asset SHA-256", self.sha256)

    def to_mapping(self) -> dict[str, object]:
        return {
            "relative_path": self.relative_path,
            "byte_count": self.byte_count,
            "sha256": self.sha256,
        }


@dataclass(frozen=True, slots=True)
class InterviewEncoderAmendmentV1:
    """Replace only DEC-019's random market encoder before any result access."""

    parent_plan_id: str
    model_id: str
    weight_revision: str
    weight_policy: str
    files: tuple[EncoderAssetFileV1, ...]
    kobigbird_chunk_length: int
    kobigbird_max_chunks: int
    kobigbird_inference_chunk_batch_size: int
    document_exclusion_policy: str
    document_excluded_observation_ids: tuple[str, ...]
    document_support_sha256: str
    document_support_count: int
    document_support_total_chunks: int
    document_support_maximum_chunks: int
    lossless_document_chunks: bool
    context_sessions: int
    input_channels: int
    patch_length: int
    patch_stride: int
    d_model: int
    num_attention_heads: int
    num_hidden_layers: int
    ffn_dim: int
    source_context_length: int
    source_position_count: int
    position_row_indices: tuple[int, ...]
    output_token_count: int
    output_hidden_size: int
    checkpoint_tensor_count: int
    encoder_tensor_count: int
    discarded_forecast_head_tensor_count: int
    all_observed_support_required: bool
    forecast_head_used: bool
    frozen: bool
    created_before_validation_or_test_access: bool
    schema_version: int = ENCODER_AMENDMENT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_sha256("IRVS parent plan ID", self.parent_plan_id)
        if not self.model_id.strip():
            raise InterviewPlanError("IBM amendment model ID cannot be blank")
        if not _REVISION.fullmatch(self.weight_revision):
            raise InterviewPlanError("IBM amendment revision must be immutable")
        if self.weight_policy != IBM_PATCHTST_WEIGHT_POLICY_V1:
            raise InterviewPlanError("IBM amendment weight policy differs")
        paths = tuple(item.relative_path for item in self.files)
        if paths != _REQUIRED_FILES:
            raise InterviewPlanError("IBM amendment asset manifest is incomplete or unordered")
        _require_sha256("document support SHA-256", self.document_support_sha256)
        if (
            self.document_exclusion_policy != DOCUMENT_RESOURCE_EXCLUSION_POLICY_V1
            or self.document_excluded_observation_ids != _DOCUMENT_RESOURCE_EXCLUDED_OBSERVATION_IDS
        ):
            raise InterviewPlanError("KoBigBird resource exclusions differ from audit")
        for observation_id in self.document_excluded_observation_ids:
            _require_sha256("KoBigBird resource-excluded observation ID", observation_id)
        if (
            self.kobigbird_chunk_length != 4096
            or self.kobigbird_max_chunks != 32
            or self.kobigbird_inference_chunk_batch_size != 1
            or self.document_support_sha256
            != "347d27880bd28ffb1706f6c445a38ba05304e54277919b54072553aa20304b94"
            or self.document_support_count != 36
            or self.document_support_total_chunks != 217
            or self.document_support_maximum_chunks != 26
            or self.lossless_document_chunks is not True
        ):
            raise InterviewPlanError("KoBigBird execution amendment differs from audit")
        fixed_values = (
            self.context_sessions,
            self.input_channels,
            self.patch_length,
            self.patch_stride,
            self.d_model,
            self.num_attention_heads,
            self.num_hidden_layers,
            self.ffn_dim,
            self.source_context_length,
            self.source_position_count,
            self.output_token_count,
            self.output_hidden_size,
            self.checkpoint_tensor_count,
            self.encoder_tensor_count,
            self.discarded_forecast_head_tensor_count,
        )
        if any(type(value) is not int or value <= 0 for value in fixed_values):
            raise InterviewPlanError("IBM amendment dimensions/counts must be positive")
        if (
            self.context_sessions != 60
            or self.input_channels != 8
            or self.patch_length != 12
            or self.patch_stride != 12
            or self.d_model != 128
            or self.num_attention_heads != 16
            or self.num_hidden_layers != 3
            or self.ffn_dim != 512
            or self.source_context_length != 512
            or self.source_position_count != 43
            or self.position_row_indices != _POSITION_ROWS
            or self.output_token_count != 48
            or self.output_hidden_size != 128
            or self.checkpoint_tensor_count != 72
            or self.encoder_tensor_count != 70
            or self.discarded_forecast_head_tensor_count != 2
        ):
            raise InterviewPlanError("IBM amendment differs from the audited fixed adapter")
        if self.output_token_count != (self.input_channels * len(self.position_row_indices)):
            raise InterviewPlanError("IBM amendment output token count is inconsistent")
        if (
            self.all_observed_support_required is not True
            or self.forecast_head_used is not False
            or self.frozen is not True
            or self.created_before_validation_or_test_access is not True
        ):
            raise InterviewPlanError("IBM amendment safety declarations differ")
        if self.schema_version != ENCODER_AMENDMENT_SCHEMA_VERSION:
            raise InterviewPlanError("Unsupported encoder amendment schema")

    @property
    def amendment_id(self) -> str:
        return hashlib.sha256(self.canonical_bytes(include_amendment_id=False)).hexdigest()

    def to_mapping(self, *, include_amendment_id: bool = True) -> dict[str, object]:
        mapping: dict[str, object] = {
            "schema_version": self.schema_version,
            "stage": "irvs-encoder-amendment",
            "parent_plan_id": self.parent_plan_id,
            "model_id": self.model_id,
            "weight_revision": self.weight_revision,
            "weight_policy": self.weight_policy,
            "files": [item.to_mapping() for item in self.files],
            "document_encoder": {
                "chunk_length": self.kobigbird_chunk_length,
                "max_chunks": self.kobigbird_max_chunks,
                "inference_chunk_batch_size": (self.kobigbird_inference_chunk_batch_size),
                "exclusion_policy": self.document_exclusion_policy,
                "excluded_observation_ids": list(self.document_excluded_observation_ids),
                "support_sha256": self.document_support_sha256,
                "support_count": self.document_support_count,
                "support_total_chunks": self.document_support_total_chunks,
                "support_maximum_chunks": self.document_support_maximum_chunks,
                "lossless_chunks": self.lossless_document_chunks,
                "streaming_block_pooling": True,
            },
            "adapter": {
                "context_sessions": self.context_sessions,
                "input_channels": self.input_channels,
                "patch_length": self.patch_length,
                "patch_stride": self.patch_stride,
                "d_model": self.d_model,
                "num_attention_heads": self.num_attention_heads,
                "num_hidden_layers": self.num_hidden_layers,
                "ffn_dim": self.ffn_dim,
                "source_context_length": self.source_context_length,
                "source_position_count": self.source_position_count,
                "position_row_indices": list(self.position_row_indices),
                "output_token_count": self.output_token_count,
                "output_hidden_size": self.output_hidden_size,
                "all_observed_support_required": self.all_observed_support_required,
                "forecast_head_used": self.forecast_head_used,
                "frozen": self.frozen,
            },
            "checkpoint": {
                "tensor_count": self.checkpoint_tensor_count,
                "encoder_tensor_count": self.encoder_tensor_count,
                "discarded_forecast_head_tensor_count": (self.discarded_forecast_head_tensor_count),
            },
            "created_before_validation_or_test_access": (
                self.created_before_validation_or_test_access
            ),
        }
        if include_amendment_id:
            mapping["amendment_id"] = self.amendment_id
        return mapping

    def canonical_bytes(self, *, include_amendment_id: bool = True) -> bytes:
        return _canonical_json(self.to_mapping(include_amendment_id=include_amendment_id))

    @classmethod
    def from_bytes(cls, content: bytes) -> InterviewEncoderAmendmentV1:
        try:
            value = json.loads(content)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise InterviewPlanError("Encoder amendment is invalid JSON") from error
        expected = {
            "schema_version",
            "stage",
            "parent_plan_id",
            "model_id",
            "weight_revision",
            "weight_policy",
            "files",
            "document_encoder",
            "adapter",
            "checkpoint",
            "created_before_validation_or_test_access",
            "amendment_id",
        }
        if not isinstance(value, Mapping) or set(value) != expected:
            raise InterviewPlanError("Encoder amendment fields differ")
        if value["stage"] != "irvs-encoder-amendment":
            raise InterviewPlanError("Encoder amendment stage differs")
        adapter = value["adapter"]
        document_encoder = value["document_encoder"]
        checkpoint = value["checkpoint"]
        files = value["files"]
        if not isinstance(adapter, Mapping) or set(adapter) != {
            "context_sessions",
            "input_channels",
            "patch_length",
            "patch_stride",
            "d_model",
            "num_attention_heads",
            "num_hidden_layers",
            "ffn_dim",
            "source_context_length",
            "source_position_count",
            "position_row_indices",
            "output_token_count",
            "output_hidden_size",
            "all_observed_support_required",
            "forecast_head_used",
            "frozen",
        }:
            raise InterviewPlanError("Encoder amendment adapter fields differ")
        if not isinstance(document_encoder, Mapping) or set(document_encoder) != {
            "chunk_length",
            "max_chunks",
            "inference_chunk_batch_size",
            "exclusion_policy",
            "excluded_observation_ids",
            "support_sha256",
            "support_count",
            "support_total_chunks",
            "support_maximum_chunks",
            "lossless_chunks",
            "streaming_block_pooling",
        }:
            raise InterviewPlanError("Encoder amendment document fields differ")
        if document_encoder["streaming_block_pooling"] is not True:
            raise InterviewPlanError("Encoder amendment requires streaming block pooling")
        excluded_observation_ids = document_encoder["excluded_observation_ids"]
        if not isinstance(excluded_observation_ids, list):
            raise InterviewPlanError("Encoder amendment exclusions are malformed")
        if not isinstance(checkpoint, Mapping) or set(checkpoint) != {
            "tensor_count",
            "encoder_tensor_count",
            "discarded_forecast_head_tensor_count",
        }:
            raise InterviewPlanError("Encoder amendment checkpoint fields differ")
        if not isinstance(files, list) or any(not isinstance(item, Mapping) for item in files):
            raise InterviewPlanError("Encoder amendment files are malformed")
        assets: list[EncoderAssetFileV1] = []
        for item in files:
            if set(item) != {"relative_path", "byte_count", "sha256"}:
                raise InterviewPlanError("Encoder amendment asset fields differ")
            assets.append(
                EncoderAssetFileV1(
                    relative_path=str(item["relative_path"]),
                    byte_count=int(item["byte_count"]),
                    sha256=str(item["sha256"]),
                )
            )
        rows = adapter["position_row_indices"]
        if not isinstance(rows, list):
            raise InterviewPlanError("Encoder amendment position rows are malformed")
        result = cls(
            schema_version=int(value["schema_version"]),
            parent_plan_id=str(value["parent_plan_id"]),
            model_id=str(value["model_id"]),
            weight_revision=str(value["weight_revision"]),
            weight_policy=str(value["weight_policy"]),
            files=tuple(assets),
            kobigbird_chunk_length=int(document_encoder["chunk_length"]),
            kobigbird_max_chunks=int(document_encoder["max_chunks"]),
            kobigbird_inference_chunk_batch_size=int(
                document_encoder["inference_chunk_batch_size"]
            ),
            document_exclusion_policy=str(document_encoder["exclusion_policy"]),
            document_excluded_observation_ids=tuple(str(item) for item in excluded_observation_ids),
            document_support_sha256=str(document_encoder["support_sha256"]),
            document_support_count=int(document_encoder["support_count"]),
            document_support_total_chunks=int(document_encoder["support_total_chunks"]),
            document_support_maximum_chunks=int(document_encoder["support_maximum_chunks"]),
            lossless_document_chunks=bool(document_encoder["lossless_chunks"]),
            context_sessions=int(adapter["context_sessions"]),
            input_channels=int(adapter["input_channels"]),
            patch_length=int(adapter["patch_length"]),
            patch_stride=int(adapter["patch_stride"]),
            d_model=int(adapter["d_model"]),
            num_attention_heads=int(adapter["num_attention_heads"]),
            num_hidden_layers=int(adapter["num_hidden_layers"]),
            ffn_dim=int(adapter["ffn_dim"]),
            source_context_length=int(adapter["source_context_length"]),
            source_position_count=int(adapter["source_position_count"]),
            position_row_indices=tuple(int(item) for item in rows),
            output_token_count=int(adapter["output_token_count"]),
            output_hidden_size=int(adapter["output_hidden_size"]),
            checkpoint_tensor_count=int(checkpoint["tensor_count"]),
            encoder_tensor_count=int(checkpoint["encoder_tensor_count"]),
            discarded_forecast_head_tensor_count=int(
                checkpoint["discarded_forecast_head_tensor_count"]
            ),
            all_observed_support_required=bool(adapter["all_observed_support_required"]),
            forecast_head_used=bool(adapter["forecast_head_used"]),
            frozen=bool(adapter["frozen"]),
            created_before_validation_or_test_access=bool(
                value["created_before_validation_or_test_access"]
            ),
        )
        if value["amendment_id"] != result.amendment_id:
            raise InterviewPlanError("Encoder amendment ID differs")
        if result.canonical_bytes() != content:
            raise InterviewPlanError("Encoder amendment is not canonical JSON")
        return result


def read_encoder_amendment(path: Path) -> InterviewEncoderAmendmentV1:
    candidate = path.expanduser()
    if candidate.is_symlink():
        raise InterviewPlanError("Encoder amendment cannot be a symlink")
    try:
        target = candidate.resolve(strict=True)
        if not target.is_file():
            raise InterviewPlanError("Encoder amendment must be a regular file")
        content = target.read_bytes()
    except OSError as error:
        raise InterviewPlanError("Encoder amendment is unreadable") from error
    return InterviewEncoderAmendmentV1.from_bytes(content)
