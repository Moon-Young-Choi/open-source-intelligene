from __future__ import annotations

import hashlib
import json
import os
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load as load_safetensors
from safetensors.torch import save as save_safetensors
from torch import nn

from open_source_intelligene.document import BlockKind
from open_source_intelligene.models.contracts import (
    MARKET_CHANNELS_V1,
    DocumentBlockModelInput,
    DocumentModelInput,
    EncoderState,
    MarketModelInput,
    MarketSessionModelInput,
    ModelContractError,
)
from open_source_intelligene.models.embedding_cache import (
    KOBIGBIRD_WEIGHT_POLICY_V1,
    PATCHTST_WEIGHT_POLICY_V1,
    EmbeddingCacheBuildSpec,
    EmbeddingCacheInput,
    FileIdentity,
    FrozenEmbeddingCacheReader,
    FrozenEmbeddingCacheWriter,
    FrozenEncoderIdentity,
    FrozenEncoderRuntime,
    LocalSupportArtifact,
    build_deterministic_patchtst_runtime,
    build_kobigbird_local_identity,
)
from open_source_intelligene.models.patchtst_adapter import PatchTSTAdapterConfig
from open_source_intelligene.models.revisions import (
    KOBIGBIRD_REVISION,
    PATCHTST_REVISION,
)


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _tensor_manifest_sha(value: bytes) -> str:
    tensors = load_safetensors(value)
    manifest = [
        {
            "name": name,
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
            "numel": tensor.numel(),
        }
        for name, tensor in sorted(tensors.items())
    ]
    content = (
        json.dumps(
            manifest,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        + "\n"
    ).encode()
    return _sha(content)


def _document(text: str, block_count: int) -> DocumentModelInput:
    return DocumentModelInput(
        blocks=tuple(
            DocumentBlockModelInput(
                source_entry="document.html",
                entry_index=0,
                block_index=index,
                kind=BlockKind.PARAGRAPH,
                text=f"{text}-{index}",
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
            for index in range(block_count)
        )
    )


def _market(length: int) -> MarketModelInput:
    return MarketModelInput(
        sessions=tuple(
            MarketSessionModelInput(
                values=tuple(
                    Decimal(session + channel + 1)
                    for channel in range(len(MARKET_CHANNELS_V1))
                ),
                observed_mask=(True,) * len(MARKET_CHANNELS_V1),
            )
            for session in range(length)
        )
    )


class FakeDocumentEncoder(nn.Module):
    revision = KOBIGBIRD_REVISION

    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Parameter(torch.arange(4, dtype=torch.float32))

    def plan(self, document: DocumentModelInput) -> object:
        content = "|".join(block.text for block in document.blocks).encode()
        return SimpleNamespace(plan_sha256=_sha(content))

    def encode(self, inputs: tuple[DocumentModelInput, ...]) -> EncoderState[torch.Tensor]:
        assert len(inputs) == 1
        positions = len(inputs[0].blocks)
        states = torch.arange(positions * 4, dtype=torch.float32).reshape(1, positions, 4)
        states = states + self.projection.reshape(1, 1, 4)
        return EncoderState(
            states=states,
            valid_mask=torch.ones((1, positions), dtype=torch.bool),
            hidden_size=4,
            revision=self.revision,
        )


class FakeMarketEncoder(nn.Module):
    revision = PATCHTST_REVISION

    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Parameter(torch.arange(3, dtype=torch.float32))

    def encode(self, inputs: tuple[MarketModelInput, ...]) -> EncoderState[torch.Tensor]:
        assert len(inputs) == 1
        positions = len(inputs[0].sessions)
        states = torch.arange(positions * 3, dtype=torch.float32).reshape(1, positions, 3)
        states = states + self.projection.reshape(1, 1, 3)
        return EncoderState(
            states=states,
            valid_mask=torch.ones((1, positions), dtype=torch.bool),
            hidden_size=3,
            revision=self.revision,
        )


def _runtimes() -> tuple[FrozenEncoderRuntime, FrozenEncoderRuntime]:
    document_state = save_safetensors({"weight": torch.zeros(1)})
    document_file = FileIdentity.from_bytes(
        document_state,
        relative_path="model.safetensors",
    )
    document_identity = FrozenEncoderIdentity(
        component_revision=KOBIGBIRD_REVISION,
        weight_policy=KOBIGBIRD_WEIGHT_POLICY_V1,
        configuration_json="{}",
        model_id="local/fake-kobigbird",
        weight_revision="a" * 40,
        initialization_seed=None,
        state_sha256=document_file.sha256,
        tensor_manifest_sha256=_tensor_manifest_sha(document_state),
        files=(document_file,),
    )
    market_state = save_safetensors({"weight": torch.ones(1)})
    market_file = FileIdentity.from_bytes(
        market_state,
        relative_path="s/patchtst.safetensors",
    )
    market_identity = FrozenEncoderIdentity(
        component_revision=PATCHTST_REVISION,
        weight_policy=PATCHTST_WEIGHT_POLICY_V1,
        configuration_json="{}",
        model_id=None,
        weight_revision=None,
        initialization_seed=1729,
        state_sha256=market_file.sha256,
        tensor_manifest_sha256=_tensor_manifest_sha(market_state),
        files=(market_file,),
    )
    document_encoder = FakeDocumentEncoder()
    market_encoder = FakeMarketEncoder()
    document_encoder.requires_grad_(False).eval()
    market_encoder.requires_grad_(False).eval()
    return (
        FrozenEncoderRuntime(document_encoder, document_identity),
        FrozenEncoderRuntime(
            market_encoder,
            market_identity,
            (LocalSupportArtifact(market_file, market_state),),
        ),
    )


def _spec_and_inputs() -> tuple[EmbeddingCacheBuildSpec, tuple[EmbeddingCacheInput, ...]]:
    document_runtime, market_runtime = _runtimes()
    inputs = (
        EmbeddingCacheInput("1" * 64, _document("private-alpha", 2), _market(3)),
        EmbeddingCacheInput("2" * 64, _document("private-beta", 3), _market(3)),
    )
    spec = EmbeddingCacheBuildSpec(
        plan_id="9" * 64,
        dataset_build_id="d" * 64,
        dataset_manifest_sha256="8" * 64,
        fixed_split_id="7" * 64,
        correction_registry_id="6" * 64,
        executable_code_sha256="e" * 64,
        observation_ids=tuple(item.observation_id for item in inputs),
        document_encoder=document_runtime.identity,
        market_encoder=market_runtime.identity,
        maximum_tensor_bytes_per_observation=100_000,
    )
    return spec, inputs


def test_frozen_embedding_cache_is_strict_deterministic_and_contains_no_raw_text(
    tmp_path: Path,
) -> None:
    spec, inputs = _spec_and_inputs()
    document_runtime, market_runtime = _runtimes()
    writer = FrozenEmbeddingCacheWriter(tmp_path)

    first = writer.build(
        spec,
        inputs,
        document_runtime=document_runtime,
        market_runtime=market_runtime,
    )
    first_bytes = {
        path.relative_to(first.directory).as_posix(): path.read_bytes()
        for path in first.directory.rglob("*")
        if path.is_file()
    }
    second = writer.build(
        spec,
        inputs,
        document_runtime=document_runtime,
        market_runtime=market_runtime,
    )
    second_bytes = {
        path.relative_to(second.directory).as_posix(): path.read_bytes()
        for path in second.directory.rglob("*")
        if path.is_file()
    }

    assert first.manifest.cache_id == second.manifest.cache_id
    assert first_bytes == second_bytes
    assert all(b"private-alpha" not in content for content in first_bytes.values())
    assert all(b"private-beta" not in content for content in first_bytes.values())
    restored = FrozenEmbeddingCacheReader(first.directory).load_entry("2" * 64)
    assert restored.document_states.shape == (3, 4)
    assert restored.market_states.shape == (3, 3)
    assert restored.document_valid_mask.all()
    assert not restored.document_states.requires_grad
    assert document_runtime.encoder.training is False
    assert market_runtime.encoder.training is False
    assert all(not parameter.requires_grad for parameter in document_runtime.encoder.parameters())
    assert all(not parameter.requires_grad for parameter in market_runtime.encoder.parameters())

    changed_inputs = (
        EmbeddingCacheInput("1" * 64, _document("changed-private", 2), _market(3)),
        inputs[1],
    )
    with pytest.raises(ModelContractError, match="input hashes"):
        writer.build(
            spec,
            changed_inputs,
            document_runtime=document_runtime,
            market_runtime=market_runtime,
        )


@pytest.mark.parametrize("relative_path", ("C:/outside.bin", "CON", "s/NUL.bin"))
def test_cache_file_identity_rejects_windows_escape_and_reserved_names(
    relative_path: str,
) -> None:
    with pytest.raises(ModelContractError, match="inside the cache"):
        FileIdentity.from_bytes(b"x", relative_path=relative_path)


def test_embedding_cache_reader_rejects_corruption_and_unexpected_files(
    tmp_path: Path,
) -> None:
    spec, inputs = _spec_and_inputs()
    document_runtime, market_runtime = _runtimes()
    artifact = FrozenEmbeddingCacheWriter(tmp_path).build(
        spec,
        inputs,
        document_runtime=document_runtime,
        market_runtime=market_runtime,
    )
    tensor_path = artifact.directory / artifact.manifest.entries[0].tensor_file.relative_path
    tensor_path.write_bytes(b"corrupt")
    with pytest.raises(ModelContractError, match="bytes differ"):
        FrozenEmbeddingCacheReader(artifact.directory).read()

    other_root = tmp_path / "other"
    artifact = FrozenEmbeddingCacheWriter(other_root).build(
        spec,
        inputs,
        document_runtime=document_runtime,
        market_runtime=market_runtime,
    )
    (artifact.directory / "unexpected.txt").write_text("drift", encoding="utf-8")
    with pytest.raises(ModelContractError, match="missing or unexpected"):
        FrozenEmbeddingCacheReader(artifact.directory).read()


def test_embedding_cache_enforces_per_observation_tensor_budget(tmp_path: Path) -> None:
    spec, inputs = _spec_and_inputs()
    document_runtime, market_runtime = _runtimes()
    constrained = EmbeddingCacheBuildSpec(
        plan_id=spec.plan_id,
        dataset_build_id=spec.dataset_build_id,
        dataset_manifest_sha256=spec.dataset_manifest_sha256,
        fixed_split_id=spec.fixed_split_id,
        correction_registry_id=spec.correction_registry_id,
        executable_code_sha256=spec.executable_code_sha256,
        observation_ids=spec.observation_ids,
        document_encoder=spec.document_encoder,
        market_encoder=spec.market_encoder,
        maximum_tensor_bytes_per_observation=1,
    )

    with pytest.raises(ModelContractError, match="tensor-byte budget"):
        FrozenEmbeddingCacheWriter(tmp_path).build(
            constrained,
            inputs,
            document_runtime=document_runtime,
            market_runtime=market_runtime,
        )


def test_embedding_cache_safely_restarts_incomplete_exact_staging(tmp_path: Path) -> None:
    spec, inputs = _spec_and_inputs()
    document_runtime, market_runtime = _runtimes()
    staging = tmp_path / f".ec-{spec.spec_id[:12]}"
    staging.mkdir()
    (staging / "partial.tmp").write_bytes(b"incomplete")
    events: list[dict[str, object]] = []

    artifact = FrozenEmbeddingCacheWriter(tmp_path, progress=events.append).build(
        spec,
        inputs,
        document_runtime=document_runtime,
        market_runtime=market_runtime,
    )

    assert artifact.directory.is_dir()
    assert not staging.exists()
    assert events[0] == {
        "stage": "embedding-cache-restart",
        "discarded_incomplete_staging": True,
    }


def test_patchtst_random_feature_policy_recreates_identical_frozen_state() -> None:
    workspace_root = Path(__file__).resolve().parents[2]
    fork_root = Path(
        os.environ.get(
            "OPEN_SOURCE_INTELLIGENE_PATCHTST_FORK_ROOT",
            workspace_root / "forks" / "PatchTST",
        )
    )
    if not fork_root.is_dir():
        pytest.skip("Pinned adjacent PatchTST fork is not present")
    config = PatchTSTAdapterConfig(
        context_sessions=6,
        patch_length=3,
        stride=2,
        d_model=8,
        n_heads=2,
        n_layers=1,
        d_ff=16,
        dropout=0.0,
    )

    first = build_deterministic_patchtst_runtime(fork_root, config=config, seed=1729)
    second = build_deterministic_patchtst_runtime(fork_root, config=config, seed=1729)

    assert first.identity == second.identity
    assert first.identity.weight_policy == PATCHTST_WEIGHT_POLICY_V1
    assert first.identity.weight_revision is None
    assert first.support_artifacts[0].content == second.support_artifacts[0].content
    assert all(not parameter.requires_grad for parameter in first.encoder.parameters())


def test_kobigbird_local_identity_requires_complete_safetensors_snapshot(
    tmp_path: Path,
) -> None:
    files = {
        "config.json": b'{"max_position_embeddings":4096,"model_type":"big_bird"}',
        "model.safetensors": save_safetensors({"weight": torch.zeros(2, 2)}),
        "special_tokens_map.json": b"{}",
        "tokenizer.json": b"{}",
        "tokenizer_config.json": b"{}",
        "vocab.txt": b"token\n",
    }
    for name, content in files.items():
        (tmp_path / name).write_bytes(content)

    identity = build_kobigbird_local_identity(tmp_path)

    assert identity.weight_policy == KOBIGBIRD_WEIGHT_POLICY_V1
    assert identity.weight_revision is not None
    assert identity.state_sha256 == _sha(files["model.safetensors"])
    assert {item.relative_path for item in identity.files} == set(files)

    (tmp_path / "model.safetensors").unlink()
    (tmp_path / "pytorch_model.bin").write_bytes(b"pickle weights are forbidden")
    with pytest.raises(ModelContractError, match="unreadable"):
        build_kobigbird_local_identity(tmp_path)
