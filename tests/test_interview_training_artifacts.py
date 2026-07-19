from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace

import pytest
import torch
from safetensors.torch import load as load_safetensors
from safetensors.torch import save as save_safetensors

from open_source_intelligene.interview.training_artifacts import (
    InterviewTrainingArtifactError,
    InterviewTrainingArtifactReader,
    InterviewTrainingArtifactWriter,
)
from open_source_intelligene.models.cached_training import (
    CachedEpochRecord,
    CachedTrainingConfig,
    CachedTrainingResult,
    CachedTrainingRunManifest,
)


def _canonical(value: object) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    ).encode()


def _sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _config() -> CachedTrainingConfig:
    return CachedTrainingConfig(
        seed=1729,
        maximum_epochs=4,
        maximum_seconds=30.0,
        maximum_tensor_bytes_per_batch=1_000_000,
        learning_rate=0.02,
        weight_decay=0.0,
        gradient_clip_norm=1.0,
        early_stopping_patience=2,
        sparsity_coefficient=0.01,
        diversity_coefficient=0.01,
    )


def _result(
    config: CachedTrainingConfig,
    *,
    checkpoint_bytes: bytes | None = None,
) -> CachedTrainingResult:
    history = (
        CachedEpochRecord(epoch=0, train_loss=2.0, validation_nll=1.5),
        CachedEpochRecord(epoch=1, train_loss=1.0, validation_nll=0.75),
        CachedEpochRecord(epoch=2, train_loss=0.8, validation_nll=0.9),
    )
    checkpoint = checkpoint_bytes or save_safetensors(
        {
            "decoder.bias": torch.tensor([0.25], dtype=torch.float32),
            "fusion.weight": torch.tensor([[1.0, 2.0]], dtype=torch.float32),
            "slot_allocator.weight": torch.tensor([[3.0, 4.0]], dtype=torch.float32),
        }
    )
    tensors = load_safetensors(checkpoint)
    tensor_manifest = [
        {
            "name": name,
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
            "numel": tensor.numel(),
        }
        for name, tensor in sorted(tensors.items())
    ]
    checkpoint_sha256 = _sha(checkpoint)
    run = CachedTrainingRunManifest(
        embedding_cache_id="e" * 64,
        training_config_id=config.config_id,
        train_support_sha256="1" * 64,
        validation_support_sha256="2" * 64,
        history_sha256=_sha(_canonical([asdict(record) for record in history])),
        checkpoint_sha256=checkpoint_sha256,
        checkpoint_tensor_manifest_sha256=_sha(_canonical(tensor_manifest)),
        checkpoint_byte_count=len(checkpoint),
        best_epoch=1,
        best_validation_nll=0.75,
        trainable_parameter_count=sum(tensor.numel() for tensor in tensors.values()),
        stop_reason="maximum_epochs",
        runtime_seconds=1.25,
        torch_version="2.7.0+cpu",
    )
    return CachedTrainingResult(
        best_epoch=1,
        best_validation_nll=0.75,
        history=history,
        checkpoint_sha256=checkpoint_sha256,
        checkpoint_bytes=checkpoint,
        run_manifest=run,
    )


def _write(tmp_path):
    config = _config()
    result = _result(config)
    persisted = InterviewTrainingArtifactWriter(tmp_path).write(
        result,
        config,
        plan_id="a" * 64,
        dataset_build_id="b" * 64,
        dataset_manifest_sha256="c" * 64,
        lineage_registry_id="d" * 64,
    )
    return config, result, persisted


def test_training_artifact_round_trip_is_exact_canonical_and_head_only(tmp_path) -> None:
    config, result, persisted = _write(tmp_path)

    assert {path.name for path in persisted.directory.iterdir()} == {
        "training-config.json",
        "epoch-history.json",
        "head.safetensors",
        "training-manifest.json",
    }
    assert (persisted.directory / "training-config.json").read_bytes() == _canonical(asdict(config))
    assert (persisted.directory / "epoch-history.json").read_bytes() == _canonical(
        [asdict(record) for record in result.history]
    )
    manifest_bytes = (persisted.directory / "training-manifest.json").read_bytes()
    manifest_value = json.loads(manifest_bytes)
    assert manifest_bytes == _canonical(manifest_value)
    assert manifest_value["plan_id"] == "a" * 64
    assert manifest_value["dataset_build_id"] == "b" * 64
    assert manifest_value["dataset_manifest_sha256"] == "c" * 64
    assert manifest_value["lineage_registry_id"] == "d" * 64
    assert manifest_value["training_run"]["embedding_cache_id"] == "e" * 64
    assert manifest_value["training_run"]["training_run_id"] == (
        result.run_manifest.training_run_id
    )
    assert [item["name"] for item in manifest_value["outputs"]] == [
        "epoch-history.json",
        "head.safetensors",
        "training-config.json",
    ]
    assert all(
        tensor["name"].startswith(("slot_allocator.", "fusion.", "decoder."))
        for tensor in manifest_value["checkpoint_tensor_manifest"]
    )

    restored = InterviewTrainingArtifactReader(tmp_path).read(
        expected_training_run_id=persisted.training_run_id,
        expected_manifest_sha256=persisted.manifest_sha256,
    )

    assert restored.config == config
    assert restored.history == result.history
    assert restored.checkpoint_bytes == result.checkpoint_bytes
    assert restored.manifest.run_manifest == result.run_manifest
    assert restored.result == result
    assert (
        InterviewTrainingArtifactWriter(tmp_path).write(
            result,
            config,
            plan_id="a" * 64,
            dataset_build_id="b" * 64,
            dataset_manifest_sha256="c" * 64,
            lineage_registry_id="d" * 64,
        )
        == persisted
    )


def test_training_artifact_put_exact_rejects_changed_binding(tmp_path) -> None:
    config, result, _ = _write(tmp_path)

    with pytest.raises(InterviewTrainingArtifactError, match="differs"):
        InterviewTrainingArtifactWriter(tmp_path).write(
            result,
            config,
            plan_id="f" * 64,
            dataset_build_id="b" * 64,
            dataset_manifest_sha256="c" * 64,
            lineage_registry_id="d" * 64,
        )


def test_training_artifact_reuses_first_runtime_for_same_logical_run(tmp_path) -> None:
    config, result, first = _write(tmp_path)
    repeated_run = replace(result.run_manifest, runtime_seconds=99.0)
    assert repeated_run.training_run_id == result.run_manifest.training_run_id
    repeated_result = replace(result, run_manifest=repeated_run)

    second = InterviewTrainingArtifactWriter(tmp_path).write(
        repeated_result,
        config,
        plan_id="a" * 64,
        dataset_build_id="b" * 64,
        dataset_manifest_sha256="c" * 64,
        lineage_registry_id="d" * 64,
    )

    assert second == first
    restored = InterviewTrainingArtifactReader(tmp_path).read(
        expected_training_run_id=second.training_run_id,
        expected_manifest_sha256=second.manifest_sha256,
    )
    assert restored.manifest.run_manifest.runtime_seconds == 1.25


def test_training_artifact_reader_rejects_extra_tampered_and_noncanonical_files(
    tmp_path,
) -> None:
    _, _, persisted = _write(tmp_path / "x")
    (persisted.directory / "raw-text.txt").write_text("must not be admitted")
    with pytest.raises(InterviewTrainingArtifactError, match="exact file set"):
        InterviewTrainingArtifactReader(tmp_path / "x").read(
            expected_training_run_id=persisted.training_run_id,
            expected_manifest_sha256=persisted.manifest_sha256,
        )

    _, _, persisted = _write(tmp_path / "t")
    config_path = persisted.directory / "training-config.json"
    config_path.write_bytes(config_path.read_bytes().replace(b"1729", b"1730"))
    with pytest.raises(InterviewTrainingArtifactError, match="payload hash"):
        InterviewTrainingArtifactReader(tmp_path / "t").read(
            expected_training_run_id=persisted.training_run_id,
            expected_manifest_sha256=persisted.manifest_sha256,
        )

    _, _, persisted = _write(tmp_path / "n")
    manifest_path = persisted.directory / "training-manifest.json"
    manifest_path.write_bytes(b" " + manifest_path.read_bytes())
    changed_manifest_sha256 = _sha(manifest_path.read_bytes())
    with pytest.raises(InterviewTrainingArtifactError, match="not canonical JSON"):
        InterviewTrainingArtifactReader(tmp_path / "n").read(
            expected_training_run_id=persisted.training_run_id,
            expected_manifest_sha256=changed_manifest_sha256,
        )


def test_training_artifact_writer_rejects_encoder_checkpoint(tmp_path) -> None:
    config = _config()
    checkpoint = save_safetensors({"document_encoder.weight": torch.ones(2, dtype=torch.float32)})

    with pytest.raises(InterviewTrainingArtifactError, match="encoder or non-head"):
        InterviewTrainingArtifactWriter(tmp_path).write(
            _result(config, checkpoint_bytes=checkpoint),
            config,
            plan_id="a" * 64,
            dataset_build_id="b" * 64,
            dataset_manifest_sha256="c" * 64,
            lineage_registry_id="d" * 64,
        )


def test_training_artifact_writer_rejects_safetensors_metadata(tmp_path) -> None:
    config = _config()
    checkpoint = save_safetensors(
        {"decoder.weight": torch.ones(2, dtype=torch.float32)},
        metadata={"source_text": "raw disclosure text must not persist"},
    )

    with pytest.raises(InterviewTrainingArtifactError, match="metadata is forbidden"):
        InterviewTrainingArtifactWriter(tmp_path).write(
            _result(config, checkpoint_bytes=checkpoint),
            config,
            plan_id="a" * 64,
            dataset_build_id="b" * 64,
            dataset_manifest_sha256="c" * 64,
            lineage_registry_id="d" * 64,
        )
