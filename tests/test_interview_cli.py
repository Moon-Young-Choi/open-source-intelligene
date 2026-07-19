from __future__ import annotations

from pathlib import Path

import pytest

from open_source_intelligene.interview.cli import (
    _require_smoke_validation_improvement,
    _write_new,
    build_parser,
)
from open_source_intelligene.models.cached_training import CachedEpochRecord


def test_test_stage_lock_is_write_once_and_evaluate_requires_it(tmp_path: Path) -> None:
    lock = tmp_path / "test-stage-lock.json"
    assert len(_write_new(lock, b'{}\n', label="TEST-stage lock")) == 64
    with pytest.raises(ValueError, match="cannot reopen"):
        _write_new(lock, b'{}\n', label="TEST-stage lock")

    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "evaluate",
                "--plan",
                "plan.json",
                "--encoder-amendment",
                "amendment.json",
                "--data-root",
                "data",
                "--dataset-output-root",
                "processed",
                "--dataset-build-id",
                "a" * 64,
                "--dataset-manifest-sha256",
                "b" * 64,
                "--lineage-lock",
                "lineage.json",
                "--lineage-lock-id",
                "c" * 64,
                "--embedding-cache-directory",
                "cache",
                "--embedding-cache-id",
                "d" * 64,
                "--training-output-root",
                "training",
                "--training-run-id",
                "e" * 64,
                "--training-manifest-sha256",
                "f" * 64,
                "--prediction-output-root",
                "predictions",
                "--evaluation-output-root",
                "evaluation",
                "--plots-root",
                "plots",
                "--report-manifest",
                "report.json",
            ]
        )


def test_prepare_command_exists_and_cache_requires_its_receipt() -> None:
    parser = build_parser()
    context = [
        "--plan",
        "plan.json",
        "--encoder-amendment",
        "amendment.json",
        "--data-root",
        "data",
        "--dataset-output-root",
        "processed",
        "--dataset-build-id",
        "a" * 64,
        "--dataset-manifest-sha256",
        "b" * 64,
        "--lineage-lock",
        "lineage.json",
        "--lineage-lock-id",
        "c" * 64,
    ]
    prepared = parser.parse_args(
        ["prepare", *context, "--preflight-manifest", "preflight.json"]
    )
    assert prepared.command == "prepare"

    assert parser.parse_args(
        [
            "xpu-doctor",
            "--xpu-config",
            "xpu.json",
            "--driver-version",
            "32.0.101.6739",
            "--output",
            "doctor.json",
        ]
    ).command == "xpu-doctor"

    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "cache",
                *context,
                "--kobigbird-snapshot",
                "weights",
                "--ibm-patchtst-snapshot",
                "ibm",
                "--cache-root",
                "cache",
            ]
        )


def test_train_requires_cache_compatibility_receipt() -> None:
    parser = build_parser()
    arguments = [
        "train",
        "--plan",
        "plan.json",
        "--encoder-amendment",
        "amendment.json",
        "--data-root",
        "data",
        "--dataset-output-root",
        "processed",
        "--dataset-build-id",
        "a" * 64,
        "--dataset-manifest-sha256",
        "b" * 64,
        "--lineage-lock",
        "lineage.json",
        "--lineage-lock-id",
        "c" * 64,
        "--embedding-cache-directory",
        "cache",
        "--embedding-cache-id",
        "d" * 64,
        "--training-output-root",
        "training",
    ]
    with pytest.raises(SystemExit):
        parser.parse_args(arguments)

    parsed = parser.parse_args(
        [
            *arguments,
            "--cache-compatibility",
            "configs/interview-embedding-cache-compatibility.json",
        ]
    )
    assert parsed.command == "train"


def test_smoke_gate_uses_the_checkpoint_selection_metric() -> None:
    improving_validation = (
        CachedEpochRecord(epoch=0, train_loss=1.0, validation_nll=100.0),
        CachedEpochRecord(epoch=1, train_loss=50.0, validation_nll=10.0),
    )
    _require_smoke_validation_improvement(improving_validation)

    with pytest.raises(ValueError, match="validation NLL"):
        _require_smoke_validation_improvement(
            (
                CachedEpochRecord(epoch=0, train_loss=2.0, validation_nll=1.0),
                CachedEpochRecord(epoch=1, train_loss=1.0, validation_nll=1.5),
            )
        )
