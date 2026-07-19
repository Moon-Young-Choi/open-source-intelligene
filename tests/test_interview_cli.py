from __future__ import annotations

from pathlib import Path

import pytest

from open_source_intelligene.interview.cli import _write_new, build_parser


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

    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "cache",
                *context,
                "--kobigbird-snapshot",
                "weights",
                "--patchtst-repo",
                "patchtst",
                "--cache-root",
                "cache",
            ]
        )
