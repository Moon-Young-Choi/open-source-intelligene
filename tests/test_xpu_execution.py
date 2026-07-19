from __future__ import annotations

import threading
from pathlib import Path

import pytest
from torch import nn

from open_source_intelligene.interview.contracts import InterviewPlanError
from open_source_intelligene.interview.xpu_execution import (
    SerialXpuTaskExecutor,
    ThreadBoundEncoder,
    XpuEmbeddingExperimentV1,
    build_run_receipt,
    build_xpu_readiness,
    canonical_json,
    read_xpu_embedding_experiment,
    require_xpu_ready,
)
from open_source_intelligene.models.contracts import ModelContractError


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _config() -> XpuEmbeddingExperimentV1:
    return read_xpu_embedding_experiment(
        _repository_root() / "configs" / "interview-xpu-embedding.json"
    )


def test_checked_in_xpu_config_is_canonical_and_batch_four() -> None:
    path = _repository_root() / "configs" / "interview-xpu-embedding.json"
    config = _config()

    assert path.read_bytes() == canonical_json(config.to_mapping())
    assert config.device == "xpu:0"
    assert config.kobigbird_chunk_batch_size == 4
    assert config.execution_seed == 1729
    assert config.deterministic_algorithms is True
    assert config.controller_thread_count == 1
    assert config.xpu_worker_thread_count == 1
    assert config.observation_parallelism == 1
    assert config.task_queue_capacity == 1
    assert config.target_access_permitted is False
    assert len(config.config_id) == 64


def test_xpu_config_rejects_batch_or_target_drift() -> None:
    mapping = _config().to_mapping()
    mapping["kobigbird_chunk_batch_size"] = 8
    with pytest.raises(InterviewPlanError, match="batch size"):
        XpuEmbeddingExperimentV1.from_mapping(mapping)

    mapping = _config().to_mapping()
    mapping["target_access_permitted"] = True
    with pytest.raises(InterviewPlanError, match="cannot access targets"):
        XpuEmbeddingExperimentV1.from_mapping(mapping)


def test_readiness_reports_old_driver_and_cpu_torch_without_encoding() -> None:
    readiness = build_xpu_readiness(
        _config(),
        observed_driver_version="31.0.101.5007",
    )

    assert readiness["ready"] is False
    assert readiness["xpu_available"] is False
    assert "intel-driver-below-minimum" in readiness["reasons"]
    assert "pytorch-xpu-build-mismatch" in readiness["reasons"]
    with pytest.raises(ModelContractError, match="readiness failed"):
        require_xpu_ready(readiness)


def test_serial_executor_uses_one_distinct_worker_and_no_task_overlap() -> None:
    controller_ident = threading.get_ident()
    worker_idents: list[int] = []
    sync_idents: list[int] = []

    def work(value: int) -> int:
        worker_idents.append(threading.get_ident())
        return value * 2

    with SerialXpuTaskExecutor(
        synchronize=lambda: sync_idents.append(threading.get_ident())
    ) as executor:
        assert executor.call("document-encode", work, 2) == 4
        assert executor.call("document-encode", work, 3) == 6
        assert executor.call("market-encode", work, 4) == 8
        stats = executor.stats()

    assert len(set(worker_idents)) == 1
    assert worker_idents[0] != controller_ident
    assert sync_idents == worker_idents
    assert stats["controller_worker_threads_distinct"] is True
    assert stats["maximum_inflight_tasks"] == 1
    assert stats["task_counts"] == {"document-encode": 2, "market-encode": 1}


def test_thread_bound_encoder_routes_forward_but_not_plan() -> None:
    class Encoder(nn.Module):
        revision = "revision"

        def __init__(self) -> None:
            super().__init__()
            self.forward_threads: list[int] = []

        def plan(self, value: object) -> object:
            return value

        def encode(self, values: tuple[object, ...]) -> tuple[object, ...]:
            self.forward_threads.append(threading.get_ident())
            return values

    encoder = Encoder()
    controller_ident = threading.get_ident()
    with SerialXpuTaskExecutor(synchronize=lambda: None) as executor:
        bound = ThreadBoundEncoder(encoder, executor, role="document-encode")
        assert bound.plan("plan") == "plan"
        assert bound.encode(("state",)) == ("state",)

    assert encoder.forward_threads[0] != controller_ident


def _receipt_payload() -> dict[str, object]:
    digest = "a" * 64
    return {
        "cache_build_seconds": 1.25,
        "cache_directory": "artifacts/interview-xpu-a6d200/cache/ec-test",
        "cache_id": digest,
        "cache_manifest_sha256": digest,
        "cache_spec_id": digest,
        "config_id": digest,
        "cpu_cache_id": digest,
        "cpu_cache_manifest_sha256_after": digest,
        "cpu_cache_manifest_sha256_before": digest,
        "device_name": "Intel(R) Arc(TM) Graphics",
        "determinism_audit": [
            {"document_exact": True, "market_exact": True, "partition": "train"}
        ],
        "document_chunk_batch_size": 4,
        "document_chunk_count": 217,
        "executable_code_sha256": digest,
        "observation_count": 36,
        "parent_encoder_amendment_id": digest,
        "parent_plan_id": digest,
        "precision": "float32",
        "preflight_id": digest,
        "scheduler": {"maximum_inflight_tasks": 1},
        "target_accessed": False,
        "torch_version": "2.7.0+xpu",
    }


def test_xpu_run_receipt_binds_unchanged_cpu_cache_and_no_targets() -> None:
    first = build_run_receipt(_receipt_payload())
    second = build_run_receipt(_receipt_payload())
    assert first == second
    assert len(str(first["run_id"])) == 64
    assert first["target_accessed"] is False

    changed = _receipt_payload()
    changed["cpu_cache_manifest_sha256_after"] = "b" * 64
    with pytest.raises(ModelContractError, match="CPU cache changed"):
        build_run_receipt(changed)
