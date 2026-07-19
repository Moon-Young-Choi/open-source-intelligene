"""Benchmark one fixed label-free observation on the isolated Intel XPU lane."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from argparse import Namespace
from dataclasses import replace
import torch

from open_source_intelligene.evaluation import EvaluationPartition
from open_source_intelligene.interview.cli import _context
from open_source_intelligene.interview.runtime import (
    embedding_inputs,
    encoder_examples_for_partition,
    ibm_patchtst_config,
    kobigbird_config,
    verified_executable_code_sha256,
)
from open_source_intelligene.interview.xpu_execution import (
    SerialXpuTaskExecutor,
    build_xpu_readiness,
    canonical_json,
    configure_host_threads,
    move_and_bind_xpu_runtimes,
    read_xpu_embedding_experiment,
    require_xpu_ready,
)
from open_source_intelligene.models.contracts import EncoderState
from open_source_intelligene.models.embedding_cache import (
    load_local_ibm_patchtst_runtime,
    load_local_kobigbird_runtime,
)
from open_source_intelligene.project_paths import repository_root


def _print(payload: object) -> None:
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True), flush=True)


def _snapshot(state: EncoderState) -> tuple[torch.Tensor, torch.Tensor]:
    states = state.states.detach().to(device="cpu", dtype=torch.float32).clone()
    mask = state.valid_mask.detach().to(device="cpu", dtype=torch.bool).clone()
    if not torch.isfinite(states).all():
        raise ValueError("XPU benchmark produced non-finite encoder states")
    return states, mask


def _partition_map(context: object) -> dict[str, str]:
    return {
        item.observation_id: partition.value
        for partition in (
            EvaluationPartition.TRAIN,
            EvaluationPartition.VALIDATION,
            EvaluationPartition.TEST,
        )
        for item in encoder_examples_for_partition(context, partition)  # type: ignore[arg-type]
    }


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver-version", required=True)
    parser.add_argument("--target-chunks", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    if args.target_chunks < 1:
        raise ValueError("Target chunks must be positive")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    root = repository_root()
    config = read_xpu_embedding_experiment(root / "configs/interview-xpu-embedding.json")
    readiness = build_xpu_readiness(
        config,
        observed_driver_version=args.driver_version,
    )
    require_xpu_ready(readiness)
    thread_policy = configure_host_threads(config)
    code_sha256 = verified_executable_code_sha256(root)

    support_started = time.perf_counter()
    context = _context(
        Namespace(
            plan=root / "configs/interview-research-slice.json",
            encoder_amendment=root / "configs/interview-ibm-patchtst-amendment.json",
            data_root=root / "data",
            dataset_output_root=root / "data/processed/interview-a6d200",
            dataset_build_id=(
                "6e0270a38fad96d8fe8953d7ba6dcbcebf6529b1813e10676e36ea450fb2a077"
            ),
            dataset_manifest_sha256=(
                "54c48e727202392cefc3958d0a4707d627e61e415b091c38a3f10dffe3e221d0"
            ),
            lineage_lock=root / "artifacts/interview-a6d200/lineage-lock.json",
            lineage_lock_id=(
                "0b1f8014e537e9b0b8b90e2776f767ceab539eb495f148550ed49de1989fd1e6"
            ),
        )
    )
    inputs = embedding_inputs(context)
    document_config = replace(
        kobigbird_config(context.plan, context.encoder_amendment),
        inference_chunk_batch_size=config.kobigbird_chunk_batch_size,
    )
    support_seconds = time.perf_counter() - support_started

    model_load_started = time.perf_counter()
    document_runtime = load_local_kobigbird_runtime(
        root
        / "artifacts/model-snapshots/kobigbird"
        / "8a37e13f8166f9c9ffbd32c4040ef0d919406b66",
        config=document_config,
    )
    plans = tuple(document_runtime.encoder.plan(item.document) for item in inputs)
    candidates = sorted(
        zip(inputs, plans, strict=True),
        key=lambda pair: (
            abs(len(pair[1].chunks) - args.target_chunks),
            len(pair[1].chunks),
            pair[0].observation_id,
        ),
    )
    selected, selected_plan = candidates[0]
    chunk_count = len(selected_plan.chunks)
    market_runtime = load_local_ibm_patchtst_runtime(
        root
        / "artifacts/model-audits/ibm-granite-patchtst"
        / "7fe295d8bc8fbac8041b60ab351882634165517f",
        config=ibm_patchtst_config(context.encoder_amendment),
    )
    model_load_seconds = time.perf_counter() - model_load_started
    partition = _partition_map(context)[selected.observation_id]
    _print(
        {
            "batch_size": config.kobigbird_chunk_batch_size,
            "document_chunks": chunk_count,
            "kobigbird_forward_calls": math.ceil(
                chunk_count / config.kobigbird_chunk_batch_size
            ),
            "partition": partition,
            "stage": "xpu-single-benchmark-selected",
            "target_accessed": False,
        }
    )

    process_started = time.perf_counter()
    with SerialXpuTaskExecutor(
        synchronize=lambda: torch.xpu.synchronize(config.device_index)
    ) as executor:
        transfer_started = time.perf_counter()
        document_runtime, market_runtime = move_and_bind_xpu_runtimes(
            document_runtime,
            market_runtime,
            executor=executor,
            config=config,
        )
        transfer_seconds = time.perf_counter() - transfer_started
        _print({"seconds": round(transfer_seconds, 6), "stage": "xpu-model-transfer-complete"})

        cold_document_started = time.perf_counter()
        cold_document = document_runtime.encoder.encode((selected.document,))
        cold_document_seconds = time.perf_counter() - cold_document_started
        cold_document_snapshot = _snapshot(cold_document)
        _print(
            {
                "seconds": round(cold_document_seconds, 6),
                "stage": "xpu-cold-document-complete",
            }
        )

        cold_market_started = time.perf_counter()
        cold_market = market_runtime.encoder.encode((selected.market,))
        cold_market_seconds = time.perf_counter() - cold_market_started
        cold_market_snapshot = _snapshot(cold_market)
        _print(
            {
                "seconds": round(cold_market_seconds, 6),
                "stage": "xpu-cold-market-complete",
            }
        )

        warm_document_started = time.perf_counter()
        warm_document = document_runtime.encoder.encode((selected.document,))
        warm_document_seconds = time.perf_counter() - warm_document_started
        warm_document_snapshot = _snapshot(warm_document)
        _print(
            {
                "seconds": round(warm_document_seconds, 6),
                "stage": "xpu-warm-document-complete",
            }
        )

        warm_market_started = time.perf_counter()
        warm_market = market_runtime.encoder.encode((selected.market,))
        warm_market_seconds = time.perf_counter() - warm_market_started
        warm_market_snapshot = _snapshot(warm_market)
        scheduler = {**thread_policy, **executor.stats()}

    document_exact = all(
        torch.equal(left, right)
        for left, right in zip(cold_document_snapshot, warm_document_snapshot, strict=True)
    )
    market_exact = all(
        torch.equal(left, right)
        for left, right in zip(cold_market_snapshot, warm_market_snapshot, strict=True)
    )
    if not document_exact or not market_exact:
        raise ValueError("Cold and warm XPU encodings differ bitwise")

    payload = {
        "batch_size": config.kobigbird_chunk_batch_size,
        "cold_document_seconds": round(cold_document_seconds, 6),
        "cold_market_seconds": round(cold_market_seconds, 6),
        "config_id": config.config_id,
        "device_name": readiness["device_name"],
        "document_chunks": chunk_count,
        "document_exact": document_exact,
        "executable_code_sha256": code_sha256,
        "kobigbird_forward_calls": math.ceil(
            chunk_count / config.kobigbird_chunk_batch_size
        ),
        "market_exact": market_exact,
        "model_load_seconds": round(model_load_seconds, 6),
        "observation_id": selected.observation_id,
        "partition": partition,
        "precision": config.precision,
        "process_seconds_after_model_load": round(time.perf_counter() - process_started, 6),
        "scheduler": scheduler,
        "schema_version": 1,
        "stage": "xpu-single-observation-benchmark",
        "support_restore_seconds": round(support_seconds, 6),
        "target_accessed": False,
        "torch_version": str(torch.__version__),
        "transfer_seconds": round(transfer_seconds, 6),
        "warm_document_seconds": round(warm_document_seconds, 6),
        "warm_market_seconds": round(warm_market_seconds, 6),
    }
    receipt_id = hashlib.sha256(canonical_json(payload)).hexdigest()
    receipt = {**payload, "receipt_id": receipt_id}
    receipt_root = root / "artifacts/interview-xpu-a6d200/benchmarks"
    receipt_root.mkdir(parents=True, exist_ok=True)
    receipt_path = receipt_root / f"xpu-single-{receipt_id[:12]}.json"
    content = canonical_json(receipt)
    if receipt_path.exists() and receipt_path.read_bytes() != content:
        raise ValueError("Existing XPU benchmark receipt differs")
    receipt_path.write_bytes(content)
    _print(
        {
            **receipt,
            "observation_id": "redacted-from-console",
            "receipt_path": receipt_path.relative_to(root).as_posix(),
        }
    )


if __name__ == "__main__":
    main()
