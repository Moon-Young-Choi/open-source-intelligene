"""Commands for the fixed, local-only interview research model stages."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Callable

import torch

from ..models.embedding_cache import (
    EmbeddingCacheBuildSpec,
    FrozenEmbeddingCacheReader,
    FrozenEmbeddingCacheWriter,
    build_ibm_patchtst_local_identity,
    build_kobigbird_local_identity,
    load_local_ibm_patchtst_runtime,
    load_local_kobigbird_runtime,
)
from ..models.cache_compatibility import (
    EmbeddingCacheCompatibilityReceiptV1,
    read_embedding_cache_compatibility,
)
from ..models.cached_training import (
    CachedEpochRecord,
    load_cached_head_checkpoint,
    train_cached_head,
)
from ..models.revisions import KOBIGBIRD_WEIGHTS
from ..evaluation import EvaluationPartition, FixedSplitExclusionReason
from ..project_paths import (
    require_artifact_path,
    require_data_root,
    require_cache_compatibility_path,
    require_encoder_amendment_path,
    require_plan_path,
    require_processed_path,
    require_xpu_artifact_path,
    require_xpu_experiment_config_path,
    repository_root,
)
from .artifacts import InterviewEvaluationArtifactWriter
from .evaluation import evaluate_irvs5
from .predictions import (
    InterviewPredictionArtifactWriter,
    PredictionArtifactIdentity,
    predict_cached_irvs5,
)
from .preflight import (
    EmbeddingPreflightManifestV1,
    read_embedding_preflight,
    write_embedding_preflight,
)
from .encoder_amendment import read_encoder_amendment
from .training_artifacts import (
    InterviewTrainingArtifactReader,
    InterviewTrainingArtifactWriter,
)
from .visuals import InterviewSvgWriter, LossCurvePoint
from .runtime import (
    cached_model_factory,
    cached_head_forward_smoke,
    cached_training_config,
    embedding_inputs,
    encoder_examples_for_partition,
    encoded_inference_batches,
    encoded_training_batches,
    ibm_patchtst_config,
    kobigbird_config,
    load_interview_plan,
    load_cached_support,
    load_runtime_context,
    verified_executable_code_sha256,
)
from .xpu_execution import (
    SerialXpuTaskExecutor,
    build_run_receipt,
    build_xpu_readiness,
    canonical_json,
    configure_host_threads,
    move_and_bind_xpu_runtimes,
    read_xpu_embedding_experiment,
    require_xpu_ready,
)


def _print(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, sort_keys=True), flush=True)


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


def _write_exact(path: Path, content: bytes) -> None:
    target = path.expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.parent.is_symlink() or not target.parent.is_dir():
        raise ValueError("IRVS report-manifest parent must be a real directory")
    if target.exists():
        if not target.is_file() or target.is_symlink() or target.read_bytes() != content:
            raise ValueError("Existing IRVS report manifest differs")
        return
    with target.open("xb") as output:
        output.write(content)


def _write_new(path: Path, content: bytes, *, label: str) -> str:
    target = path.expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.parent.is_symlink() or not target.parent.is_dir():
        raise ValueError(f"{label} parent must be a real directory")
    if target.exists():
        raise ValueError(f"{label} already exists; the fixed TEST stage cannot reopen")
    with target.open("xb") as output:
        output.write(content)
    return hashlib.sha256(content).hexdigest()


def _fetch_kobigbird(args: argparse.Namespace) -> None:
    plan = load_interview_plan(require_plan_path(args.plan))
    amendment = read_encoder_amendment(require_encoder_amendment_path(args.encoder_amendment))
    if amendment.parent_plan_id != plan.plan_id:
        raise ValueError("KoBigBird amendment belongs to another plan")
    cache_dir = require_artifact_path(args.cache_dir, label="KoBigBird cache")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:  # pragma: no cover - model extra owns this dependency
        raise RuntimeError("Install the model extra before fetching KoBigBird") from error
    path = Path(
        snapshot_download(
            repo_id=plan.encoder.kobigbird_model_id,
            revision=plan.encoder.kobigbird_weight_revision,
            local_dir=str(cache_dir / plan.encoder.kobigbird_weight_revision),
            allow_patterns=(
                "config.json",
                "model.safetensors",
                "special_tokens_map.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.txt",
            ),
        )
    )
    identity = build_kobigbird_local_identity(
        path,
        config=kobigbird_config(plan, amendment),
        weights=KOBIGBIRD_WEIGHTS,
    )
    _print(
        {
            "stage": "kobigbird-ready",
            "model_id": identity.model_id,
            "revision": identity.weight_revision,
            "identity_id": identity.identity_id,
            "snapshot_path": str(path.resolve(strict=True)),
        }
    )


def _fetch_ibm_patchtst(args: argparse.Namespace) -> None:
    amendment = read_encoder_amendment(require_encoder_amendment_path(args.encoder_amendment))
    cache_dir = require_artifact_path(args.cache_dir, label="IBM PatchTST cache")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:  # pragma: no cover - model extra owns this dependency
        raise RuntimeError("Install the model extra before fetching IBM PatchTST") from error
    path = Path(
        snapshot_download(
            repo_id=amendment.model_id,
            revision=amendment.weight_revision,
            local_dir=str(cache_dir / amendment.weight_revision),
            allow_patterns=tuple(item.relative_path for item in amendment.files),
        )
    )
    identity = build_ibm_patchtst_local_identity(
        path,
        config=ibm_patchtst_config(amendment),
    )
    expected_files = tuple(
        (item.relative_path, item.byte_count, item.sha256) for item in amendment.files
    )
    observed_files = tuple(
        (item.relative_path, item.byte_count, item.sha256) for item in identity.files
    )
    if observed_files != expected_files:
        raise ValueError("IBM PatchTST snapshot differs from the amendment")
    _print(
        {
            "stage": "ibm-patchtst-ready",
            "amendment_id": amendment.amendment_id,
            "model_id": identity.model_id,
            "revision": identity.weight_revision,
            "identity_id": identity.identity_id,
            "snapshot_path": str(path.resolve(strict=True)),
        }
    )


def _context(args: argparse.Namespace):
    return load_runtime_context(
        plan_path=require_plan_path(args.plan),
        encoder_amendment_path=require_encoder_amendment_path(args.encoder_amendment),
        data_root=require_data_root(args.data_root),
        dataset_output_root=require_processed_path(args.dataset_output_root),
        dataset_build_id=args.dataset_build_id,
        dataset_manifest_sha256=args.dataset_manifest_sha256,
        lineage_lock_path=require_artifact_path(
            args.lineage_lock,
            label="Correction-lineage lock",
        ),
        expected_lineage_lock_id=args.lineage_lock_id,
    )


def _cache_compatibility(
    args: argparse.Namespace,
) -> EmbeddingCacheCompatibilityReceiptV1:
    return read_embedding_cache_compatibility(
        require_cache_compatibility_path(args.cache_compatibility)
    )


def _embedding_preflight(context, executable_code_sha256: str):
    inputs = embedding_inputs(context)
    split = context.split
    supports = {
        "train": tuple(
            sorted(
                item.observation_id
                for item in encoder_examples_for_partition(context, EvaluationPartition.TRAIN)
            )
        ),
        "validation": tuple(
            sorted(
                item.observation_id
                for item in encoder_examples_for_partition(context, EvaluationPartition.VALIDATION)
            )
        ),
        "test": tuple(
            sorted(
                item.observation_id
                for item in encoder_examples_for_partition(context, EvaluationPartition.TEST)
            )
        ),
    }
    expected_ids = tuple(sorted(value for values in supports.values() for value in values))
    observed_ids = tuple(item.observation_id for item in inputs)
    if observed_ids != expected_ids:
        raise ValueError("Embedding preflight inputs differ from fixed split support")
    exclusion_counts = Counter(item.reason.value for item in split.exclusions)
    manifest = EmbeddingPreflightManifestV1(
        plan_id=context.plan.plan_id,
        corpus_source_lock_id=context.restored.source_lock.lock_id,
        dataset_build_id=context.restored.build_id,
        dataset_manifest_sha256=context.restored.manifest_sha256,
        lineage_lock_id=context.lineage_lock_id,
        correction_registry_id=split.correction_registry_id,
        fixed_split_id=split.split_id,
        fixed_split_policy_id=split.policy_id,
        executable_code_sha256=executable_code_sha256,
        encoder_amendment_id=context.encoder_amendment.amendment_id,
        train_observation_ids=supports["train"],
        validation_observation_ids=supports["validation"],
        test_observation_ids=supports["test"],
        fixed_split_exclusion_counts=tuple(
            (reason.value, exclusion_counts[reason.value])
            for reason in sorted(FixedSplitExclusionReason, key=lambda item: item.value)
        ),
    )
    if (
        manifest.embedding_support_sha256 != context.encoder_amendment.document_support_sha256
        or len(manifest.observation_ids) != context.encoder_amendment.document_support_count
    ):
        raise ValueError("Embedding preflight support differs from encoder amendment")
    return manifest, inputs


def _prepare_embeddings(args: argparse.Namespace) -> None:
    context = _context(args)
    executable_code_sha256 = verified_executable_code_sha256()
    manifest, inputs = _embedding_preflight(context, executable_code_sha256)
    output = require_artifact_path(
        args.preflight_manifest,
        label="Embedding preflight manifest",
    )
    write_embedding_preflight(output, manifest)
    _print(
        {
            "stage": "embedding-preflight-ready",
            "preflight_id": manifest.preflight_id,
            "embedding_support_sha256": manifest.embedding_support_sha256,
            "plan_id": manifest.plan_id,
            "encoder_amendment_id": manifest.encoder_amendment_id,
            "dataset_build_id": manifest.dataset_build_id,
            "lineage_lock_id": manifest.lineage_lock_id,
            "correction_registry_id": manifest.correction_registry_id,
            "fixed_split_id": manifest.fixed_split_id,
            "executable_code_sha256": manifest.executable_code_sha256,
            "partition_counts": {
                "train": len(manifest.train_observation_ids),
                "validation": len(manifest.validation_observation_ids),
                "test": len(manifest.test_observation_ids),
                "fixed_split_excluded": sum(dict(manifest.fixed_split_exclusion_counts).values()),
                "encoder_resource_excluded": len(
                    context.encoder_amendment.document_excluded_observation_ids
                ),
            },
            "embedding_input_count": len(inputs),
            "preflight_manifest": str(output),
            "next_stage": "fetch-kobigbird",
        }
    )


def _build_cache(args: argparse.Namespace) -> None:
    context = _context(args)
    plan = context.plan
    executable_code_sha256 = verified_executable_code_sha256()
    expected_preflight, inputs = _embedding_preflight(
        context,
        executable_code_sha256,
    )
    persisted_preflight = read_embedding_preflight(
        require_artifact_path(
            args.preflight_manifest,
            label="Embedding preflight manifest",
        )
    )
    if persisted_preflight.preflight_id != args.preflight_id:
        raise ValueError("Embedding preflight differs from its external ID")
    if persisted_preflight != expected_preflight:
        raise ValueError("Embedding preflight is stale or belongs to another fixed split")
    document_runtime = load_local_kobigbird_runtime(
        require_artifact_path(args.kobigbird_snapshot, label="KoBigBird snapshot"),
        config=kobigbird_config(plan, context.encoder_amendment),
    )
    document_plans = tuple(document_runtime.encoder.plan(item.document) for item in inputs)
    if len(document_plans) != len(inputs):
        raise ValueError("KoBigBird chunk planning support differs")
    chunk_counts = tuple(len(item.chunks) for item in document_plans)
    if (
        len(document_plans),
        sum(chunk_counts),
        max(chunk_counts),
    ) != (
        context.encoder_amendment.document_support_count,
        context.encoder_amendment.document_support_total_chunks,
        context.encoder_amendment.document_support_maximum_chunks,
    ):
        raise ValueError("KoBigBird chunk audit differs from encoder amendment")
    chunks_by_observation = {
        item.observation_id: chunk_count
        for item, chunk_count in zip(inputs, chunk_counts, strict=True)
    }
    partitions_by_observation = {
        item.observation_id: partition.value
        for partition in (
            EvaluationPartition.TRAIN,
            EvaluationPartition.VALIDATION,
            EvaluationPartition.TEST,
        )
        for item in encoder_examples_for_partition(context, partition)
    }
    market_runtime = load_local_ibm_patchtst_runtime(
        require_artifact_path(
            args.ibm_patchtst_snapshot,
            label="IBM PatchTST snapshot",
        ),
        config=ibm_patchtst_config(context.encoder_amendment),
    )
    expected_market_files = tuple(
        (item.relative_path, item.byte_count, item.sha256)
        for item in context.encoder_amendment.files
    )
    observed_market_files = tuple(
        (item.relative_path, item.byte_count, item.sha256) for item in market_runtime.identity.files
    )
    if observed_market_files != expected_market_files:
        raise ValueError("IBM PatchTST runtime differs from the encoder amendment")
    spec = EmbeddingCacheBuildSpec(
        plan_id=plan.plan_id,
        dataset_build_id=context.restored.build_id,
        dataset_manifest_sha256=context.restored.manifest_sha256,
        fixed_split_id=context.split.split_id,
        correction_registry_id=context.split.correction_registry_id,
        executable_code_sha256=executable_code_sha256,
        observation_ids=tuple(item.observation_id for item in inputs),
        document_encoder=document_runtime.identity,
        market_encoder=market_runtime.identity,
        maximum_tensor_bytes_per_observation=min(
            512 * 1024**2,
            plan.training.maximum_memory_gib * 1024**3 // 4,
        ),
        encoder_amendment_id=context.encoder_amendment.amendment_id,
    )

    def progress(event: dict[str, object]) -> None:
        if event.get("stage") == "embedding-cache-progress":
            completed = int(event["completed"])
            observation_id = inputs[completed - 1].observation_id
            event = {
                **event,
                "observation_id": observation_id,
                "partition": partitions_by_observation[observation_id],
                "document_chunks": chunks_by_observation[observation_id],
            }
        _print(event)

    artifact = FrozenEmbeddingCacheWriter(
        require_artifact_path(args.cache_root, label="Embedding cache root"),
        progress=progress,
    ).build(
        spec,
        inputs,
        document_runtime=document_runtime,
        market_runtime=market_runtime,
    )
    _print(
        {
            "stage": "embedding-cache-complete",
            "preflight_id": persisted_preflight.preflight_id,
            "plan_id": plan.plan_id,
            "encoder_amendment_id": context.encoder_amendment.amendment_id,
            "dataset_build_id": context.restored.build_id,
            "split_id": context.split.split_id,
            "embedding_cache_id": artifact.manifest.cache_id,
            "embedding_cache_manifest_sha256": hashlib.sha256(
                (artifact.directory / "cache-manifest.json").read_bytes()
            ).hexdigest(),
            "observation_count": len(artifact.manifest.entries),
            "partition_counts": {
                "train": sum(
                    value == EvaluationPartition.TRAIN.value
                    for value in partitions_by_observation.values()
                ),
                "validation": sum(
                    value == EvaluationPartition.VALIDATION.value
                    for value in partitions_by_observation.values()
                ),
                "test": sum(
                    value == EvaluationPartition.TEST.value
                    for value in partitions_by_observation.values()
                ),
                "fixed_split_excluded": len(context.split.exclusions),
                "encoder_resource_excluded": len(
                    context.encoder_amendment.document_excluded_observation_ids
                ),
            },
            "document_weight_policy": artifact.manifest.spec.document_encoder.weight_policy,
            "market_weight_policy": artifact.manifest.spec.market_encoder.weight_policy,
            "document_chunk_plan": {
                "document_count": len(document_plans),
                "total_chunks": sum(chunk_counts),
                "maximum_chunks": max(chunk_counts),
                "truncated_documents": 0,
            },
            "directory": str(artifact.directory),
        }
    )


def _xpu_doctor(args: argparse.Namespace) -> None:
    config = read_xpu_embedding_experiment(
        require_xpu_experiment_config_path(args.xpu_config)
    )
    readiness = build_xpu_readiness(
        config,
        observed_driver_version=args.driver_version,
    )
    output = require_xpu_artifact_path(args.output, label="XPU readiness receipt")
    _write_exact(output, canonical_json(readiness))
    _print({**readiness, "output": str(output)})


def _build_xpu_cache(args: argparse.Namespace) -> None:
    config = read_xpu_embedding_experiment(
        require_xpu_experiment_config_path(args.xpu_config)
    )
    readiness = build_xpu_readiness(
        config,
        observed_driver_version=args.driver_version,
    )
    require_xpu_ready(readiness)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    thread_policy = configure_host_threads(config)

    context = _context(args)
    plan = context.plan
    if (
        config.parent_plan_id != plan.plan_id
        or config.parent_encoder_amendment_id != context.encoder_amendment.amendment_id
    ):
        raise ValueError("XPU experiment belongs to another fixed IRVS boundary")
    executable_code_sha256 = verified_executable_code_sha256()
    expected_preflight, inputs = _embedding_preflight(context, executable_code_sha256)
    persisted_preflight = read_embedding_preflight(
        require_xpu_artifact_path(
            args.preflight_manifest,
            label="XPU embedding preflight manifest",
        )
    )
    if (
        persisted_preflight.preflight_id != args.preflight_id
        or persisted_preflight != expected_preflight
    ):
        raise ValueError("XPU embedding preflight is stale or foreign")

    cpu_cache_directory = require_artifact_path(
        args.cpu_cache_directory,
        label="Existing CPU embedding cache",
    )
    cpu_cache = FrozenEmbeddingCacheReader(cpu_cache_directory).read()
    cpu_manifest_path = cpu_cache.directory / "cache-manifest.json"
    cpu_manifest_before = hashlib.sha256(cpu_manifest_path.read_bytes()).hexdigest()
    if (
        cpu_cache.manifest.cache_id != config.parent_cpu_cache_id
        or cpu_manifest_before != config.parent_cpu_cache_manifest_sha256
    ):
        raise ValueError("Existing CPU cache differs from the XPU parent boundary")

    document_config = replace(
        kobigbird_config(plan, context.encoder_amendment),
        inference_chunk_batch_size=config.kobigbird_chunk_batch_size,
    )
    document_runtime = load_local_kobigbird_runtime(
        require_artifact_path(args.kobigbird_snapshot, label="KoBigBird snapshot"),
        config=document_config,
    )
    document_plans = tuple(document_runtime.encoder.plan(item.document) for item in inputs)
    chunk_counts = tuple(len(item.chunks) for item in document_plans)
    if (
        len(document_plans),
        sum(chunk_counts),
        max(chunk_counts),
    ) != (
        context.encoder_amendment.document_support_count,
        context.encoder_amendment.document_support_total_chunks,
        context.encoder_amendment.document_support_maximum_chunks,
    ):
        raise ValueError("XPU KoBigBird chunk support differs from the parent amendment")
    chunks_by_observation = {
        item.observation_id: chunk_count
        for item, chunk_count in zip(inputs, chunk_counts, strict=True)
    }
    partitions_by_observation = {
        item.observation_id: partition.value
        for partition in (
            EvaluationPartition.TRAIN,
            EvaluationPartition.VALIDATION,
            EvaluationPartition.TEST,
        )
        for item in encoder_examples_for_partition(context, partition)
    }
    market_runtime = load_local_ibm_patchtst_runtime(
        require_artifact_path(
            args.ibm_patchtst_snapshot,
            label="IBM PatchTST snapshot",
        ),
        config=ibm_patchtst_config(context.encoder_amendment),
    )
    expected_market_files = tuple(
        (item.relative_path, item.byte_count, item.sha256)
        for item in context.encoder_amendment.files
    )
    observed_market_files = tuple(
        (item.relative_path, item.byte_count, item.sha256)
        for item in market_runtime.identity.files
    )
    if observed_market_files != expected_market_files:
        raise ValueError("XPU IBM PatchTST runtime differs from the encoder amendment")

    spec = EmbeddingCacheBuildSpec(
        plan_id=plan.plan_id,
        dataset_build_id=context.restored.build_id,
        dataset_manifest_sha256=context.restored.manifest_sha256,
        fixed_split_id=context.split.split_id,
        correction_registry_id=context.split.correction_registry_id,
        executable_code_sha256=executable_code_sha256,
        observation_ids=tuple(item.observation_id for item in inputs),
        document_encoder=document_runtime.identity,
        market_encoder=market_runtime.identity,
        maximum_tensor_bytes_per_observation=min(
            512 * 1024**2,
            plan.training.maximum_memory_gib * 1024**3 // 4,
        ),
        encoder_amendment_id=context.encoder_amendment.amendment_id,
    )
    cache_root = require_xpu_artifact_path(args.cache_root, label="XPU embedding cache root")
    receipt_root = require_xpu_artifact_path(args.receipt_root, label="XPU run receipt root")

    def progress(event: dict[str, object]) -> None:
        if event.get("stage") == "embedding-cache-progress":
            completed = int(event["completed"])
            observation_id = inputs[completed - 1].observation_id
            event = {
                **event,
                "backend": config.device,
                "document_chunk_batch_size": config.kobigbird_chunk_batch_size,
                "document_chunks": chunks_by_observation[observation_id],
                "observation_id": observation_id,
                "partition": partitions_by_observation[observation_id],
            }
        _print(event)

    started = time.perf_counter()
    with SerialXpuTaskExecutor(
        synchronize=lambda: torch.xpu.synchronize(config.device_index)
    ) as executor:
        document_runtime, market_runtime = move_and_bind_xpu_runtimes(
            document_runtime,
            market_runtime,
            executor=executor,
            config=config,
        )
        artifact = FrozenEmbeddingCacheWriter(cache_root, progress=progress).build(
            spec,
            inputs,
            document_runtime=document_runtime,
            market_runtime=market_runtime,
        )
        by_id = {item.observation_id: item for item in inputs}
        audit_ids = tuple(
            next(
                observation_id
                for observation_id in spec.observation_ids
                if partitions_by_observation[observation_id] == partition.value
            )
            for partition in (
                EvaluationPartition.TRAIN,
                EvaluationPartition.VALIDATION,
                EvaluationPartition.TEST,
            )
        )
        cache_reader = FrozenEmbeddingCacheReader(artifact.directory)
        determinism_rows: list[dict[str, object]] = []
        for observation_id in audit_ids:
            source = by_id[observation_id]
            document_state = document_runtime.encoder.encode((source.document,))
            market_state = market_runtime.encoder.encode((source.market,))
            cached = cache_reader.load_entry(observation_id)
            document_exact = torch.equal(
                document_state.states[0].detach().to(device="cpu", dtype=torch.float32),
                cached.document_states,
            ) and torch.equal(
                document_state.valid_mask[0].detach().to(device="cpu", dtype=torch.bool),
                cached.document_valid_mask,
            )
            market_exact = torch.equal(
                market_state.states[0].detach().to(device="cpu", dtype=torch.float32),
                cached.market_states,
            ) and torch.equal(
                market_state.valid_mask[0].detach().to(device="cpu", dtype=torch.bool),
                cached.market_valid_mask,
            )
            if not document_exact or not market_exact:
                raise ValueError("XPU re-encoding differs bitwise from the new cache")
            determinism_rows.append(
                {
                    "document_exact": document_exact,
                    "market_exact": market_exact,
                    "observation_id": observation_id,
                    "partition": partitions_by_observation[observation_id],
                }
            )
        scheduler_stats = executor.stats()
    cache_build_seconds = time.perf_counter() - started

    cpu_cache_after = FrozenEmbeddingCacheReader(cpu_cache_directory).read()
    cpu_manifest_after = hashlib.sha256(cpu_manifest_path.read_bytes()).hexdigest()
    if cpu_cache_after.manifest.cache_id != config.parent_cpu_cache_id:
        raise ValueError("Existing CPU cache identity changed during the XPU run")
    cache_manifest_sha256 = hashlib.sha256(
        (artifact.directory / "cache-manifest.json").read_bytes()
    ).hexdigest()
    scheduler = {**thread_policy, **scheduler_stats}
    receipt = build_run_receipt(
        {
            "cache_build_seconds": round(cache_build_seconds, 6),
            "cache_directory": artifact.directory.relative_to(repository_root()).as_posix(),
            "cache_id": artifact.manifest.cache_id,
            "cache_manifest_sha256": cache_manifest_sha256,
            "cache_spec_id": artifact.manifest.spec.spec_id,
            "config_id": config.config_id,
            "cpu_cache_id": config.parent_cpu_cache_id,
            "cpu_cache_manifest_sha256_after": cpu_manifest_after,
            "cpu_cache_manifest_sha256_before": cpu_manifest_before,
            "device_name": readiness["device_name"],
            "determinism_audit": determinism_rows,
            "document_chunk_batch_size": config.kobigbird_chunk_batch_size,
            "document_chunk_count": sum(chunk_counts),
            "executable_code_sha256": executable_code_sha256,
            "observation_count": len(inputs),
            "parent_encoder_amendment_id": context.encoder_amendment.amendment_id,
            "parent_plan_id": plan.plan_id,
            "precision": config.precision,
            "preflight_id": persisted_preflight.preflight_id,
            "scheduler": scheduler,
            "target_accessed": False,
            "torch_version": str(torch.__version__),
        }
    )
    receipt_path = receipt_root / f"xpu-run-{str(receipt['run_id'])[:12]}.json"
    _write_exact(receipt_path, canonical_json(receipt))
    _print(
        {
            "cache_build_seconds": receipt["cache_build_seconds"],
            "cpu_cache_unchanged": True,
            "device_name": receipt["device_name"],
            "document_chunk_batch_size": receipt["document_chunk_batch_size"],
            "embedding_cache_id": receipt["cache_id"],
            "observation_count": receipt["observation_count"],
            "receipt_path": str(receipt_path),
            "run_id": receipt["run_id"],
            "scheduler": scheduler,
            "stage": "xpu-embedding-cache-complete",
            "target_accessed": False,
        }
    )
def _verify_cache_ready(args: argparse.Namespace) -> None:
    context = _context(args)
    code_sha256 = verified_executable_code_sha256()
    receipt = _cache_compatibility(args)
    embeddings, cache_id, compatibility_id = load_cached_support(
        context,
        require_artifact_path(
            args.embedding_cache_directory,
            label="Embedding cache directory",
        ),
        expected_cache_id=args.embedding_cache_id,
        compatibility_receipt=receipt,
    )
    smoke = cached_head_forward_smoke(context, embeddings)
    _print(
        {
            "stage": "embedding-cache-training-ready",
            "plan_id": context.plan.plan_id,
            "encoder_amendment_id": context.encoder_amendment.amendment_id,
            "embedding_cache_id": cache_id,
            "embedding_cache_compatibility_id": compatibility_id,
            "executable_code_sha256": code_sha256,
            "observation_count": len(embeddings),
            "partition_counts": {
                "train": len(encoder_examples_for_partition(context, EvaluationPartition.TRAIN)),
                "validation": len(
                    encoder_examples_for_partition(context, EvaluationPartition.VALIDATION)
                ),
                "test": len(encoder_examples_for_partition(context, EvaluationPartition.TEST)),
                "encoder_resource_excluded": len(
                    context.encoder_amendment.document_excluded_observation_ids
                ),
            },
            "smoke": smoke,
            "next_stage": "train",
        }
    )


def _require_smoke_validation_improvement(
    history: tuple[CachedEpochRecord, ...],
) -> None:
    if (
        len(history) < 2
        or min(record.validation_nll for record in history[1:])
        >= history[0].validation_nll
    ):
        raise ValueError(
            "Real cached-embedding smoke fit did not reduce validation NLL"
        )


def _train(args: argparse.Namespace) -> None:
    context = _context(args)
    current_code_sha256 = verified_executable_code_sha256()
    receipt = _cache_compatibility(args)
    embeddings, embedding_cache_id, compatibility_id = load_cached_support(
        context,
        require_artifact_path(
            args.embedding_cache_directory,
            label="Embedding cache directory",
        ),
        expected_cache_id=args.embedding_cache_id,
        compatibility_receipt=receipt,
    )
    plan = context.plan
    train_batches = encoded_training_batches(
        context,
        embeddings,
        partition=EvaluationPartition.TRAIN,
        horizons=plan.horizons,
        batch_size=plan.training.batch_size,
    )
    validation_batches = encoded_training_batches(
        context,
        embeddings,
        partition=EvaluationPartition.VALIDATION,
        horizons=plan.horizons,
        batch_size=plan.training.batch_size,
    )
    factory = cached_model_factory(context, embeddings)
    config = cached_training_config(plan)

    smoke_config = replace(
        config,
        maximum_epochs=min(config.maximum_epochs, 4),
        maximum_seconds=min(config.maximum_seconds, 120.0),
        early_stopping_patience=min(config.early_stopping_patience, 4),
    )
    smoke = train_cached_head(
        factory,
        (train_batches[0],),
        (validation_batches[0],),
        smoke_config,
        embedding_cache_id=embedding_cache_id,
    )
    _require_smoke_validation_improvement(smoke.history)

    result = train_cached_head(
        factory,
        train_batches,
        validation_batches,
        config,
        embedding_cache_id=embedding_cache_id,
    )
    persisted = InterviewTrainingArtifactWriter(
        require_artifact_path(args.training_output_root, label="Training output root")
    ).write(
        result,
        config,
        plan_id=plan.plan_id,
        dataset_build_id=context.restored.build_id,
        dataset_manifest_sha256=context.restored.manifest_sha256,
        lineage_registry_id=context.split.correction_registry_id,
    )
    _print(
        {
            "stage": "head-training-complete",
            "plan_id": plan.plan_id,
            "embedding_cache_id": embedding_cache_id,
            "embedding_cache_compatibility_id": compatibility_id,
            "executable_code_sha256": current_code_sha256,
            "training_run_id": persisted.training_run_id,
            "training_manifest_sha256": persisted.manifest_sha256,
            "checkpoint_sha256": result.checkpoint_sha256,
            "best_epoch": result.best_epoch,
            "best_validation_nll": result.best_validation_nll,
            "trainable_parameter_count": result.run_manifest.trainable_parameter_count,
            "stop_reason": result.run_manifest.stop_reason,
            "runtime_seconds": result.run_manifest.runtime_seconds,
            "smoke_initial_train_loss": smoke.history[0].train_loss,
            "smoke_best_later_train_loss": min(record.train_loss for record in smoke.history[1:]),
            "smoke_initial_validation_nll": smoke.history[0].validation_nll,
            "smoke_best_later_validation_nll": min(
                record.validation_nll for record in smoke.history[1:]
            ),
            "directory": str(persisted.directory),
        }
    )


def _evaluate(args: argparse.Namespace) -> None:
    context = _context(args)
    code_sha256 = verified_executable_code_sha256()
    receipt = _cache_compatibility(args)
    embedding_cache_directory = require_artifact_path(
        args.embedding_cache_directory,
        label="Embedding cache directory",
    )
    training_output_root = require_artifact_path(
        args.training_output_root,
        label="Training output root",
    )
    prediction_output_root = require_artifact_path(
        args.prediction_output_root,
        label="Prediction output root",
    )
    evaluation_output_root = require_artifact_path(
        args.evaluation_output_root,
        label="Evaluation output root",
    )
    plots_root = require_artifact_path(args.plots_root, label="Plot output root")
    report_manifest_path = require_artifact_path(
        args.report_manifest,
        label="Report manifest",
    )
    test_stage_lock_path = require_artifact_path(
        args.test_stage_lock,
        label="TEST-stage lock",
    )
    if report_manifest_path.exists():
        raise ValueError("IRVS report already exists; the fixed TEST stage cannot reopen")
    for output_root in (
        prediction_output_root,
        evaluation_output_root,
        plots_root,
        report_manifest_path.parent,
        test_stage_lock_path.parent,
    ):
        output_root.mkdir(parents=True, exist_ok=True)
        if output_root.is_symlink() or not output_root.is_dir():
            raise ValueError("IRVS evaluation output roots must be real directories")
    embeddings, embedding_cache_id, compatibility_id = load_cached_support(
        context,
        embedding_cache_directory,
        expected_cache_id=args.embedding_cache_id,
        compatibility_receipt=receipt,
    )
    cache = FrozenEmbeddingCacheReader(embedding_cache_directory).read()
    training = InterviewTrainingArtifactReader(training_output_root).read(
        expected_training_run_id=args.training_run_id,
        expected_manifest_sha256=args.training_manifest_sha256,
    )
    plan = context.plan
    expected_training_identity = (
        plan.plan_id,
        context.restored.build_id,
        context.restored.manifest_sha256,
        context.split.correction_registry_id,
        embedding_cache_id,
    )
    observed_training_identity = (
        training.manifest.plan_id,
        training.manifest.dataset_build_id,
        training.manifest.dataset_manifest_sha256,
        training.manifest.lineage_registry_id,
        training.manifest.run_manifest.embedding_cache_id,
    )
    if observed_training_identity != expected_training_identity:
        raise ValueError("Training artifact belongs to another IRVS upstream chain")
    if training.config != cached_training_config(plan):
        raise ValueError("Training artifact config differs from the fixed plan")

    model = cached_model_factory(context, embeddings)().cpu()
    load_cached_head_checkpoint(model, training.checkpoint_bytes)
    model.eval()
    batch_size = plan.training.batch_size
    train_batches = encoded_inference_batches(
        context,
        embeddings,
        partition=EvaluationPartition.TRAIN,
        horizons=plan.horizons,
        batch_size=batch_size,
    )
    validation_batches = encoded_inference_batches(
        context,
        embeddings,
        partition=EvaluationPartition.VALIDATION,
        horizons=plan.horizons,
        batch_size=batch_size,
    )
    test_stage_core = {
        "artifact_kind": "single-fixed-test-stage-lock/v1",
        "schema_version": 1,
        "one_test_stage_marker": "single-test-evaluation-after-validation/v1",
        "plan_id": plan.plan_id,
        "encoder_amendment_id": context.encoder_amendment.amendment_id,
        "executable_code_sha256": code_sha256,
        "dataset_manifest_sha256": context.restored.manifest_sha256,
        "fixed_split_id": context.split.split_id,
        "correction_lineage_lock_id": context.lineage_lock_id,
        "embedding_cache_id": embedding_cache_id,
        "embedding_cache_compatibility_id": compatibility_id,
        "training_run_id": training.manifest.training_run_id,
        "training_manifest_sha256": args.training_manifest_sha256,
        "checkpoint_sha256": training.manifest.run_manifest.checkpoint_sha256,
    }
    test_stage_id = hashlib.sha256(_canonical_json(test_stage_core)).hexdigest()
    test_stage_lock_sha256 = _write_new(
        test_stage_lock_path,
        _canonical_json({"test_stage_id": test_stage_id, **test_stage_core}),
        label="TEST-stage lock",
    )
    test_batches = encoded_inference_batches(
        context,
        embeddings,
        partition=EvaluationPartition.TEST,
        horizons=plan.horizons,
        batch_size=batch_size,
    )
    predictions = predict_cached_irvs5(
        model,
        train_batches=train_batches,
        validation_batches=validation_batches,
        test_batches=test_batches,
    )
    prediction_identity = PredictionArtifactIdentity(
        plan_id=plan.plan_id,
        dataset_manifest_sha256=context.restored.manifest_sha256,
        fixed_split_id=context.split.split_id,
        lineage_lock_id=context.lineage_lock_id,
        embedding_cache_id=embedding_cache_id,
        training_run_id=training.manifest.training_run_id,
        checkpoint_sha256=training.manifest.run_manifest.checkpoint_sha256,
    )
    persisted_predictions = InterviewPredictionArtifactWriter(prediction_output_root).write(
        predictions, prediction_identity
    )
    result = evaluate_irvs5(
        plan_id=plan.plan_id,
        embedding_id=embedding_cache_id,
        model_run_id=training.manifest.training_run_id,
        checkpoint_sha256=training.manifest.run_manifest.checkpoint_sha256,
        train=predictions.train.observations,
        validation=predictions.validation.observations,
        test=predictions.test.observations,
    )
    persisted_evaluation = InterviewEvaluationArtifactWriter(evaluation_output_root).write(result)

    svg_writer = InterviewSvgWriter(plots_root)
    plot_records = [
        svg_writer.write_loss_curve(
            tuple(
                LossCurvePoint(item.epoch, item.train_loss, item.validation_nll)
                for item in training.history
            )
        )
    ]
    for partition_result in (result.validation, result.test):
        for metric in (
            "marginal_gaussian_nll",
            "gaussian_crps",
            "mae",
            "direction_accuracy",
            "interval_coverage_80",
        ):
            plot_records.append(svg_writer.write_metric_chart(partition_result, metric=metric))
    representative = min(
        predictions.test.observations,
        key=lambda item: item.observation_id,
    )
    plot_records.append(svg_writer.write_representative_intervals(representative, result.baselines))
    plot_manifest = [
        {"name": item.path.name, "sha256": item.sha256, "byte_count": item.byte_count}
        for item in sorted(plot_records, key=lambda item: item.path.name)
    ]
    report_core = {
        "artifact_kind": "dart-fsc-interview-research-slice-report/v1",
        "schema_version": 1,
        "plan_id": plan.plan_id,
        "encoder_amendment_id": context.encoder_amendment.amendment_id,
        "executable_code_sha256": code_sha256,
        "corpus_source_lock_id": context.restored.source_lock.lock_id,
        "dataset_build_id": context.restored.build_id,
        "dataset_manifest_sha256": context.restored.manifest_sha256,
        "correction_lineage_lock_id": context.lineage_lock_id,
        "correction_registry_id": context.split.correction_registry_id,
        "fixed_split_id": context.split.split_id,
        "embedding_cache_id": embedding_cache_id,
        "embedding_cache_compatibility_id": compatibility_id,
        "training_run_id": training.manifest.training_run_id,
        "training_manifest_sha256": args.training_manifest_sha256,
        "checkpoint_sha256": training.manifest.run_manifest.checkpoint_sha256,
        "prediction_artifact_id": persisted_predictions.artifact_id,
        "prediction_manifest_sha256": persisted_predictions.manifest_sha256,
        "evaluation_result_id": result.result_id,
        "evaluation_manifest_sha256": persisted_evaluation.manifest_sha256,
        "one_test_stage_marker": result.one_test_stage_marker,
        "test_stage_id": test_stage_id,
        "test_stage_lock_sha256": test_stage_lock_sha256,
        "partition_counts": {
            "train": len(encoder_examples_for_partition(context, EvaluationPartition.TRAIN)),
            "validation": len(
                encoder_examples_for_partition(context, EvaluationPartition.VALIDATION)
            ),
            "test": len(encoder_examples_for_partition(context, EvaluationPartition.TEST)),
            "fixed_split_excluded": len(context.split.exclusions),
            "encoder_resource_excluded": len(
                context.encoder_amendment.document_excluded_observation_ids
            ),
        },
        "encoder_resource_exclusions": {
            "policy": context.encoder_amendment.document_exclusion_policy,
            "observation_ids": list(context.encoder_amendment.document_excluded_observation_ids),
        },
        "fixed_split_exclusions": {
            reason.value: sum(item.reason is reason for item in context.split.exclusions)
            for reason in type(context.split.exclusions[0].reason)
        }
        if context.split.exclusions
        else {},
        "encoder_policies": {
            "document": cache.manifest.spec.document_encoder.weight_policy,
            "market": cache.manifest.spec.market_encoder.weight_policy,
        },
        "plots": plot_manifest,
    }
    report_id = hashlib.sha256(_canonical_json(report_core)).hexdigest()
    _write_exact(
        report_manifest_path,
        _canonical_json({"report_id": report_id, **report_core}),
    )
    _print(
        {
            "stage": "single-test-evaluation-complete",
            "report_id": report_id,
            "prediction_artifact_id": persisted_predictions.artifact_id,
            "evaluation_result_id": result.result_id,
            "evaluation_manifest_sha256": persisted_evaluation.manifest_sha256,
            "one_test_stage_marker": result.one_test_stage_marker,
            "validation_support": len(predictions.validation.observations),
            "test_support": len(predictions.test.observations),
        }
    )


def _add_context_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--encoder-amendment", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--dataset-output-root", required=True, type=Path)
    parser.add_argument("--dataset-build-id", required=True)
    parser.add_argument("--dataset-manifest-sha256", required=True)
    parser.add_argument("--lineage-lock", required=True, type=Path)
    parser.add_argument("--lineage-lock-id", required=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the fixed local stages of the DART x FSC interview slice"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser(
        "fetch-kobigbird",
        help="Download only the pinned KoBigBird safetensors snapshot into a local cache",
    )
    fetch.add_argument("--plan", required=True, type=Path)
    fetch.add_argument("--encoder-amendment", required=True, type=Path)
    fetch.add_argument("--cache-dir", required=True, type=Path)
    fetch.set_defaults(handler=_fetch_kobigbird)

    fetch_ibm = commands.add_parser(
        "fetch-ibm-patchtst",
        help="Download the exact amended IBM PatchTST safetensors snapshot",
    )
    fetch_ibm.add_argument("--encoder-amendment", required=True, type=Path)
    fetch_ibm.add_argument("--cache-dir", required=True, type=Path)
    fetch_ibm.set_defaults(handler=_fetch_ibm_patchtst)

    prepare = commands.add_parser(
        "prepare",
        help="Freeze and persist the exact split/input support before encoder work",
    )
    _add_context_arguments(prepare)
    prepare.add_argument("--preflight-manifest", required=True, type=Path)
    prepare.set_defaults(handler=_prepare_embeddings)

    cache = commands.add_parser(
        "cache",
        help="Build or strictly reuse frozen embeddings for the fixed split",
    )
    _add_context_arguments(cache)
    cache.add_argument("--preflight-manifest", required=True, type=Path)
    cache.add_argument("--preflight-id", required=True)
    cache.add_argument("--kobigbird-snapshot", required=True, type=Path)
    cache.add_argument("--ibm-patchtst-snapshot", required=True, type=Path)
    cache.add_argument("--cache-root", required=True, type=Path)
    cache.set_defaults(handler=_build_cache)

    xpu_doctor = commands.add_parser(
        "xpu-doctor",
        help="Audit the isolated Intel Arc/PyTorch XPU runtime without encoding",
    )
    xpu_doctor.add_argument("--xpu-config", required=True, type=Path)
    xpu_doctor.add_argument("--driver-version", required=True)
    xpu_doctor.add_argument("--output", required=True, type=Path)
    xpu_doctor.set_defaults(handler=_xpu_doctor)

    xpu_cache = commands.add_parser(
        "xpu-cache",
        help="Build a separate batch-four Intel XPU embedding cache",
    )
    _add_context_arguments(xpu_cache)
    xpu_cache.add_argument("--xpu-config", required=True, type=Path)
    xpu_cache.add_argument("--driver-version", required=True)
    xpu_cache.add_argument("--preflight-manifest", required=True, type=Path)
    xpu_cache.add_argument("--preflight-id", required=True)
    xpu_cache.add_argument("--kobigbird-snapshot", required=True, type=Path)
    xpu_cache.add_argument("--ibm-patchtst-snapshot", required=True, type=Path)
    xpu_cache.add_argument("--cpu-cache-directory", required=True, type=Path)
    xpu_cache.add_argument("--cache-root", required=True, type=Path)
    xpu_cache.add_argument("--receipt-root", required=True, type=Path)
    xpu_cache.set_defaults(handler=_build_xpu_cache)

    verify_cache = commands.add_parser(
        "verify-cache",
        help="Verify immutable embeddings and a label-free head-only forward smoke",
    )
    _add_context_arguments(verify_cache)
    verify_cache.add_argument("--embedding-cache-directory", required=True, type=Path)
    verify_cache.add_argument("--embedding-cache-id", required=True)
    verify_cache.add_argument("--cache-compatibility", required=True, type=Path)
    verify_cache.set_defaults(handler=_verify_cache_ready)

    train = commands.add_parser(
        "train",
        help="Smoke-check then fit the fixed CPU head on cached train/validation support",
    )
    _add_context_arguments(train)
    train.add_argument("--embedding-cache-directory", required=True, type=Path)
    train.add_argument("--embedding-cache-id", required=True)
    train.add_argument("--cache-compatibility", required=True, type=Path)
    train.add_argument("--training-output-root", required=True, type=Path)
    train.set_defaults(handler=_train)

    evaluate = commands.add_parser(
        "evaluate",
        help="Load the fixed best head and execute the single validation/test stage",
    )
    _add_context_arguments(evaluate)
    evaluate.add_argument("--embedding-cache-directory", required=True, type=Path)
    evaluate.add_argument("--embedding-cache-id", required=True)
    evaluate.add_argument("--cache-compatibility", required=True, type=Path)
    evaluate.add_argument("--training-output-root", required=True, type=Path)
    evaluate.add_argument("--training-run-id", required=True)
    evaluate.add_argument("--training-manifest-sha256", required=True)
    evaluate.add_argument("--prediction-output-root", required=True, type=Path)
    evaluate.add_argument("--evaluation-output-root", required=True, type=Path)
    evaluate.add_argument("--plots-root", required=True, type=Path)
    evaluate.add_argument("--report-manifest", required=True, type=Path)
    evaluate.add_argument("--test-stage-lock", required=True, type=Path)
    evaluate.set_defaults(handler=_evaluate)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    handler: Callable[[argparse.Namespace], None] = args.handler
    handler(args)


if __name__ == "__main__":
    main()
