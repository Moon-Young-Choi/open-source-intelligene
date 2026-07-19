"""Strict runtime assembly for the fixed interview research slice.

This module joins existing persisted source/dataset contracts to the new frozen
embedding and head-only training boundaries.  It intentionally contains no
network client and never discovers a "latest" artifact.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from ..artifacts import (
    CorpusSourceLockV1,
    LockedArtifactLoader,
    PersistedArtifactReader,
)
from ..dataset import DatasetArtifactReader, ModelReadyExampleV1, RestoredDatasetBuild
from ..evaluation import (
    CorrectionLineageLoader,
    CorrectionLineageLockV1,
    EvaluationPartition,
    FixedDatasetSplit,
    build_fixed_dataset_split,
)
from ..models.cached_model import CachedDisclosureMarketModel
from ..models.cached_training import (
    CachedTrainingConfig,
    EncodedTrainingBatch,
    collate_encoded_training_batch,
)
from ..models.code_lock import build_model_code_lock
from ..models.embedding_cache import (
    CachedEmbedding,
    EmbeddingCacheInput,
    FrozenEmbeddingCacheReader,
)
from ..models.input_adapter import ModelInputAdapter
from ..models.kobigbird_adapter import KoBigBirdAdapterConfig
from ..models.patchtst_adapter import PatchTSTAdapterConfig
from ..models.revisions import KOBIGBIRD_REVISION, KOBIGBIRD_WEIGHTS, PATCHTST_REVISION
from ..models.torch_components import (
    CrossModalFusion,
    InputConditionedSlotAllocator,
    ProbabilisticPathDecoder,
)
from .contracts import InterviewPlanError, InterviewSlicePlanV1
from .predictions import EncodedInferenceBatch, collate_encoded_inference_batch


@dataclass(frozen=True, slots=True)
class InterviewRuntimeContext:
    """Fully verified dataset, retained lineage registry, and fixed split."""

    plan: InterviewSlicePlanV1
    restored: RestoredDatasetBuild
    split: FixedDatasetSplit
    lineage_lock_id: str


def repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def load_interview_plan(path: Path) -> InterviewSlicePlanV1:
    content = path.expanduser().resolve(strict=True).read_bytes()
    plan = InterviewSlicePlanV1.from_bytes(content)
    if plan.canonical_bytes() != content:
        raise InterviewPlanError("IRVS plan bytes are not canonical")
    return plan


def verified_executable_code_sha256(root: Path | None = None) -> str:
    """Require the checked-in executable lock to match the current code tree."""

    project = (root or repository_root()).expanduser().resolve(strict=True)
    lock_path = project / "configs" / "executable-code-lock.json"
    try:
        persisted = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise InterviewPlanError("Executable code lock is unreadable") from error
    if not isinstance(persisted, dict) or set(persisted) != {
        "schema_version",
        "scope",
        "tree_sha256",
        "files",
    }:
        raise InterviewPlanError("Executable code lock fields differ")
    current = build_model_code_lock(project)
    if persisted["tree_sha256"] != current.tree_sha256:
        raise InterviewPlanError("Executable code lock is stale")
    if persisted["files"] != current.to_mapping()["files"]:
        raise InterviewPlanError("Executable code file manifest is stale")
    return current.tree_sha256


def load_runtime_context(
    *,
    plan_path: Path,
    data_root: Path,
    dataset_output_root: Path,
    dataset_build_id: str,
    dataset_manifest_sha256: str,
    lineage_lock_path: Path,
    expected_lineage_lock_id: str,
) -> InterviewRuntimeContext:
    """Restore every pre-model input by exact ID and build the fixed split."""

    plan = load_interview_plan(plan_path)
    restored = DatasetArtifactReader(dataset_output_root).read(
        expected_build_id=dataset_build_id,
        expected_manifest_sha256=dataset_manifest_sha256,
    )
    if not isinstance(restored.source_lock, CorpusSourceLockV1):
        raise InterviewPlanError("IRVS requires a corpus source lock")
    if restored.source_lock.corpus_plan_id != plan.plan_id:
        raise InterviewPlanError("Dataset corpus source lock differs from the fixed plan")

    reader = PersistedArtifactReader(data_root.expanduser().resolve(strict=True))
    corpus = LockedArtifactLoader(reader).load_corpus(restored.source_lock)
    retained_receipts = tuple(sorted(item.rcept_no for item in restored.result.examples))
    if not retained_receipts or len(set(retained_receipts)) != len(retained_receipts):
        raise InterviewPlanError("Restored dataset receipt support is empty or duplicated")
    by_receipt = {item.rcept_no: item for item in corpus.disclosures}
    if any(receipt not in by_receipt for receipt in retained_receipts):
        raise InterviewPlanError("Restored dataset receipt is absent from the locked DART index")
    retained_disclosures = tuple(by_receipt[receipt] for receipt in retained_receipts)

    lineage_lock = CorrectionLineageLockV1.from_bytes(
        lineage_lock_path.expanduser().resolve(strict=True).read_bytes()
    )
    if lineage_lock.lock_id != expected_lineage_lock_id:
        raise InterviewPlanError("Correction-lineage lock differs from its external ID")
    lineage = CorrectionLineageLoader(reader).load(
        lineage_lock,
        corpus_source_lock_id=restored.source_lock.lock_id,
        disclosures=retained_disclosures,
    )
    split = build_fixed_dataset_split(restored, plan, lineage.registry)
    return InterviewRuntimeContext(
        plan=plan,
        restored=restored,
        split=split,
        lineage_lock_id=lineage_lock.lock_id,
    )


def kobigbird_config(plan: InterviewSlicePlanV1) -> KoBigBirdAdapterConfig:
    return KoBigBirdAdapterConfig(
        chunk_length=plan.encoder.kobigbird_chunk_length,
        max_chunks=plan.encoder.kobigbird_max_chunks,
        inference_chunk_batch_size=plan.encoder.kobigbird_chunk_batch_size,
    )


def patchtst_config(plan: InterviewSlicePlanV1) -> PatchTSTAdapterConfig:
    return PatchTSTAdapterConfig(
        context_sessions=plan.lookback_sessions,
        patch_length=plan.encoder.patchtst_patch_length,
        stride=plan.encoder.patchtst_stride,
        d_model=plan.encoder.patchtst_d_model,
        n_heads=plan.encoder.patchtst_n_heads,
        n_layers=plan.encoder.patchtst_n_layers,
        d_ff=plan.encoder.patchtst_d_ff,
        dropout=float(plan.encoder.patchtst_dropout),
        revin=plan.encoder.patchtst_revin,
    )


def embedding_inputs(context: InterviewRuntimeContext) -> tuple[EmbeddingCacheInput, ...]:
    """Prepare label-free encoder inputs for exactly the retained split support."""

    adapter = ModelInputAdapter()
    examples = context.split.train + context.split.validation + context.split.test
    prepared = tuple(adapter.prepare(example) for example in examples)
    result = tuple(
        EmbeddingCacheInput(
            observation_id=item.provenance.observation_id,
            document=item.document,
            market=item.market,
        )
        for item in prepared
    )
    identifiers = tuple(item.observation_id for item in result)
    expected = tuple(sorted(item.observation_id for item in examples))
    if tuple(sorted(identifiers)) != expected or len(set(identifiers)) != len(identifiers):
        raise InterviewPlanError("Prepared embedding support differs from the fixed split")
    return tuple(sorted(result, key=lambda item: item.observation_id))


def load_cached_support(
    context: InterviewRuntimeContext,
    cache_directory: Path,
    *,
    expected_cache_id: str,
    expected_executable_code_sha256: str,
) -> tuple[dict[str, CachedEmbedding], str]:
    """Strictly restore one cache and require exact fixed-split observation support."""

    reader = FrozenEmbeddingCacheReader(cache_directory)
    artifact = reader.read()
    manifest = artifact.manifest
    if manifest.cache_id != expected_cache_id:
        raise InterviewPlanError("Embedding cache differs from its external ID")
    if manifest.spec.executable_code_sha256 != expected_executable_code_sha256:
        raise InterviewPlanError("Embedding cache executable-code identity is stale")
    expected_identity = (
        context.plan.plan_id,
        context.restored.build_id,
        context.restored.manifest_sha256,
        context.split.split_id,
        context.split.correction_registry_id,
    )
    observed_identity = (
        manifest.spec.plan_id,
        manifest.spec.dataset_build_id,
        manifest.spec.dataset_manifest_sha256,
        manifest.spec.fixed_split_id,
        manifest.spec.correction_registry_id,
    )
    if observed_identity != expected_identity:
        raise InterviewPlanError("Embedding cache belongs to another plan/dataset/split")
    document_identity = manifest.spec.document_encoder
    market_identity = manifest.spec.market_encoder
    encoder_identity = (
        document_identity.component_revision,
        document_identity.model_id,
        document_identity.weight_revision,
        json.loads(document_identity.configuration_json),
        market_identity.component_revision,
        market_identity.initialization_seed,
        json.loads(market_identity.configuration_json),
    )
    expected_encoder_identity = (
        KOBIGBIRD_REVISION,
        KOBIGBIRD_WEIGHTS.model_id,
        KOBIGBIRD_WEIGHTS.revision,
        asdict(kobigbird_config(context.plan)),
        PATCHTST_REVISION,
        context.plan.encoder.patchtst_initialization_seed,
        asdict(patchtst_config(context.plan)),
    )
    if encoder_identity != expected_encoder_identity:
        raise InterviewPlanError("Embedding cache encoder identities differ from the fixed plan")
    expected = tuple(
        sorted(
            item.observation_id
            for item in (
                context.split.train + context.split.validation + context.split.test
            )
        )
    )
    if manifest.spec.observation_ids != expected:
        raise InterviewPlanError("Embedding cache support differs from the fixed split")
    total_tensor_bytes = sum(entry.tensor_byte_count for entry in manifest.entries)
    maximum_resident_bytes = context.plan.training.maximum_memory_gib * 1024**3 // 2
    if total_tensor_bytes > maximum_resident_bytes:
        raise InterviewPlanError("Embedding cache support exceeds the resident-memory budget")
    values = {identifier: reader.load_entry(identifier) for identifier in expected}
    return values, manifest.cache_id


def _targets(
    examples: Sequence[ModelReadyExampleV1],
    horizons: tuple[int, ...],
) -> tuple[tuple[float, ...], ...]:
    return tuple(
        tuple(
            float(example.example.label.target_for(horizon).open_to_close_return)
            for horizon in horizons
        )
        for example in examples
    )


def encoded_training_batches(
    context: InterviewRuntimeContext,
    embeddings: dict[str, CachedEmbedding],
    *,
    partition: EvaluationPartition,
    horizons: tuple[int, ...],
    batch_size: int,
) -> tuple[EncodedTrainingBatch, ...]:
    """Collate only TRAIN/VALIDATION labels with exact cache-row alignment."""

    if partition is EvaluationPartition.TEST:
        raise InterviewPlanError("Final-test labels cannot enter the training batch path")
    if partition not in {EvaluationPartition.TRAIN, EvaluationPartition.VALIDATION}:
        raise InterviewPlanError("Training batches require TRAIN or VALIDATION")
    if batch_size <= 0:
        raise InterviewPlanError("Training batch size must be positive")
    examples = context.split.examples_for(partition)
    batches: list[EncodedTrainingBatch] = []
    for start in range(0, len(examples), batch_size):
        rows = examples[start : start + batch_size]
        try:
            cached = tuple(embeddings[row.observation_id] for row in rows)
        except KeyError as error:
            raise InterviewPlanError("Training row is absent from the embedding cache") from error
        batches.append(
            collate_encoded_training_batch(
                cached,
                _targets(rows, horizons),
                horizons=horizons,
                partition=partition,
            )
        )
    return tuple(batches)


def encoded_inference_batches(
    context: InterviewRuntimeContext,
    embeddings: dict[str, CachedEmbedding],
    *,
    partition: EvaluationPartition,
    horizons: tuple[int, ...],
    batch_size: int,
) -> tuple[EncodedInferenceBatch, ...]:
    """Collate an explicitly inference-only partition, including fixed TEST."""

    if partition not in {
        EvaluationPartition.TRAIN,
        EvaluationPartition.VALIDATION,
        EvaluationPartition.TEST,
    }:
        raise InterviewPlanError("Inference partition is unsupported")
    if batch_size <= 0:
        raise InterviewPlanError("Inference batch size must be positive")
    examples = context.split.examples_for(partition)
    batches: list[EncodedInferenceBatch] = []
    for start in range(0, len(examples), batch_size):
        rows = examples[start : start + batch_size]
        try:
            cached = tuple(embeddings[row.observation_id] for row in rows)
        except KeyError as error:
            raise InterviewPlanError("Inference row is absent from the embedding cache") from error
        batches.append(
            collate_encoded_inference_batch(
                cached,
                _targets(rows, horizons),
                horizons=horizons,
                partition=partition,
            )
        )
    return tuple(batches)


def cached_model_factory(
    context: InterviewRuntimeContext,
    embeddings: dict[str, CachedEmbedding],
) -> Callable[[], CachedDisclosureMarketModel]:
    """Build only the trainable slot/fusion/Gaussian head from cached dimensions."""

    identifiers = tuple(sorted(embeddings))
    if not identifiers:
        raise InterviewPlanError("Cannot build a model without cached embeddings")
    first = embeddings[identifiers[0]]
    document_hidden = int(first.document_states.shape[1])
    market_hidden = int(first.market_states.shape[1])
    if any(
        item.document_states.shape[1] != document_hidden
        or item.market_states.shape[1] != market_hidden
        for item in embeddings.values()
    ):
        raise InterviewPlanError("Embedding hidden dimensions differ across observations")
    plan = context.plan

    def factory() -> CachedDisclosureMarketModel:
        return CachedDisclosureMarketModel(
            slot_allocator=InputConditionedSlotAllocator(
                hidden_size=document_hidden,
                k_max=plan.model.k_max,
                n_heads=plan.model.slot_n_heads,
                revision=first.document_revision,
            ),
            fusion=CrossModalFusion(
                document_hidden_size=document_hidden,
                market_hidden_size=market_hidden,
                fusion_hidden_size=plan.model.fusion_hidden_size,
                n_heads=plan.model.fusion_n_heads,
            ),
            decoder=ProbabilisticPathDecoder(
                hidden_size=plan.model.fusion_hidden_size,
                horizons=plan.horizons,
                minimum_scale=float(plan.model.minimum_scale),
            ),
        )

    return factory


def cached_training_config(plan: InterviewSlicePlanV1) -> CachedTrainingConfig:
    maximum_bytes = plan.training.maximum_memory_gib * 1024**3
    return CachedTrainingConfig(
        seed=plan.training.seed,
        maximum_epochs=plan.training.maximum_epochs,
        maximum_seconds=float(plan.training.maximum_minutes * 60),
        maximum_tensor_bytes_per_batch=maximum_bytes,
        learning_rate=float(plan.training.learning_rate),
        weight_decay=float(plan.training.weight_decay),
        gradient_clip_norm=float(plan.training.gradient_clip_norm),
        early_stopping_patience=plan.training.early_stopping_patience,
        sparsity_coefficient=float(plan.training.sparsity_coefficient),
        diversity_coefficient=float(plan.training.diversity_coefficient),
    )
