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

import torch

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
from ..models.cache_compatibility import (
    EmbeddingCacheCompatibilityReceiptV1,
    build_encoder_cache_code_lock,
    verify_embedding_cache_compatibility,
)
from ..models.code_lock import build_model_code_lock
from ..models.embedding_cache import (
    CachedEmbedding,
    EmbeddingCacheInput,
    FrozenEmbeddingCacheReader,
)
from ..models.input_adapter import ModelInputAdapter
from ..models.contracts import EncoderState, ModelContractError
from ..models.kobigbird_adapter import KoBigBirdAdapterConfig
from ..models.ibm_patchtst_adapter import IBMGranitePatchTSTAdapterConfig
from ..models.patchtst_adapter import PatchTSTAdapterConfig
from ..models.revisions import (
    IBM_PATCHTST_REVISION,
    IBM_PATCHTST_WEIGHTS,
    KOBIGBIRD_REVISION,
    KOBIGBIRD_WEIGHTS,
)
from ..models.torch_components import (
    CrossModalFusion,
    InputConditionedSlotAllocator,
    ProbabilisticPathDecoder,
)
from .contracts import InterviewPlanError, InterviewSlicePlanV1
from .encoder_amendment import (
    InterviewEncoderAmendmentV1,
    read_encoder_amendment,
)
from .predictions import EncodedInferenceBatch, collate_encoded_inference_batch


@dataclass(frozen=True, slots=True)
class InterviewRuntimeContext:
    """Fully verified dataset, retained lineage registry, and fixed split."""

    plan: InterviewSlicePlanV1
    encoder_amendment: InterviewEncoderAmendmentV1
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
    encoder_amendment_path: Path,
    data_root: Path,
    dataset_output_root: Path,
    dataset_build_id: str,
    dataset_manifest_sha256: str,
    lineage_lock_path: Path,
    expected_lineage_lock_id: str,
) -> InterviewRuntimeContext:
    """Restore every pre-model input by exact ID and build the fixed split."""

    plan = load_interview_plan(plan_path)
    encoder_amendment = read_encoder_amendment(encoder_amendment_path)
    if encoder_amendment.parent_plan_id != plan.plan_id:
        raise InterviewPlanError("Encoder amendment belongs to another IRVS plan")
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
        encoder_amendment=encoder_amendment,
        restored=restored,
        split=split,
        lineage_lock_id=lineage_lock.lock_id,
    )


def kobigbird_config(
    plan: InterviewSlicePlanV1,
    amendment: InterviewEncoderAmendmentV1 | None = None,
) -> KoBigBirdAdapterConfig:
    if amendment is not None and amendment.parent_plan_id != plan.plan_id:
        raise InterviewPlanError("KoBigBird amendment belongs to another plan")
    return KoBigBirdAdapterConfig(
        chunk_length=(
            plan.encoder.kobigbird_chunk_length
            if amendment is None
            else amendment.kobigbird_chunk_length
        ),
        max_chunks=(
            plan.encoder.kobigbird_max_chunks
            if amendment is None
            else amendment.kobigbird_max_chunks
        ),
        inference_chunk_batch_size=(
            plan.encoder.kobigbird_chunk_batch_size
            if amendment is None
            else amendment.kobigbird_inference_chunk_batch_size
        ),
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


def ibm_patchtst_config(
    amendment: InterviewEncoderAmendmentV1,
) -> IBMGranitePatchTSTAdapterConfig:
    return IBMGranitePatchTSTAdapterConfig(
        context_sessions=amendment.context_sessions,
        input_channels=amendment.input_channels,
        patch_length=amendment.patch_length,
        patch_stride=amendment.patch_stride,
        d_model=amendment.d_model,
        num_attention_heads=amendment.num_attention_heads,
        num_hidden_layers=amendment.num_hidden_layers,
        ffn_dim=amendment.ffn_dim,
        source_context_length=amendment.source_context_length,
        source_position_count=amendment.source_position_count,
        position_row_indices=amendment.position_row_indices,
        output_token_count=amendment.output_token_count,
        all_observed_support_required=amendment.all_observed_support_required,
    )


def embedding_inputs(context: InterviewRuntimeContext) -> tuple[EmbeddingCacheInput, ...]:
    """Prepare label-free encoder inputs for exactly the retained split support."""

    adapter = ModelInputAdapter()
    examples = tuple(
        item
        for partition in (
            EvaluationPartition.TRAIN,
            EvaluationPartition.VALIDATION,
            EvaluationPartition.TEST,
        )
        for item in encoder_examples_for_partition(context, partition)
    )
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


def encoder_examples_for_partition(
    context: InterviewRuntimeContext,
    partition: EvaluationPartition,
) -> tuple[ModelReadyExampleV1, ...]:
    """Apply the label-free encoder resource exclusions to one fixed partition."""

    if partition not in {
        EvaluationPartition.TRAIN,
        EvaluationPartition.VALIDATION,
        EvaluationPartition.TEST,
    }:
        raise InterviewPlanError("Encoder support partition is unsupported")
    all_examples = context.split.train + context.split.validation + context.split.test
    available = {item.observation_id for item in all_examples}
    excluded = context.encoder_amendment.document_excluded_observation_ids
    excluded_set = set(excluded)
    if len(excluded_set) != len(excluded) or not excluded_set.issubset(available):
        raise InterviewPlanError("Encoder resource exclusions differ from the fixed split")
    return tuple(
        item
        for item in context.split.examples_for(partition)
        if item.observation_id not in excluded_set
    )


def load_cached_support(
    context: InterviewRuntimeContext,
    cache_directory: Path,
    *,
    expected_cache_id: str,
    compatibility_receipt: EmbeddingCacheCompatibilityReceiptV1,
) -> tuple[dict[str, CachedEmbedding], str, str]:
    """Strictly restore one cache and require exact fixed-split observation support."""

    reader = FrozenEmbeddingCacheReader(cache_directory)
    artifact = reader.read()
    manifest = artifact.manifest
    if manifest.cache_id != expected_cache_id:
        raise InterviewPlanError("Embedding cache differs from its external ID")
    try:
        compatibility_id = verify_embedding_cache_compatibility(
            compatibility_receipt,
            artifact,
            current_encoder_code_lock=build_encoder_cache_code_lock(repository_root()),
        )
    except ModelContractError as error:
        raise InterviewPlanError(
            "Embedding cache compatibility verification failed"
        ) from error
    expected_identity = (
        context.plan.plan_id,
        context.encoder_amendment.amendment_id,
        context.restored.build_id,
        context.restored.manifest_sha256,
        context.split.split_id,
        context.split.correction_registry_id,
    )
    observed_identity = (
        manifest.spec.plan_id,
        manifest.spec.encoder_amendment_id,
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
        market_identity.model_id,
        market_identity.weight_revision,
        market_identity.initialization_seed,
        json.loads(market_identity.configuration_json),
    )
    expected_encoder_identity = (
        KOBIGBIRD_REVISION,
        KOBIGBIRD_WEIGHTS.model_id,
        KOBIGBIRD_WEIGHTS.revision,
        asdict(kobigbird_config(context.plan, context.encoder_amendment)),
        IBM_PATCHTST_REVISION,
        IBM_PATCHTST_WEIGHTS.model_id,
        IBM_PATCHTST_WEIGHTS.revision,
        None,
        json.loads(json.dumps(asdict(ibm_patchtst_config(context.encoder_amendment)))),
    )
    if encoder_identity != expected_encoder_identity:
        raise InterviewPlanError("Embedding cache encoder identities differ from the fixed plan")
    expected_market_files = tuple(
        (item.relative_path, item.byte_count, item.sha256)
        for item in context.encoder_amendment.files
    )
    observed_market_files = tuple(
        (item.relative_path, item.byte_count, item.sha256) for item in market_identity.files
    )
    if observed_market_files != expected_market_files:
        raise InterviewPlanError("Embedding cache IBM asset manifest differs from amendment")
    expected = tuple(item.observation_id for item in embedding_inputs(context))
    if manifest.spec.observation_ids != expected:
        raise InterviewPlanError("Embedding cache support differs from the fixed split")
    total_tensor_bytes = sum(entry.tensor_byte_count for entry in manifest.entries)
    maximum_resident_bytes = context.plan.training.maximum_memory_gib * 1024**3 // 2
    if total_tensor_bytes > maximum_resident_bytes:
        raise InterviewPlanError("Embedding cache support exceeds the resident-memory budget")
    values = {identifier: reader.load_entry(identifier) for identifier in expected}
    return values, manifest.cache_id, compatibility_id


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
    examples = encoder_examples_for_partition(context, partition)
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
    examples = encoder_examples_for_partition(context, partition)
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


def _pad_label_free_cached_states(
    values: Sequence[CachedEmbedding],
    *,
    state_name: str,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    if state_name == "document":
        states = [item.document_states for item in values]
        masks = [item.document_valid_mask for item in values]
    elif state_name == "market":
        states = [item.market_states for item in values]
        masks = [item.market_valid_mask for item in values]
    else:  # pragma: no cover - internal contract
        raise AssertionError("unknown cached state")
    hidden_sizes = {int(item.shape[1]) for item in states}
    if len(hidden_sizes) != 1:
        raise InterviewPlanError(f"Cached {state_name} hidden sizes differ")
    hidden_size = hidden_sizes.pop()
    maximum_positions = max(int(item.shape[0]) for item in states)
    padded = torch.zeros(
        (len(states), maximum_positions, hidden_size),
        dtype=torch.float32,
    )
    valid = torch.zeros((len(states), maximum_positions), dtype=torch.bool)
    for index, (state, mask) in enumerate(zip(states, masks, strict=True)):
        length = int(state.shape[0])
        padded[index, :length] = state
        valid[index, :length] = mask
    return padded, valid, hidden_size


def cached_head_forward_smoke(
    context: InterviewRuntimeContext,
    embeddings: dict[str, CachedEmbedding],
    *,
    batch_size: int = 4,
) -> dict[str, object]:
    """Prove head readiness using cached states only; do not access any target."""

    if batch_size <= 0:
        raise InterviewPlanError("Cached head smoke batch size must be positive")
    identifiers = tuple(
        item.observation_id
        for item in encoder_examples_for_partition(
            context,
            EvaluationPartition.TRAIN,
        )[:batch_size]
    )
    if not identifiers:
        raise InterviewPlanError("Cached head smoke requires TRAIN support")
    try:
        values = tuple(embeddings[identifier] for identifier in identifiers)
    except KeyError as error:
        raise InterviewPlanError("Cached head smoke observation is absent") from error
    document_revisions = {item.document_revision for item in values}
    market_revisions = {item.market_revision for item in values}
    if len(document_revisions) != 1 or len(market_revisions) != 1:
        raise InterviewPlanError("Cached head smoke mixes encoder revisions")
    document_states, document_mask, document_hidden = _pad_label_free_cached_states(
        values,
        state_name="document",
    )
    market_states, market_mask, market_hidden = _pad_label_free_cached_states(
        values,
        state_name="market",
    )
    torch.manual_seed(context.plan.training.seed)
    model = cached_model_factory(context, embeddings)()
    model.assert_head_only_state()
    model.eval()
    with torch.no_grad():
        output = model(
            EncoderState(
                states=document_states,
                valid_mask=document_mask,
                hidden_size=document_hidden,
                revision=document_revisions.pop(),
            ),
            EncoderState(
                states=market_states,
                valid_mask=market_mask,
                hidden_size=market_hidden,
                revision=market_revisions.pop(),
            ),
        )
    mean = output.forecast.mean
    scale = output.forecast.scale_tril
    if (
        tuple(mean.shape) != (len(values), len(context.plan.horizons))
        or tuple(scale.shape)
        != (len(values), len(context.plan.horizons), len(context.plan.horizons))
        or not torch.isfinite(mean).all()
        or not torch.isfinite(scale).all()
        or not torch.all(torch.diagonal(scale, dim1=-2, dim2=-1) > 0)
    ):
        raise InterviewPlanError("Cached head smoke produced an invalid Gaussian output")
    state_names = tuple(sorted(model.state_dict()))
    if any(
        token in name.lower()
        for name in state_names
        for token in ("encoder", "kobigbird", "patchtst")
    ):
        raise InterviewPlanError("Cached head smoke checkpoint boundary contains an encoder")
    return {
        "batch_size": len(values),
        "document_hidden_size": document_hidden,
        "document_max_positions": int(document_states.shape[1]),
        "market_hidden_size": market_hidden,
        "market_positions": int(market_states.shape[1]),
        "mean_shape": list(mean.shape),
        "scale_tril_shape": list(scale.shape),
        "positive_scale_diagonal": True,
        "finite": True,
        "head_only_state_tensor_count": len(state_names),
        "trainable_parameter_count": model.trainable_parameter_count,
        "target_accessed": False,
    }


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
