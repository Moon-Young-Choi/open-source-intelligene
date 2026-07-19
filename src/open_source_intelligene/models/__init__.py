"""Framework-neutral model boundaries and input adapters."""

from .code_lock import ModelCodeFile, ModelCodeLock, build_model_code_lock
from .cache_compatibility import (
    ENCODER_CACHE_CODE_PATHS,
    EMBEDDING_CACHE_COMPATIBILITY_POLICY_V1,
    EmbeddingCacheCompatibilityReceiptV1,
    build_encoder_cache_code_lock,
    read_embedding_cache_compatibility,
    verify_embedding_cache_compatibility,
    write_embedding_cache_compatibility,
)
from .contracts import (
    MARKET_CHANNELS_V1,
    MARKET_CHANNEL_SCHEMA_VERSION,
    MODEL_ADAPTER_CONTRACT_VERSION,
    ComponentRevision,
    DocumentBlockModelInput,
    DocumentEncoder,
    DocumentModelInput,
    DynamicSlotAllocator,
    DynamicSlotState,
    EncoderState,
    MarketEncoder,
    MarketModelInput,
    MarketSessionModelInput,
    ModelContractError,
    ModelInputProvenance,
    PretrainedWeightRevision,
    PreparedModelExample,
)
from .document_chunks import (
    DocumentChunkConfig,
    DocumentChunkPlan,
    DocumentTokenChunk,
    build_document_chunk_plan,
)
from .input_adapter import ModelInputAdapter
from .batching import AuditedModelTrainingBatch, build_model_training_batches
from .kobigbird_adapter import KoBigBirdAdapterConfig, KoBigBirdDocumentEncoder
from .patchtst_adapter import PatchTSTAdapterConfig, PatchTSTMarketEncoder
from .ibm_patchtst_adapter import (
    IBMGranitePatchTSTAdapterConfig,
    IBMGranitePatchTSTMarketEncoder,
)
from .revisions import (
    IBM_PATCHTST_REVISION,
    IBM_PATCHTST_WEIGHTS,
    KOBIGBIRD_REVISION,
    KOBIGBIRD_WEIGHTS,
    PATCHTST_REVISION,
)

__all__ = [
    "MARKET_CHANNELS_V1",
    "MARKET_CHANNEL_SCHEMA_VERSION",
    "MODEL_ADAPTER_CONTRACT_VERSION",
    "ComponentRevision",
    "ENCODER_CACHE_CODE_PATHS",
    "EMBEDDING_CACHE_COMPATIBILITY_POLICY_V1",
    "EmbeddingCacheCompatibilityReceiptV1",
    "AuditedModelTrainingBatch",
    "DocumentBlockModelInput",
    "DocumentChunkConfig",
    "DocumentChunkPlan",
    "DocumentEncoder",
    "DocumentModelInput",
    "DocumentTokenChunk",
    "DynamicSlotAllocator",
    "DynamicSlotState",
    "EncoderState",
    "MarketEncoder",
    "MarketModelInput",
    "MarketSessionModelInput",
    "ModelContractError",
    "ModelCodeFile",
    "ModelCodeLock",
    "ModelInputAdapter",
    "ModelInputProvenance",
    "PretrainedWeightRevision",
    "PreparedModelExample",
    "KOBIGBIRD_REVISION",
    "KOBIGBIRD_WEIGHTS",
    "KoBigBirdAdapterConfig",
    "KoBigBirdDocumentEncoder",
    "IBM_PATCHTST_REVISION",
    "IBM_PATCHTST_WEIGHTS",
    "IBMGranitePatchTSTAdapterConfig",
    "IBMGranitePatchTSTMarketEncoder",
    "PATCHTST_REVISION",
    "PatchTSTAdapterConfig",
    "PatchTSTMarketEncoder",
    "build_document_chunk_plan",
    "build_encoder_cache_code_lock",
    "build_model_training_batches",
    "build_model_code_lock",
    "read_embedding_cache_compatibility",
    "verify_embedding_cache_compatibility",
    "write_embedding_cache_compatibility",
]
