"""Official-source adapters and immutable storage for the research dataset."""

from .dart import (
    DART_CORP_CODE_ROW_SCHEMA_VERSION,
    DART_DISCLOSURE_INDEX_ROW_SCHEMA_VERSION,
    DART_DOCUMENT_ROW_SCHEMA_VERSION,
    DART_QUERY_FINGERPRINT_VERSION,
    DartClient,
    canonical_dart_query_parameters,
    dart_query_fingerprint,
)
from .fsc_stock_price import (
    FSC_PRICE_BASIS,
    FSC_STOCK_PRICE_SOURCE_SCHEMA_VERSION,
    FscCompleteMarketDay,
    FscMarket,
    FscStockPriceClient,
)
from .dart_lineage import (
    DART_CORRECTION_FAMILY_ROW_SCHEMA_VERSION,
    DEFAULT_DART_FILING_VIEWER_URL,
    CorrectionFamilySnapshot,
    DartCorrectionFamilyClient,
    parse_correction_family_html,
)
from .pipeline import (
    IngestionPipeline,
    PersistedFscStockPriceSnapshot,
    PersistedNormalizedDocument,
)
from .storage import SnapshotStore

__all__ = [
    "DartClient",
    "DART_CORP_CODE_ROW_SCHEMA_VERSION",
    "DART_DISCLOSURE_INDEX_ROW_SCHEMA_VERSION",
    "DART_DOCUMENT_ROW_SCHEMA_VERSION",
    "DART_QUERY_FINGERPRINT_VERSION",
    "DART_CORRECTION_FAMILY_ROW_SCHEMA_VERSION",
    "DEFAULT_DART_FILING_VIEWER_URL",
    "CorrectionFamilySnapshot",
    "DartCorrectionFamilyClient",
    "FSC_PRICE_BASIS",
    "FSC_STOCK_PRICE_SOURCE_SCHEMA_VERSION",
    "FscCompleteMarketDay",
    "FscMarket",
    "FscStockPriceClient",
    "IngestionPipeline",
    "PersistedFscStockPriceSnapshot",
    "PersistedNormalizedDocument",
    "SnapshotStore",
    "canonical_dart_query_parameters",
    "dart_query_fingerprint",
    "parse_correction_family_html",
]
