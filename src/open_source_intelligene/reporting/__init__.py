"""Traceable forecast cards and deterministic research artifacts."""

from .contracts import (
    DocumentEvidencePointer,
    ForecastEvidenceCard,
    ForecastEvidenceError,
    GateProfile,
    MarketPatchEvidencePointer,
    build_forecast_evidence_card,
)
from .persistence import ForecastArtifactWriter, PersistedForecastArtifacts, ReportOutputError
from .research_report import (
    ClaimScope,
    PersistedResearchReport,
    ResearchEvaluationReport,
    ResearchReportWriter,
)

__all__ = [
    "DocumentEvidencePointer",
    "ClaimScope",
    "ForecastArtifactWriter",
    "ForecastEvidenceCard",
    "ForecastEvidenceError",
    "GateProfile",
    "MarketPatchEvidencePointer",
    "PersistedForecastArtifacts",
    "PersistedResearchReport",
    "ReportOutputError",
    "ResearchEvaluationReport",
    "ResearchReportWriter",
    "build_forecast_evidence_card",
]
