"""Deterministic JSON/Markdown evaluation reports with explicit claim scope."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

from ..evaluation import (
    AblationDelta,
    EvaluationPartition,
    HorizonMetricSummary,
    ReplaySummary,
)
from .persistence import ReportOutputError


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ClaimScope(StrEnum):
    SYNTHETIC_CONTRACT_ONLY = "synthetic_contract_only"
    PILOT_CONTRACT_ONLY = "pilot_contract_only"
    EMPIRICAL_OUT_OF_SAMPLE = "empirical_out_of_sample"


@dataclass(frozen=True, slots=True)
class ResearchEvaluationReport:
    forecast_report_id: str
    model_run_id: str
    checkpoint_sha256: str
    selection_id: str
    calibration_id: str
    walk_forward_plan_id: str
    ablation_plan_id: str
    claim_scope: ClaimScope
    observation_count: int
    issuer_count: int
    fold_count: int
    validation_metrics: tuple[HorizonMetricSummary, ...]
    sealed_test_metrics: tuple[HorizonMetricSummary, ...]
    replay: ReplaySummary
    ablation_deltas: tuple[AblationDelta, ...]
    limitations: tuple[str, ...]
    sealed_test_opened_after_selection: bool

    def __post_init__(self) -> None:
        hashes = (
            self.forecast_report_id,
            self.model_run_id,
            self.checkpoint_sha256,
            self.selection_id,
            self.calibration_id,
            self.walk_forward_plan_id,
            self.ablation_plan_id,
        )
        if any(not _SHA256.fullmatch(value) for value in hashes):
            raise ReportOutputError("Research report hashes must be SHA-256 values")
        if self.observation_count <= 0 or self.issuer_count <= 0 or self.fold_count <= 0:
            raise ReportOutputError("Research report scope counts must be positive")
        if not self.validation_metrics or not self.sealed_test_metrics:
            raise ReportOutputError("Research report requires validation and test metrics")
        validation_horizons = tuple(metric.horizon for metric in self.validation_metrics)
        test_horizons = tuple(metric.horizon for metric in self.sealed_test_metrics)
        if validation_horizons != test_horizons:
            raise ReportOutputError("Validation and test report horizons differ")
        if any(
            metric.partition is not EvaluationPartition.VALIDATION
            for metric in self.validation_metrics
        ) or any(
            metric.partition is not EvaluationPartition.TEST
            for metric in self.sealed_test_metrics
        ):
            raise ReportOutputError("Research report metric partitions are invalid")
        if not self.limitations or any(not value.strip() for value in self.limitations):
            raise ReportOutputError("Research report requires explicit limitations")
        if not self.sealed_test_opened_after_selection:
            raise ReportOutputError("Report cannot claim a sealed test opened before selection")

    def to_mapping(self) -> dict[str, object]:
        return asdict(self)

    @property
    def evaluation_report_id(self) -> str:
        return hashlib.sha256(_canonical_json(self.to_mapping())).hexdigest()


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
    ).encode("utf-8")


def _markdown(report: ResearchEvaluationReport) -> bytes:
    lines = [
        "# DART × FSC evaluation report",
        "",
        f"- Evaluation report ID: `{report.evaluation_report_id}`",
        f"- Forecast artifact ID: `{report.forecast_report_id}`",
        f"- Claim scope: `{report.claim_scope.value}`",
        f"- Observations / issuers / folds: {report.observation_count} / "
        f"{report.issuer_count} / {report.fold_count}",
        "- Model selection and calibration used validation data only; sealed test "
        "was opened afterward.",
        "",
        "## Validation metrics",
        "",
        "| Horizon | N | Gaussian NLL | CRPS | Coverage | Direction | Rank IC |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for metric in report.validation_metrics:
        lines.append(
            f"| {metric.horizon} | {metric.sample_count} | {metric.gaussian_nll:.8f} | "
            f"{metric.gaussian_crps:.8f} | {metric.central_coverage:.6f} | "
            f"{metric.direction_accuracy:.6f} | "
            f"{metric.rank_information_coefficient:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Sealed-test metrics",
            "",
            "| Horizon | N | Gaussian NLL | CRPS | Coverage | Direction | Rank IC |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for metric in report.sealed_test_metrics:
        lines.append(
            f"| {metric.horizon} | {metric.sample_count} | {metric.gaussian_nll:.8f} | "
            f"{metric.gaussian_crps:.8f} | {metric.central_coverage:.6f} | "
            f"{metric.direction_accuracy:.6f} | "
            f"{metric.rank_information_coefficient:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Constrained replay",
            "",
            f"- Trades: {len(report.replay.trades)}",
            f"- Deployed capital (KRW): {report.replay.deployed_capital_krw:.2f}",
            f"- Gross PnL (KRW): {report.replay.gross_pnl_krw:.2f}",
            f"- Costs (KRW): {report.replay.total_cost_krw:.2f}",
            f"- Net PnL (KRW): {report.replay.net_pnl_krw:.2f}",
            "",
            "## Ablations",
            "",
            "| Ablation | Δ Gaussian NLL | Δ direction accuracy |",
            "|---|---:|---:|",
        ]
    )
    for delta in report.ablation_deltas:
        lines.append(
            f"| {delta.kind.value} | {delta.gaussian_nll_delta_from_full:.8f} | "
            f"{delta.direction_accuracy_delta_from_full:.8f} |"
        )
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {value}" for value in report.limitations)
    if report.claim_scope is not ClaimScope.EMPIRICAL_OUT_OF_SAMPLE:
        lines.extend(
            [
                "",
                "This artifact validates contracts only. It is not evidence of predictive "
                "or investment performance.",
            ]
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


@dataclass(frozen=True, slots=True)
class PersistedResearchReport:
    evaluation_report_id: str
    directory: Path
    manifest_sha256: str


class ResearchReportWriter:
    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root

    @staticmethod
    def _put_exact(path: Path, content: bytes) -> None:
        if path.exists():
            if not path.is_file() or path.read_bytes() != content:
                raise ReportOutputError(f"Existing evaluation report differs: {path.name}")
            return
        path.write_bytes(content)

    def write(self, report: ResearchEvaluationReport) -> PersistedResearchReport:
        report_id = report.evaluation_report_id
        payloads = {
            "evaluation-report.json": _canonical_json(
                {"evaluation_report_id": report_id, **report.to_mapping()}
            ),
            "evaluation-report.md": _markdown(report),
        }
        outputs = [
            {
                "name": name,
                "sha256": hashlib.sha256(content).hexdigest(),
                "byte_count": len(content),
            }
            for name, content in sorted(payloads.items())
        ]
        manifest = _canonical_json(
            {
                "evaluation_report_schema_version": 1,
                "evaluation_report_id": report_id,
                "outputs": outputs,
            }
        )
        directory = self.output_root / f"evaluation-{report_id[:20]}"
        directory.mkdir(parents=True, exist_ok=True)
        expected = set(payloads) | {"evaluation-manifest.json"}
        unexpected = {path.name for path in directory.iterdir()} - expected
        if unexpected:
            raise ReportOutputError(
                f"Unexpected files in evaluation report directory: {sorted(unexpected)}"
            )
        for name, content in payloads.items():
            self._put_exact(directory / name, content)
        self._put_exact(directory / "evaluation-manifest.json", manifest)
        return PersistedResearchReport(
            evaluation_report_id=report_id,
            directory=directory,
            manifest_sha256=hashlib.sha256(manifest).hexdigest(),
        )
