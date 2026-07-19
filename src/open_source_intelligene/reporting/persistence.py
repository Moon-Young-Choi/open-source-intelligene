"""Immutable byte-deterministic model/forecast artifact persistence."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from ..models.code_lock import ModelCodeLock
from ..models.provenance import CheckpointManifest, SelectedExperimentManifest
from .contracts import ForecastEvidenceCard


class ReportOutputError(RuntimeError):
    """A report output exists with drift or an incomplete file set."""


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
    ).encode("utf-8")


@dataclass(frozen=True, slots=True)
class PersistedForecastArtifacts:
    report_id: str
    directory: Path
    manifest_sha256: str


class ForecastArtifactWriter:
    """Write a selected run, checkpoint, and forecast cards without timestamps."""

    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root

    @staticmethod
    def _put_exact(path: Path, content: bytes) -> None:
        if path.exists():
            if not path.is_file() or path.read_bytes() != content:
                raise ReportOutputError(f"Existing report output differs: {path.name}")
            return
        path.write_bytes(content)

    def write(
        self,
        experiment: SelectedExperimentManifest,
        checkpoint: CheckpointManifest,
        checkpoint_bytes: bytes,
        cards: tuple[ForecastEvidenceCard, ...],
        code_lock: ModelCodeLock,
    ) -> PersistedForecastArtifacts:
        if checkpoint.model_run_id != experiment.model_run_id:
            raise ReportOutputError("Checkpoint and experiment run IDs differ")
        if hashlib.sha256(checkpoint_bytes).hexdigest() != checkpoint.checkpoint_sha256:
            raise ReportOutputError("Checkpoint bytes differ from their manifest")
        if len(checkpoint_bytes) != checkpoint.checkpoint_byte_count:
            raise ReportOutputError("Checkpoint byte count differs from its manifest")
        if code_lock.tree_sha256 != experiment.main_model_code_sha256:
            raise ReportOutputError("Model code lock differs from the selected experiment")
        if not cards:
            raise ReportOutputError("Forecast artifact requires at least one card")
        if len({card.forecast_id for card in cards}) != len(cards):
            raise ReportOutputError("Forecast cards must be unique")
        if any(
            card.model_run_id != experiment.model_run_id
            or card.checkpoint_sha256 != checkpoint.checkpoint_sha256
            for card in cards
        ):
            raise ReportOutputError("Forecast card points to a different model artifact")
        ordered_cards = sorted(cards, key=lambda card: card.forecast_id)
        payloads = {
            "experiment-manifest.json": _canonical_json(experiment.to_mapping()),
            "checkpoint-manifest.json": _canonical_json(checkpoint.to_mapping()),
            "model-code-lock.json": _canonical_json(
                {"tree_sha256": code_lock.tree_sha256, **code_lock.to_mapping()}
            ),
            "model.safetensors": checkpoint_bytes,
            "forecast-cards.jsonl": b"".join(
                _canonical_json({"forecast_id": card.forecast_id, **card.to_mapping()})
                for card in ordered_cards
            ),
        }
        output_hashes = [
            {
                "name": name,
                "sha256": hashlib.sha256(content).hexdigest(),
                "byte_count": len(content),
            }
            for name, content in sorted(payloads.items())
        ]
        report_id = hashlib.sha256(_canonical_json({"outputs": output_hashes})).hexdigest()
        manifest = _canonical_json(
            {
                "report_schema_version": 1,
                "report_id": report_id,
                "model_run_id": experiment.model_run_id,
                "checkpoint_sha256": checkpoint.checkpoint_sha256,
                "forecast_count": len(cards),
                "outputs": output_hashes,
            }
        )
        directory = self.output_root / f"report-{report_id[:20]}"
        directory.mkdir(parents=True, exist_ok=True)
        expected = set(payloads) | {"report-manifest.json"}
        unexpected = {path.name for path in directory.iterdir()} - expected
        if unexpected:
            raise ReportOutputError(
                f"Unexpected files in immutable report directory: {sorted(unexpected)}"
            )
        for name, content in payloads.items():
            self._put_exact(directory / name, content)
        self._put_exact(directory / "report-manifest.json", manifest)
        return PersistedForecastArtifacts(
            report_id=report_id,
            directory=directory,
            manifest_sha256=hashlib.sha256(manifest).hexdigest(),
        )
