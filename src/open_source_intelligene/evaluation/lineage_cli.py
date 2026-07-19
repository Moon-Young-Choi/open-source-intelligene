"""CLI for exact official DART correction-lineage evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..artifacts import (
    CorpusSourceLockV1,
    PersistedArtifactReader,
    parse_exact_source_lock,
)
from ..dataset import DatasetArtifactReader
from ..ingestion.dart_lineage import DartCorrectionFamilyClient
from ..ingestion.pipeline import IngestionPipeline
from ..ingestion.storage import SnapshotStore
from ..interview import InterviewSlicePlanV1
from ..project_paths import (
    repository_root,
    require_artifact_path,
    require_data_root,
    require_processed_path,
)
from .splits import EvaluationContractError
from .lineage import CorrectionLineageLockV1
from .lineage_collection import CorrectionLineageCollector


def _write_exact(path: Path, content: bytes) -> None:
    target = path.expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if not target.is_file() or target.is_symlink() or target.read_bytes() != content:
            raise ValueError(f"Lineage output differs on disk: {target}")
        return
    with target.open("xb") as output:
        output.write(content)


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def _progress(event: dict[str, object]) -> None:
    print(json.dumps(event, ensure_ascii=False, sort_keys=True), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect exact official DART correction-family viewer evidence"
    )
    parser.add_argument("--source-lock", type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--dataset-output-root", required=True, type=Path)
    parser.add_argument("--dataset-build-id", required=True)
    parser.add_argument("--dataset-manifest-sha256", required=True)
    parser.add_argument("--maximum-requests", required=True, type=int)
    parser.add_argument("--maximum-raw-bytes", required=True, type=int)
    parser.add_argument("--lineage-lock-output", required=True, type=Path)
    parser.add_argument("--summary-output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    restored = DatasetArtifactReader(args.dataset_output_root).read(
        expected_build_id=args.dataset_build_id,
        expected_manifest_sha256=args.dataset_manifest_sha256,
    )
    source_lock = restored.source_lock
    if not isinstance(source_lock, CorpusSourceLockV1):
        raise EvaluationContractError(
            "Dataset-bound lineage collection requires a corpus source lock"
        )
    irvs_plan = InterviewSlicePlanV1.from_bytes(
        (repository_root() / "configs" / "interview-research-slice.json").read_bytes()
    )
    is_interview_lineage = source_lock.corpus_plan_id == irvs_plan.plan_id
    if is_interview_lineage:
        require_processed_path(
            args.dataset_output_root,
            label="IRVS dataset output",
        )
        data_root = require_data_root(args.data_root)
        lineage_output = require_artifact_path(
            args.lineage_lock_output,
            label="Correction-lineage lock output",
        )
        summary_output = require_artifact_path(
            args.summary_output,
            label="Correction-lineage summary output",
        )
        if args.source_lock is not None:
            require_artifact_path(args.source_lock, label="IRVS corpus source lock")
    else:
        data_root = args.data_root.expanduser().resolve()
        lineage_output = args.lineage_lock_output.expanduser().resolve()
        summary_output = args.summary_output
    if args.source_lock is not None:
        provided_bytes = args.source_lock.expanduser().resolve().read_bytes()
        provided_source_lock = parse_exact_source_lock(provided_bytes)
        if (
            provided_bytes != provided_source_lock.canonical_bytes()
            or provided_source_lock.canonical_bytes() != source_lock.canonical_bytes()
        ):
            raise EvaluationContractError(
                "Provided source lock differs from the exact dataset source lock"
            )
    retained_rcept_nos = tuple(
        sorted(example.rcept_no for example in restored.result.examples)
    )
    existing = None
    if lineage_output.exists():
        existing = CorrectionLineageLockV1.from_bytes(lineage_output.read_bytes())
    result = CorrectionLineageCollector(
        client=DartCorrectionFamilyClient(),
        pipeline=IngestionPipeline(SnapshotStore(data_root)),
        reader=PersistedArtifactReader(data_root),
        progress=_progress,
    ).collect(
        source_lock,
        retained_rcept_nos=retained_rcept_nos,
        maximum_requests=args.maximum_requests,
        maximum_raw_bytes=args.maximum_raw_bytes,
        existing_lock=existing,
    )
    _write_exact(lineage_output, result.source_lock.canonical_bytes())
    _write_exact(
        summary_output,
        _canonical_json(
            {
                **result.summary,
                "dataset_build_id": restored.build_id,
                "dataset_manifest_sha256": restored.manifest_sha256,
            }
        ),
    )
    print(
        json.dumps(
            {
                "stage": "complete",
                "correction_lineage_lock_id": result.source_lock.lock_id,
                "registry_id": result.registry.registry_id,
                "assignments": len(result.registry.assignments),
                "external_requests": result.external_requests_this_run,
            },
            ensure_ascii=False,
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
