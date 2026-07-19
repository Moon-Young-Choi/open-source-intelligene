"""CLI for exact official DART correction-lineage evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..artifacts import PersistedArtifactReader, parse_exact_source_lock
from ..ingestion.dart_lineage import DartCorrectionFamilyClient
from ..ingestion.pipeline import IngestionPipeline
from ..ingestion.storage import SnapshotStore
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
    parser.add_argument("--source-lock", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--maximum-requests", required=True, type=int)
    parser.add_argument("--maximum-raw-bytes", required=True, type=int)
    parser.add_argument("--lineage-lock-output", required=True, type=Path)
    parser.add_argument("--summary-output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    source_lock = parse_exact_source_lock(
        args.source_lock.expanduser().resolve().read_bytes()
    )
    existing = None
    lineage_output = args.lineage_lock_output.expanduser().resolve()
    if lineage_output.exists():
        existing = CorrectionLineageLockV1.from_bytes(lineage_output.read_bytes())
    data_root = args.data_root.expanduser().resolve()
    result = CorrectionLineageCollector(
        client=DartCorrectionFamilyClient(),
        pipeline=IngestionPipeline(SnapshotStore(data_root)),
        reader=PersistedArtifactReader(data_root),
        progress=_progress,
    ).collect(
        source_lock,
        maximum_requests=args.maximum_requests,
        maximum_raw_bytes=args.maximum_raw_bytes,
        existing_lock=existing,
    )
    _write_exact(lineage_output, result.source_lock.canonical_bytes())
    _write_exact(args.summary_output, _canonical_json(result.summary))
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
