"""Credential-free aggregate report for one exact pilot lock/spec."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..artifacts import LockedArtifactLoader, PersistedArtifactReader, SourceLockV1
from ..dataset import DatasetBuildSpecV1, PersistedDatasetBuilder
from ..ingestion.config import configured_data_root
from .report import build_pilot_quality_report


def _positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Rebuild and aggregate one exact pilot without credentials"
    )
    parser.add_argument("--source-lock", required=True, type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--lookback-sessions", type=_positive_integer, default=60)
    parser.add_argument(
        "--horizons",
        type=_positive_integer,
        nargs="+",
        default=[1, 3, 5],
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    data_root = args.data_root.expanduser() if args.data_root else configured_data_root()
    source_lock = SourceLockV1.from_bytes(args.source_lock.read_bytes())
    bundle = LockedArtifactLoader(PersistedArtifactReader(data_root)).load(source_lock)
    result = PersistedDatasetBuilder(
        DatasetBuildSpecV1(
            lookback_sessions=args.lookback_sessions,
            horizons=tuple(args.horizons),
        )
    ).build(bundle)
    report = build_pilot_quality_report(bundle, result)
    content = (
        json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if not output.is_file() or output.is_symlink() or output.read_bytes() != content:
            raise ValueError(f"Pilot quality report differs on disk: {output}")
    else:
        with output.open("xb") as report_file:
            report_file.write(content)
    print(
        json.dumps(
            {
                "build_id": result.build_id,
                "examples": len(result.examples),
                "exclusions": len(result.exclusions),
                "output": str(output),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
