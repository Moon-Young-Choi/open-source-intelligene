"""Credential-free command for one exact, offline dataset build."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

from ..artifacts import (
    CorpusSourceLockV1,
    LockedArtifactLoader,
    PersistedArtifactReader,
    parse_exact_source_lock,
)
from ..ingestion.config import configured_data_root
from ..interview import InterviewSlicePlanV1
from ..project_paths import (
    repository_root,
    require_artifact_path,
    require_data_root,
    require_processed_path,
)
from .builder import PersistedDatasetBuilder
from .contracts import DatasetBuildSpecV1
from .persistence import DatasetArtifactWriter


def _positive_integer(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected an integer") from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return parsed


def _build_dataset(args: argparse.Namespace) -> None:
    source_lock_path = args.source_lock.expanduser().resolve()
    source_lock = parse_exact_source_lock(source_lock_path.read_bytes())
    irvs_plan = InterviewSlicePlanV1.from_bytes(
        (repository_root() / "configs" / "interview-research-slice.json").read_bytes()
    )
    is_interview_build = (
        isinstance(source_lock, CorpusSourceLockV1)
        and source_lock.corpus_plan_id == irvs_plan.plan_id
    )
    data_root = (
        Path(args.data_root).expanduser()
        if args.data_root is not None
        else configured_data_root()
    )
    output_root = (
        Path(args.output_root).expanduser()
        if args.output_root is not None
        else data_root / "processed"
    )
    if is_interview_build:
        require_artifact_path(source_lock_path, label="IRVS corpus source lock")
        data_root = require_data_root(data_root)
        output_root = require_processed_path(output_root, label="IRVS dataset output")
    loader = LockedArtifactLoader(PersistedArtifactReader(data_root))
    bundle = (
        loader.load_corpus(source_lock)
        if isinstance(source_lock, CorpusSourceLockV1)
        else loader.load(source_lock)
    )
    build_spec = DatasetBuildSpecV1(
        lookback_sessions=args.lookback_sessions,
        horizons=tuple(args.horizons),
    )
    result = PersistedDatasetBuilder(build_spec).build(bundle)
    persisted = DatasetArtifactWriter(output_root).write(source_lock, result)
    payload = {
        "build_id": persisted.build_id,
        "source_lock_id": result.source_lock_id,
        "build_spec_id": result.spec_id,
        "examples": len(result.examples),
        "exclusions": len(result.exclusions),
        "output_directory": str(persisted.directory),
        "manifest": {
            "path": str(persisted.manifest.path),
            "sha256": persisted.manifest.sha256,
        },
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a deterministic dataset from one exact local source lock"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser(
        "build",
        help="Verify locked artifacts and emit a credential-free processed dataset",
    )
    build.add_argument("--source-lock", required=True, type=Path)
    build.add_argument(
        "--data-root",
        type=Path,
        help="Local raw/bronze/silver root; defaults to configured ./data",
    )
    build.add_argument(
        "--output-root",
        type=Path,
        help="Processed output root; defaults to <data-root>/processed",
    )
    build.add_argument(
        "--lookback-sessions",
        type=_positive_integer,
        default=60,
    )
    build.add_argument(
        "--horizons",
        type=_positive_integer,
        nargs="+",
        default=[1, 3, 5],
    )
    build.set_defaults(handler=_build_dataset)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    handler: Callable[[argparse.Namespace], None] = args.handler
    handler(args)
