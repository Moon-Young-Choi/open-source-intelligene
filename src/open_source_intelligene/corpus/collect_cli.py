"""Explicit credentialed execution of one immutable corpus plan."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from ..artifacts import parse_exact_source_lock
from ..ingestion.config import configured_data_root, load_dotenv, required_environment_value
from ..ingestion.dart import DartClient
from ..ingestion.fsc_stock_price import (
    DEFAULT_FSC_STOCK_PRICE_API_BASE_URL,
    FscStockPriceClient,
)
from ..ingestion.pipeline import IngestionPipeline
from ..ingestion.storage import SnapshotStore
from ..interview import InterviewPlanError, InterviewSlicePlanV1
from ..project_paths import (
    repository_root,
    require_artifact_path,
    require_data_path,
    require_data_root,
    require_env_path,
    require_plan_path,
)
from .collector import CorpusCollector
from .contracts import CorpusPlanV1


def _write_exact(path: Path, content: bytes) -> None:
    target = path.expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if not target.is_file() or target.is_symlink() or target.read_bytes() != content:
            raise ValueError(f"Corpus output differs on disk: {target}")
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
        description="Collect exactly one preregistered DART x FSC corpus"
    )
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--ledger", required=True, type=Path)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--source-lock-output", required=True, type=Path)
    parser.add_argument("--summary-output", required=True, type=Path)
    parser.add_argument(
        "--fsc-source-lock",
        type=Path,
        help="Exact prior source lock whose FSC snapshots are bound into the plan",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    plan_content = args.plan.expanduser().resolve().read_bytes()
    is_interview_plan = True
    try:
        plan = InterviewSlicePlanV1.from_bytes(plan_content)
    except InterviewPlanError:
        is_interview_plan = False
        plan = CorpusPlanV1.from_bytes(plan_content)
    if is_interview_plan:
        require_plan_path(args.plan)
        env_file = require_env_path(args.env_file or (repository_root() / ".env"))
        data_root = require_data_root(
            args.data_root or (repository_root() / "data")
        )
        ledger_path = require_artifact_path(args.ledger, label="Corpus ledger")
        source_lock_output = require_artifact_path(
            args.source_lock_output,
            label="Corpus source-lock output",
        )
        summary_output = require_artifact_path(
            args.summary_output,
            label="Corpus summary output",
        )
        fsc_source_path = (
            require_data_path(args.fsc_source_lock, label="FSC reuse source lock")
            if args.fsc_source_lock is not None
            else None
        )
    else:
        env_file = args.env_file
        data_root = args.data_root.expanduser() if args.data_root else configured_data_root()
        ledger_path = args.ledger
        source_lock_output = args.source_lock_output
        summary_output = args.summary_output
        fsc_source_path = args.fsc_source_lock
    load_dotenv(env_file)
    fsc_source_lock = (
        parse_exact_source_lock(fsc_source_path.expanduser().resolve().read_bytes())
        if fsc_source_path is not None
        else None
    )
    planned_fsc_dates = {item.observed_on for item in plan.fsc_dates()}
    reused_fsc_dates = (
        {item.trade_date for item in fsc_source_lock.fsc_snapshots}
        if fsc_source_lock is not None
        else set()
    )
    fsc_client = None
    if planned_fsc_dates - reused_fsc_dates:
        fsc_client = FscStockPriceClient(
            required_environment_value("FSC_STOCK_PRICE_SERVICE_KEY"),
            base_url=os.getenv(
                "OPEN_SOURCE_INTELLIGENE_FSC_STOCK_PRICE_API_BASE_URL",
                DEFAULT_FSC_STOCK_PRICE_API_BASE_URL,
            ),
        )
    collector = CorpusCollector(
        dart_client=DartClient(required_environment_value("DART_API_KEY")),
        fsc_client=fsc_client,
        pipeline=IngestionPipeline(SnapshotStore(data_root)),
        data_root=data_root,
        ledger_path=ledger_path,
        fsc_source_lock=fsc_source_lock,
        progress=_progress,
    )
    result = collector.collect(plan)
    _write_exact(source_lock_output, result.source_lock.canonical_bytes())
    _write_exact(summary_output, _canonical_json(result.summary))
    print(
        json.dumps(
            {
                "stage": "complete",
                "plan_id": plan.plan_id,
                "source_lock_id": result.source_lock.lock_id,
                "ledger_id": result.ledger.ledger_id,
                "source_lock_output": str(source_lock_output),
                "summary_output": str(summary_output),
            },
            ensure_ascii=False,
            sort_keys=True,
        ),
        flush=True,
    )
