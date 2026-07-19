"""Explicit credentialed execution of one immutable corpus plan."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from ..ingestion.config import configured_data_root, load_dotenv, required_environment_value
from ..ingestion.dart import DartClient
from ..ingestion.fsc_stock_price import (
    DEFAULT_FSC_STOCK_PRICE_API_BASE_URL,
    FscStockPriceClient,
)
from ..ingestion.pipeline import IngestionPipeline
from ..ingestion.storage import SnapshotStore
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
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    plan = CorpusPlanV1.from_bytes(args.plan.expanduser().resolve().read_bytes())
    load_dotenv(args.env_file)
    data_root = args.data_root.expanduser() if args.data_root else configured_data_root()
    collector = CorpusCollector(
        dart_client=DartClient(required_environment_value("DART_API_KEY")),
        fsc_client=FscStockPriceClient(
            required_environment_value("FSC_STOCK_PRICE_SERVICE_KEY"),
            base_url=os.getenv(
                "OPEN_SOURCE_INTELLIGENE_FSC_STOCK_PRICE_API_BASE_URL",
                DEFAULT_FSC_STOCK_PRICE_API_BASE_URL,
            ),
        ),
        pipeline=IngestionPipeline(SnapshotStore(data_root)),
        data_root=data_root,
        ledger_path=args.ledger,
        progress=_progress,
    )
    result = collector.collect(plan)
    _write_exact(args.source_lock_output, result.source_lock.canonical_bytes())
    _write_exact(args.summary_output, _canonical_json(result.summary))
    print(
        json.dumps(
            {
                "stage": "complete",
                "plan_id": plan.plan_id,
                "source_lock_id": result.source_lock.lock_id,
                "ledger_id": result.ledger.ledger_id,
                "source_lock_output": str(args.source_lock_output),
                "summary_output": str(args.summary_output),
            },
            ensure_ascii=False,
            sort_keys=True,
        ),
        flush=True,
    )
