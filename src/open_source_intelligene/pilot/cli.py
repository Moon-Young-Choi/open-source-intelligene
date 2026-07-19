"""Explicit command for a bounded credentialed pilot collection."""

from __future__ import annotations

import argparse
import json
import os
from datetime import date
from pathlib import Path

from ..ingestion.config import configured_data_root, load_dotenv, required_environment_value
from ..ingestion.dart import DartClient
from ..ingestion.fsc_stock_price import (
    DEFAULT_FSC_STOCK_PRICE_API_BASE_URL,
    FscStockPriceClient,
)
from ..ingestion.models import parse_basic_date
from ..ingestion.pipeline import IngestionPipeline
from ..ingestion.storage import SnapshotStore
from .collector import PilotCollector, PilotWindow


def _parse_date(value: str) -> date:
    try:
        return parse_basic_date(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def _write_exact(path: Path, content: bytes) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not path.is_file() or path.is_symlink() or path.read_bytes() != content:
            raise ValueError(f"Pilot output differs on disk: {path}")
        return
    with path.open("xb") as output:
        output.write(content)


def _canonical_json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def _progress(event: dict[str, object]) -> None:
    print(json.dumps(event, ensure_ascii=False, sort_keys=True), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect and lock one bounded real-source pilot")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--dart-start", required=True, type=_parse_date)
    parser.add_argument("--dart-end", required=True, type=_parse_date)
    parser.add_argument("--fsc-start", required=True, type=_parse_date)
    parser.add_argument("--fsc-end", required=True, type=_parse_date)
    parser.add_argument("--corp-code", required=True)
    parser.add_argument("--market", choices=["Y", "K", "N", "E"])
    parser.add_argument("--source-lock-output", required=True, type=Path)
    parser.add_argument("--summary-output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    load_dotenv(args.env_file)
    data_root = args.data_root.expanduser() if args.data_root else configured_data_root()
    collector = PilotCollector(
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
        progress=_progress,
    )
    result = collector.collect(
        PilotWindow(
            dart_start=args.dart_start,
            dart_end=args.dart_end,
            fsc_start=args.fsc_start,
            fsc_end=args.fsc_end,
            corp_code=args.corp_code,
            corporate_class=args.market,
        )
    )
    _write_exact(args.source_lock_output, result.source_lock.canonical_bytes())
    _write_exact(args.summary_output, _canonical_json_bytes(result.summary))
    print(
        json.dumps(
            {
                "stage": "complete",
                "source_lock_id": result.source_lock.lock_id,
                "disclosures": result.summary["disclosure_count"],
                "documents": result.summary["document_count"],
                "fsc_snapshots": result.summary["fsc_snapshot_count"],
                "source_lock_output": str(args.source_lock_output),
                "summary_output": str(args.summary_output),
            },
            ensure_ascii=False,
            sort_keys=True,
        ),
        flush=True,
    )
