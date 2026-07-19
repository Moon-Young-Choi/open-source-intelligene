"""Small explicit commands for the first DART × FSC ingestion slice."""

from __future__ import annotations

import argparse
import json
import os
from datetime import date
from pathlib import Path
from typing import Callable

from ..document import DartDocumentNormalizer
from .config import configured_data_root, load_dotenv, required_environment_value
from .dart import DartClient
from .fsc_stock_price import (
    DEFAULT_FSC_STOCK_PRICE_API_BASE_URL,
    FscMarket,
    FscStockPriceClient,
)
from .models import parse_basic_date
from .pipeline import (
    IngestionPipeline,
    PersistedFscStockPriceSnapshot,
    PersistedNormalizedDocument,
    PersistedSnapshot,
)
from .storage import SnapshotStore


def _parse_date(value: str) -> date:
    try:
        return parse_basic_date(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def _print_result(result: PersistedSnapshot) -> None:
    payload = {
        "raw": str(result.raw.path),
        "raw_sha256": result.raw.sha256,
        "normalized": str(result.normalized.path) if result.normalized else None,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _print_normalized_document_result(result: PersistedNormalizedDocument) -> None:
    payload = {
        "raw": str(result.raw.path),
        "entries": str(result.entries.path),
        "blocks": str(result.blocks.path),
        "reference": {
            "rcept_no": result.reference.rcept_no,
            "archive_sha256": result.reference.archive_sha256,
            "normalizer_version": result.reference.normalizer_version,
            "entries_artifact_sha256": result.reference.entries_artifact_sha256,
            "blocks_artifact_sha256": result.reference.blocks_artifact_sha256,
        },
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _print_fsc_stock_price_result(result: PersistedFscStockPriceSnapshot) -> None:
    payload = {
        "raw_pages": [
            {"path": str(artifact.path), "sha256": artifact.sha256}
            for artifact in result.raw_pages
        ],
        "market_bars": {
            "path": str(result.market_bars.path),
            "sha256": result.market_bars.sha256,
        },
        "instrument_observations": {
            "path": str(result.instrument_observations.path),
            "sha256": result.instrument_observations.sha256,
        },
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _pipeline(args: argparse.Namespace) -> IngestionPipeline:
    data_root = Path(args.data_root).expanduser() if args.data_root else configured_data_root()
    return IngestionPipeline(SnapshotStore(data_root))


def _dart_client() -> DartClient:
    return DartClient(required_environment_value("DART_API_KEY"))


def _fsc_stock_price_client() -> FscStockPriceClient:
    return FscStockPriceClient(
        required_environment_value("FSC_STOCK_PRICE_SERVICE_KEY"),
        base_url=os.getenv(
            "OPEN_SOURCE_INTELLIGENE_FSC_STOCK_PRICE_API_BASE_URL",
            DEFAULT_FSC_STOCK_PRICE_API_BASE_URL,
        ),
    )


def _dart_corp_codes(args: argparse.Namespace) -> None:
    snapshot = _dart_client().snapshot_corp_codes()
    _print_result(_pipeline(args).persist_corp_codes(snapshot))


def _dart_index(args: argparse.Namespace) -> None:
    pipeline = _pipeline(args)
    client = _dart_client()
    page_count = 0
    record_count = 0
    for page in client.iter_disclosure_pages(
        start_date=args.start,
        end_date=args.end,
        corporate_class=args.market,
        corp_code=args.corp_code,
        disclosure_type=args.disclosure_type,
    ):
        _print_result(pipeline.persist_disclosure_page(page))
        page_count += 1
        record_count += len(page.records)
    print(json.dumps({"pages": page_count, "records": record_count}, ensure_ascii=False))


def _dart_document(args: argparse.Namespace) -> None:
    document = _dart_client().fetch_document_archive(args.rcept_no)
    pipeline = _pipeline(args)
    if args.normalize:
        bundle = DartDocumentNormalizer().normalize(
            rcept_no=document.rcept_no,
            archive_bytes=document.archive,
        )
        _print_normalized_document_result(pipeline.persist_normalized_document(document, bundle))
        return
    _print_result(pipeline.persist_document(document))


def _fsc_stock_prices(args: argparse.Namespace) -> None:
    snapshot = _fsc_stock_price_client().fetch_daily_snapshot(
        FscMarket(args.market),
        args.date,
        num_rows=args.num_rows,
    )
    result = _pipeline(args).persist_fsc_stock_prices(snapshot)
    _print_fsc_stock_price_result(result)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Official DART and FSC ingestion commands")
    parser.add_argument("--env-file", type=Path, help="Optional local .env path")
    parser.add_argument("--data-root", help="Git-ignored output directory; defaults to ./data")
    commands = parser.add_subparsers(dest="command", required=True)

    corp_codes = commands.add_parser("dart-corp-codes", help="Snapshot the official DART corporation map")
    corp_codes.set_defaults(handler=_dart_corp_codes)

    index = commands.add_parser("dart-index", help="Fetch a DART disclosure index date window")
    index.add_argument("--start", required=True, type=_parse_date)
    index.add_argument("--end", required=True, type=_parse_date)
    index.add_argument("--market", choices=["Y", "K", "N", "E"], help="DART corporate class")
    index.add_argument("--corp-code", help="Optional eight-digit DART corporate code")
    index.add_argument("--disclosure-type", help="Optional OpenDART pblntf_ty value")
    index.set_defaults(handler=_dart_index)

    document = commands.add_parser("dart-document", help="Fetch one immutable DART document archive")
    document.add_argument("rcept_no")
    document.add_argument(
        "--normalize",
        action="store_true",
        help="Also write deterministic HTML/XML, DOM, and native-table blocks to data/silver",
    )
    document.set_defaults(handler=_dart_document)

    prices = commands.add_parser(
        "fsc-stock-prices",
        help="Fetch one complete paginated FSC daily market snapshot",
    )
    prices.add_argument("--date", required=True, type=_parse_date)
    prices.add_argument("--market", required=True, choices=[market.value for market in FscMarket])
    prices.add_argument(
        "--num-rows",
        type=int,
        default=1_000,
        help="Provider page size; all advertised pages are still fetched",
    )
    prices.set_defaults(handler=_fsc_stock_prices)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    load_dotenv(args.env_file)
    handler: Callable[[argparse.Namespace], None] = args.handler
    handler(args)
