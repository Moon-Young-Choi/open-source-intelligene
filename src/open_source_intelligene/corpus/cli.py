"""Result-independent corpus preregistration command."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from ..ingestion.models import parse_basic_date
from .contracts import (
    CollectionBudgetV1,
    CorpusPlanV1,
    CorpusSplitName,
    CorpusSplitPeriod,
)
from .persistence import CorpusPlanWriter


def _parse_date(value: str) -> date:
    try:
        return parse_basic_date(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Preregister an immutable chronological DART x FSC corpus plan"
    )
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--train-start", required=True, type=_parse_date)
    parser.add_argument("--train-end", required=True, type=_parse_date)
    parser.add_argument("--validation-start", required=True, type=_parse_date)
    parser.add_argument("--validation-end", required=True, type=_parse_date)
    parser.add_argument("--test-start", required=True, type=_parse_date)
    parser.add_argument("--test-end", required=True, type=_parse_date)
    parser.add_argument("--market-start", required=True, type=_parse_date)
    parser.add_argument("--market-end", required=True, type=_parse_date)
    parser.add_argument("--maximum-dart-index-pages", required=True, type=int)
    parser.add_argument("--maximum-disclosures", required=True, type=int)
    parser.add_argument("--maximum-document-requests", required=True, type=int)
    parser.add_argument("--maximum-fsc-weekdays", required=True, type=int)
    parser.add_argument("--maximum-external-requests", required=True, type=int)
    parser.add_argument("--maximum-raw-bytes", required=True, type=int)
    parser.add_argument("--minimum-train-examples", required=True, type=int)
    parser.add_argument("--minimum-validation-examples", required=True, type=int)
    parser.add_argument("--minimum-test-examples", required=True, type=int)
    parser.add_argument("--maximum-dart-query-days", type=int, default=92)
    parser.add_argument("--lookback-sessions", type=int, default=60)
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--seed", type=int, default=1729)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    plan = CorpusPlanV1(
        train=CorpusSplitPeriod(
            CorpusSplitName.TRAIN, args.train_start, args.train_end
        ),
        validation=CorpusSplitPeriod(
            CorpusSplitName.VALIDATION,
            args.validation_start,
            args.validation_end,
        ),
        sealed_test=CorpusSplitPeriod(
            CorpusSplitName.SEALED_TEST, args.test_start, args.test_end
        ),
        market_start=args.market_start,
        market_end=args.market_end,
        budget=CollectionBudgetV1(
            maximum_dart_index_pages=args.maximum_dart_index_pages,
            maximum_disclosures=args.maximum_disclosures,
            maximum_document_requests=args.maximum_document_requests,
            maximum_fsc_weekdays=args.maximum_fsc_weekdays,
            maximum_external_requests=args.maximum_external_requests,
            maximum_raw_bytes=args.maximum_raw_bytes,
        ),
        minimum_train_examples=args.minimum_train_examples,
        minimum_validation_examples=args.minimum_validation_examples,
        minimum_test_examples=args.minimum_test_examples,
        maximum_dart_query_days=args.maximum_dart_query_days,
        lookback_sessions=args.lookback_sessions,
        horizons=tuple(args.horizons),
        seed=args.seed,
    )
    result = CorpusPlanWriter(args.output_root).write(plan)
    print(
        json.dumps(
            {
                "plan_id": result.plan_id,
                "directory": str(result.directory),
                "manifest_sha256": result.manifest_sha256,
                "dart_query_count": len(plan.dart_queries()),
                "fsc_weekday_count": len(plan.fsc_dates()),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
