from __future__ import annotations

import argparse
from datetime import date
from types import SimpleNamespace

from open_source_intelligene.ingestion import cli
from open_source_intelligene.ingestion.cli import build_parser


def test_cli_exposes_one_fsc_price_command_and_no_legacy_market_commands() -> None:
    parser = build_parser()
    subparsers = [
        action for action in parser._actions if isinstance(action, argparse._SubParsersAction)
    ]
    assert len(subparsers) == 1
    commands = subparsers[0].choices
    assert "fsc-stock-prices" in commands
    assert "krx-daily" not in commands
    assert "krx-instruments" not in commands

    args = parser.parse_args(
        ["fsc-stock-prices", "--date", "20240102", "--market", "KOSPI", "--num-rows", "500"]
    )
    assert args.date == date(2024, 1, 2)
    assert args.market == "KOSPI"
    assert args.num_rows == 500


def test_dart_index_delegates_identity_construction_to_the_pipeline(monkeypatch) -> None:
    page = SimpleNamespace(page_number=1, records=(object(),))

    class FakeClient:
        def iter_disclosure_pages(self, **parameters):
            assert parameters == {
                "start_date": date(2024, 1, 1),
                "end_date": date(2024, 1, 2),
                "corporate_class": "Y",
                "corp_code": "00126380",
                "disclosure_type": "A",
            }
            return iter((page,))

    class FakePipeline:
        def __init__(self) -> None:
            self.persisted = []

        def persist_disclosure_page(self, received_page):
            self.persisted.append(received_page)
            return object()

    pipeline = FakePipeline()
    monkeypatch.setattr(cli, "_dart_client", lambda: FakeClient())
    monkeypatch.setattr(cli, "_pipeline", lambda args: pipeline)
    monkeypatch.setattr(cli, "_print_result", lambda result: None)
    args = SimpleNamespace(
        start=date(2024, 1, 1),
        end=date(2024, 1, 2),
        market="Y",
        corp_code="00126380",
        disclosure_type="A",
    )

    cli._dart_index(args)

    assert pipeline.persisted == [page]
