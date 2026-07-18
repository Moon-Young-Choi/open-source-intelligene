from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import date
from decimal import Decimal

from open_source_intelligene.ingestion.http import HttpResponse
from open_source_intelligene.ingestion.krx import KrxClient, KrxMarket


class RecordingTransport:
    def __init__(self, body: bytes) -> None:
        self.body = body
        self.calls: list[dict[str, object]] = []

    def get(
        self,
        url: str,
        *,
        params: Mapping[str, str | int | None] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_seconds: float = 30.0,
    ) -> HttpResponse:
        self.calls.append({"url": url, "params": dict(params or {}), "headers": dict(headers or {})})
        return HttpResponse(url, 200, {}, self.body)


def test_krx_daily_snapshot_uses_header_auth_and_normalizes_raw_ohlcv() -> None:
    body = json.dumps(
        {
            "OutBlock_1": [
                {
                    "BAS_DD": "20240102",
                    "ISU_CD": "005930",
                    "ISU_NM": "삼성전자",
                    "MKT_NM": "KOSPI",
                    "TDD_OPNPRC": "78,500",
                    "TDD_HGPRC": "79,800",
                    "TDD_LWPRC": "78,000",
                    "TDD_CLSPRC": "79,600",
                    "ACC_TRDVOL": "12,345,678",
                    "ACC_TRDVAL": "987,654,321,000",
                    "MKTCAP": "475,000,000,000,000",
                    "LIST_SHRS": "5,969,782,550",
                }
            ]
        }
    ).encode()
    transport = RecordingTransport(body)

    snapshot = KrxClient("header-only-secret", transport=transport).fetch_daily_snapshot(
        KrxMarket.KOSPI, date(2024, 1, 2)
    )

    bar = snapshot.bars[0]
    assert bar.ticker == "005930"
    assert bar.close_price == Decimal("79600")
    assert bar.volume == 12_345_678
    assert bar.turnover_krw == Decimal("987654321000")
    assert transport.calls[0]["params"] == {"basDd": "20240102"}
    assert transport.calls[0]["headers"]["AUTH_KEY"] == "header-only-secret"
    assert "header-only-secret" not in snapshot.source_url


def test_krx_instrument_master_uses_short_code_not_isin_for_join_key() -> None:
    body = json.dumps(
        {
            "OutBlock_1": [
                {
                    "ISU_CD": "KR7005930003",
                    "ISU_SRT_CD": "005930",
                    "ISU_NM": "삼성전자",
                    "MKT_TP_NM": "KOSPI",
                    "LIST_DD": "19750611",
                    "SECUGRP_NM": "주권",
                    "LIST_SHRS": "5969782550",
                }
            ]
        }
    ).encode()

    snapshot = KrxClient("key", transport=RecordingTransport(body)).fetch_instrument_snapshot(
        KrxMarket.KOSPI, date(2024, 1, 2)
    )

    instrument = snapshot.instruments[0]
    assert instrument.isin == "KR7005930003"
    assert instrument.ticker == "005930"
    assert instrument.listing_date == date(1975, 6, 11)
