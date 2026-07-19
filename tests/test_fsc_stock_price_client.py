from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from open_source_intelligene.ingestion.errors import RemoteServiceError, SourcePayloadError
from open_source_intelligene.ingestion.fsc_stock_price import (
    FSC_PRICE_BASIS,
    FSC_STOCK_PRICE_SOURCE_SCHEMA_VERSION,
    FscCompleteMarketDay,
    FscMarket,
    FscStockPriceClient,
)
from open_source_intelligene.ingestion.http import HttpResponse


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "fsc_stock_price_page_v1.json"


class CallbackTransport:
    def __init__(self, callback: Callable[..., HttpResponse]) -> None:
        self.callback = callback
        self.calls: list[dict[str, object]] = []

    def get(
        self,
        url: str,
        *,
        params: Mapping[str, str | int | None] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_seconds: float = 30.0,
    ) -> HttpResponse:
        safe_params = dict(params or {})
        self.calls.append({"url": url, "params": safe_params, "headers": dict(headers or {})})
        return self.callback(url, safe_params, headers or {})


def _row(
    *,
    ticker: str = "005930",
    isin: str = "KR7005930003",
    trade_date: str = "20240102",
    market: str = "KOSPI",
) -> dict[str, str]:
    return {
        "basDt": trade_date,
        "srtnCd": ticker,
        "isinCd": isin,
        "itmsNm": "Example Corp",
        "mrktCtg": market,
        "mkp": "78,500",
        "hipr": "79,800",
        "lopr": "78,000",
        "clpr": "79,600",
        "trqu": "12,345,678",
        "trPrc": "987,654,321,000",
        "lstgStCnt": "5,969,782,550",
        "mrktTotAmt": "475,000,000,000,000",
    }


def _success_body(
    rows: list[Mapping[str, object]],
    *,
    page_number: int = 1,
    num_rows: int = 100,
    total_count: int | None = None,
) -> bytes:
    return json.dumps(
        {
            "response": {
                "header": {"resultCode": "00", "resultMsg": "NORMAL SERVICE."},
                "body": {
                    "pageNo": page_number,
                    "numOfRows": num_rows,
                    "totalCount": len(rows) if total_count is None else total_count,
                    "items": {"item": rows},
                },
            }
        }
    ).encode()


def test_paginated_snapshot_uses_query_key_and_derives_bar_and_identity() -> None:
    source_rows = [
        _row(),
        _row(ticker="000660", isin="KR7000660001"),
    ]

    def response(
        url: str, params: Mapping[str, object], headers: Mapping[str, str]
    ) -> HttpResponse:
        page = int(str(params["pageNo"]))
        body = _success_body(
            [source_rows[page - 1]], page_number=page, num_rows=1, total_count=2
        )
        return HttpResponse(f"{url}?serviceKey=must-not-survive", 200, {}, body)

    transport = CallbackTransport(response)
    snapshot = FscStockPriceClient(
        "local-secret", transport=transport
    ).fetch_daily_snapshot(FscMarket.KOSPI, date(2024, 1, 2), num_rows=1)

    assert len(snapshot.pages) == 2
    assert [page.page_number for page in snapshot.pages] == [1, 2]
    assert all(page.num_rows == 1 and page.total_count == 2 for page in snapshot.pages)
    assert all("local-secret" not in page.source_url for page in snapshot.pages)
    assert all("must-not-survive" not in page.source_url for page in snapshot.pages)
    assert all("serviceKey" not in page.query_parameters for page in snapshot.pages)

    first_bar = snapshot.bars[0]
    first_instrument = snapshot.instruments[0]
    assert first_bar.trade_date == date(2024, 1, 2)
    assert first_bar.market == "KOSPI"
    assert first_bar.ticker == "005930"
    assert first_bar.open_price == Decimal("78500")
    assert first_bar.high_price == Decimal("79800")
    assert first_bar.low_price == Decimal("78000")
    assert first_bar.close_price == Decimal("79600")
    assert first_bar.volume == 12_345_678
    assert first_bar.turnover_krw == Decimal("987654321000")
    assert first_bar.listed_shares == 5_969_782_550
    assert first_instrument.as_of_date == first_bar.trade_date
    assert first_instrument.ticker == first_bar.ticker
    assert first_instrument.isin == "KR7005930003"
    assert first_instrument.listing_date is None
    assert first_instrument.listed_shares == first_bar.listed_shares

    assert [call["params"]["pageNo"] for call in transport.calls] == [1, 2]
    assert all(call["params"]["serviceKey"] == "local-secret" for call in transport.calls)
    assert all(call["params"]["resultType"] == "json" for call in transport.calls)
    assert all(call["params"]["basDt"] == "20240102" for call in transport.calls)
    assert all(call["params"]["mrktCls"] == "KOSPI" for call in transport.calls)
    assert all("local-secret" not in call["headers"].values() for call in transport.calls)


def test_anonymised_real_schema_fixture_is_versioned_and_normalized() -> None:
    body = FIXTURE_PATH.read_bytes()
    transport = CallbackTransport(lambda url, params, headers: HttpResponse(url, 200, {}, body))

    snapshot = FscStockPriceClient("key", transport=transport).fetch_daily_snapshot(
        FscMarket.KOSPI, date(2024, 1, 2), num_rows=2
    )

    assert snapshot.source_schema_version == FSC_STOCK_PRICE_SOURCE_SCHEMA_VERSION
    assert snapshot.price_basis == FSC_PRICE_BASIS
    assert len(snapshot.bars) == len(snapshot.instruments) == 2
    assert [bar.ticker for bar in snapshot.bars] == ["000001", "000002"]


def test_provider_declared_empty_result_is_a_complete_non_session_snapshot() -> None:
    body = _success_body([], num_rows=100, total_count=0)
    transport = CallbackTransport(lambda url, params, headers: HttpResponse(url, 200, {}, body))

    snapshot = FscStockPriceClient("key", transport=transport).fetch_daily_snapshot(
        FscMarket.KOSPI, date(2024, 1, 2)
    )

    assert snapshot.pages[0].total_count == 0
    assert snapshot.bars == ()
    assert snapshot.instruments == ()


def test_single_item_object_is_accepted_as_one_row() -> None:
    payload = json.loads(_success_body([_row()]))
    payload["response"]["body"]["items"]["item"] = _row()
    body = json.dumps(payload).encode()
    transport = CallbackTransport(lambda url, params, headers: HttpResponse(url, 200, {}, body))

    snapshot = FscStockPriceClient("key", transport=transport).fetch_daily_snapshot(
        FscMarket.KOSPI, date(2024, 1, 2)
    )

    assert len(snapshot.bars) == len(snapshot.instruments) == 1


def test_pagination_metadata_change_is_rejected() -> None:
    first_page = _success_body([_row()], page_number=1, num_rows=1, total_count=2)
    changed_second_page = _success_body(
        [_row(ticker="000660", isin="KR7000660001")],
        page_number=2,
        num_rows=1,
        total_count=3,
    )

    def response(
        url: str, params: Mapping[str, object], headers: Mapping[str, str]
    ) -> HttpResponse:
        body = first_page if int(str(params["pageNo"])) == 1 else changed_second_page
        return HttpResponse(url, 200, {}, body)

    with pytest.raises(SourcePayloadError, match="metadata changed"):
        FscStockPriceClient("key", transport=CallbackTransport(response)).fetch_daily_snapshot(
            FscMarket.KOSPI, date(2024, 1, 2), num_rows=1
        )


def test_complete_market_day_requires_both_non_empty_markets() -> None:
    def snapshot(market: FscMarket, *, ticker: str, isin: str):
        body = _success_body([_row(ticker=ticker, isin=isin, market=market.value)])
        transport = CallbackTransport(
            lambda url, params, headers: HttpResponse(url, 200, {}, body)
        )
        return FscStockPriceClient("key", transport=transport).fetch_daily_snapshot(
            market, date(2024, 1, 2)
        )

    kospi = snapshot(FscMarket.KOSPI, ticker="005930", isin="KR7005930003")
    kosdaq = snapshot(FscMarket.KOSDAQ, ticker="035720", isin="KR7035720002")
    complete = FscCompleteMarketDay(
        as_of_date=date(2024, 1, 2),
        snapshots=(kosdaq, kospi),
    )

    assert [bar.market for bar in complete.bars] == ["KOSPI", "KOSDAQ"]
    with pytest.raises(ValueError, match="exactly KOSPI and KOSDAQ"):
        FscCompleteMarketDay(as_of_date=date(2024, 1, 2), snapshots=(kospi,))


def test_api_level_error_on_http_200_is_typed_and_redacts_service_key() -> None:
    secret = "never-print-this"
    body = json.dumps(
        {
            "response": {
                "header": {
                    "resultCode": "30",
                    "resultMsg": f"SERVICE KEY IS NOT REGISTERED: {secret}",
                }
            }
        }
    ).encode()
    transport = CallbackTransport(lambda url, params, headers: HttpResponse(url, 200, {}, body))

    with pytest.raises(RemoteServiceError) as error:
        FscStockPriceClient(secret, transport=transport).fetch_daily_snapshot(
            FscMarket.KOSPI, date(2024, 1, 2)
        )

    assert error.value.status == "30"
    assert secret not in str(error.value)
    assert "***" in str(error.value)


def test_incomplete_advertised_page_fails_closed() -> None:
    first_page = _success_body([_row()], page_number=1, num_rows=1, total_count=2)
    empty_second_page = _success_body([], page_number=2, num_rows=1, total_count=2)

    def response(
        url: str, params: Mapping[str, object], headers: Mapping[str, str]
    ) -> HttpResponse:
        body = first_page if int(str(params["pageNo"])) == 1 else empty_second_page
        return HttpResponse(url, 200, {}, body)

    with pytest.raises(SourcePayloadError, match="row count"):
        FscStockPriceClient("key", transport=CallbackTransport(response)).fetch_daily_snapshot(
            FscMarket.KOSPI, date(2024, 1, 2), num_rows=1
        )


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (_row(trade_date="20240103"), "date outside"),
        (_row(market="KOSDAQ"), "market outside"),
    ],
)
def test_requested_date_and_market_are_enforced(
    row: Mapping[str, object], message: str
) -> None:
    body = _success_body([row])
    transport = CallbackTransport(lambda url, params, headers: HttpResponse(url, 200, {}, body))

    with pytest.raises(SourcePayloadError, match=message):
        FscStockPriceClient("key", transport=transport).fetch_daily_snapshot(
            FscMarket.KOSPI, date(2024, 1, 2)
        )


def test_duplicate_or_conflicting_ticker_observations_are_rejected() -> None:
    body = _success_body(
        [_row(), _row(isin="KR7005939999")], num_rows=2, total_count=2
    )
    transport = CallbackTransport(lambda url, params, headers: HttpResponse(url, 200, {}, body))

    with pytest.raises(SourcePayloadError, match="duplicate or conflicting ticker"):
        FscStockPriceClient("key", transport=transport).fetch_daily_snapshot(
            FscMarket.KOSPI, date(2024, 1, 2), num_rows=2
        )


@pytest.mark.parametrize("field", ["mkp", "hipr", "lopr", "clpr"])
def test_missing_ohlc_field_is_rejected(field: str) -> None:
    row = _row()
    row[field] = ""
    body = _success_body([row])
    transport = CallbackTransport(lambda url, params, headers: HttpResponse(url, 200, {}, body))

    with pytest.raises(SourcePayloadError, match=field):
        FscStockPriceClient("key", transport=transport).fetch_daily_snapshot(
            FscMarket.KOSPI, date(2024, 1, 2)
        )
