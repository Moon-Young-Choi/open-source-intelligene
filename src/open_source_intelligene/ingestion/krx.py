"""Official KRX Data Marketplace Open API adapter for daily market snapshots."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Mapping

from .errors import RemoteServiceError, SourcePayloadError
from .http import HttpResponse, HttpTransport, UrllibTransport
from .models import InstrumentSnapshot, MarketBar, normalize_optional_ticker, parse_basic_date


DEFAULT_KRX_API_BASE_URL = "https://data-dbg.krx.co.kr/svc/apis"


class KrxMarket(StrEnum):
    KOSPI = "KOSPI"
    KOSDAQ = "KOSDAQ"


_DAILY_ENDPOINTS: Mapping[KrxMarket, str] = {
    KrxMarket.KOSPI: "sto/stk_bydd_trd",
    KrxMarket.KOSDAQ: "sto/ksq_bydd_trd",
}
_INSTRUMENT_ENDPOINTS: Mapping[KrxMarket, str] = {
    KrxMarket.KOSPI: "sto/stk_isu_base_info",
    KrxMarket.KOSDAQ: "sto/ksq_isu_base_info",
}


@dataclass(frozen=True, slots=True)
class KrxDailySnapshot:
    market: KrxMarket
    as_of_date: date
    bars: tuple[MarketBar, ...]
    raw_response: bytes
    source_url: str
    fetched_at: datetime


@dataclass(frozen=True, slots=True)
class KrxInstrumentSnapshot:
    market: KrxMarket
    as_of_date: date
    instruments: tuple[InstrumentSnapshot, ...]
    raw_response: bytes
    source_url: str
    fetched_at: datetime


class KrxClient:
    """Fetch whole-market daily snapshots; credentials never enter the query string."""

    def __init__(
        self,
        auth_key: str,
        *,
        transport: HttpTransport | None = None,
        base_url: str = DEFAULT_KRX_API_BASE_URL,
        timeout_seconds: float = 30.0,
        daily_endpoints: Mapping[KrxMarket, str] | None = None,
        instrument_endpoints: Mapping[KrxMarket, str] | None = None,
    ) -> None:
        if not auth_key.strip():
            raise ValueError("KRX AUTH_KEY cannot be blank")
        self._auth_key = auth_key.strip()
        self._transport = transport or UrllibTransport()
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._daily_endpoints = dict(daily_endpoints or _DAILY_ENDPOINTS)
        self._instrument_endpoints = dict(instrument_endpoints or _INSTRUMENT_ENDPOINTS)

    def fetch_daily_snapshot(self, market: KrxMarket, as_of_date: date) -> KrxDailySnapshot:
        """Fetch all listed instruments for one market and one KRX trading date."""

        endpoint = self._endpoint(self._daily_endpoints[market])
        response, rows = self._get_records(endpoint, as_of_date)
        bars = tuple(self._normalize_market_bar(row, market) for row in rows)
        return KrxDailySnapshot(
            market=market,
            as_of_date=as_of_date,
            bars=bars,
            raw_response=response.body,
            source_url=endpoint,
            fetched_at=datetime.now(timezone.utc),
        )

    def fetch_instrument_snapshot(
        self, market: KrxMarket, as_of_date: date
    ) -> KrxInstrumentSnapshot:
        """Fetch a point-in-time instrument master snapshot for DART-to-KRX joins."""

        endpoint = self._endpoint(self._instrument_endpoints[market])
        response, rows = self._get_records(endpoint, as_of_date)
        instruments = tuple(self._normalize_instrument(row, market, as_of_date) for row in rows)
        return KrxInstrumentSnapshot(
            market=market,
            as_of_date=as_of_date,
            instruments=instruments,
            raw_response=response.body,
            source_url=endpoint,
            fetched_at=datetime.now(timezone.utc),
        )

    def _endpoint(self, path: str) -> str:
        return f"{self._base_url}/{path.lstrip('/')}"

    def _get_records(
        self, endpoint: str, as_of_date: date
    ) -> tuple[HttpResponse, list[Mapping[str, object]]]:
        response = self._transport.get(
            endpoint,
            params={"basDd": as_of_date.strftime("%Y%m%d")},
            headers={
                "AUTH_KEY": self._auth_key,
                "Accept": "application/json",
                "User-Agent": "open-source-intelligene/0.1",
            },
            timeout_seconds=self._timeout_seconds,
        )
        if response.status_code >= 400:
            raise RemoteServiceError("KRX Open API", str(response.status_code), "HTTP request failed")
        try:
            payload = json.loads(response.body.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise SourcePayloadError("KRX Open API returned a non-JSON payload") from error
        if not isinstance(payload, dict):
            raise SourcePayloadError("KRX Open API returned a non-object JSON payload")
        rows = self._extract_rows(payload)
        return response, rows

    @staticmethod
    def _extract_rows(payload: Mapping[str, object]) -> list[Mapping[str, object]]:
        for key in ("OutBlock_1", "outBlock_1", "output", "data"):
            candidate = payload.get(key)
            if isinstance(candidate, list):
                if not all(isinstance(row, dict) for row in candidate):
                    raise SourcePayloadError(f"KRX response field {key!r} contains a non-object row")
                return candidate
        error_message = payload.get("message") or payload.get("msg") or "No data block in KRX response"
        error_status = payload.get("status") or payload.get("code") or "payload"
        raise RemoteServiceError("KRX Open API", str(error_status), str(error_message))

    @staticmethod
    def _normalize_market_bar(row: Mapping[str, object], requested_market: KrxMarket) -> MarketBar:
        raw_ticker = _first_text(row, "ISU_SRT_CD", "ISU_CD")
        ticker = normalize_optional_ticker(raw_ticker)
        if ticker is None:
            raise SourcePayloadError("KRX daily payload does not contain a six-digit short ticker")
        trade_date = parse_basic_date(_required_text(row, "BAS_DD"))
        return MarketBar(
            trade_date=trade_date,
            market=_first_text(row, "MKT_NM", "MKT_TP_NM") or requested_market.value,
            ticker=ticker,
            name=_required_text(row, "ISU_NM", "ISU_ABBRV"),
            open_price=_optional_decimal(row, "TDD_OPNPRC"),
            high_price=_optional_decimal(row, "TDD_HGPRC"),
            low_price=_optional_decimal(row, "TDD_LWPRC"),
            close_price=_required_decimal(row, "TDD_CLSPRC"),
            volume=_optional_int(row, "ACC_TRDVOL", "TDD_VLM"),
            turnover_krw=_optional_decimal(row, "ACC_TRDVAL", "TDD_TRDVAL"),
            market_cap_krw=_optional_decimal(row, "MKTCAP"),
            listed_shares=_optional_int(row, "LIST_SHRS"),
        )

    @staticmethod
    def _normalize_instrument(
        row: Mapping[str, object], requested_market: KrxMarket, as_of_date: date
    ) -> InstrumentSnapshot:
        ticker = normalize_optional_ticker(_required_text(row, "ISU_SRT_CD"))
        if ticker is None:
            raise SourcePayloadError("KRX instrument payload has a blank short ticker")
        listing_raw = _first_text(row, "LIST_DD")
        return InstrumentSnapshot(
            as_of_date=as_of_date,
            market=_first_text(row, "MKT_TP_NM", "MKT_NM") or requested_market.value,
            isin=_required_text(row, "ISU_CD"),
            ticker=ticker,
            name=_required_text(row, "ISU_NM", "ISU_ABBRV"),
            listing_date=parse_basic_date(listing_raw) if listing_raw else None,
            security_group=_first_text(row, "SECUGRP_NM", "SECU_GRP_NM"),
            listed_shares=_optional_int(row, "LIST_SHRS"),
        )


def _first_text(row: Mapping[str, object], *keys: str) -> str | None:
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip() not in {"", "-"}:
            return str(value).strip()
    return None


def _required_text(row: Mapping[str, object], *keys: str) -> str:
    value = _first_text(row, *keys)
    if value is None:
        raise SourcePayloadError(f"KRX payload is missing required field(s): {', '.join(keys)}")
    return value


def _optional_decimal(row: Mapping[str, object], *keys: str) -> Decimal | None:
    text = _first_text(row, *keys)
    if text is None:
        return None
    try:
        return Decimal(text.replace(",", ""))
    except InvalidOperation as error:
        raise SourcePayloadError(f"KRX numeric field {keys[0]!r} is invalid: {text!r}") from error


def _required_decimal(row: Mapping[str, object], *keys: str) -> Decimal:
    result = _optional_decimal(row, *keys)
    if result is None:
        raise SourcePayloadError(f"KRX payload is missing required field(s): {', '.join(keys)}")
    return result


def _optional_int(row: Mapping[str, object], *keys: str) -> int | None:
    value = _optional_decimal(row, *keys)
    if value is None:
        return None
    if value != value.to_integral_value():
        raise SourcePayloadError(f"KRX integer field {keys[0]!r} is non-integral: {value!s}")
    return int(value)
