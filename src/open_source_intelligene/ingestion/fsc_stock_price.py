"""Financial Services Commission Stock Price Information API adapter."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from enum import StrEnum

from .errors import RemoteServiceError, SourcePayloadError
from .http import HttpResponse, HttpTransport, UrllibTransport, redact_url
from .models import InstrumentSnapshot, MarketBar, normalize_optional_ticker, parse_basic_date


DEFAULT_FSC_STOCK_PRICE_API_BASE_URL = (
    "https://apis.data.go.kr/1160100/service/GetStockSecuritiesInfoService"
)
FSC_STOCK_PRICE_SOURCE_SCHEMA_VERSION = "1.0"
FSC_PRICE_BASIS = "provider_reported_unadjusted_nominal_ohlc"
_SERVICE_NAME = "FSC Stock Price Information API"
_SUCCESS_RESULT_CODE = "00"


class FscMarket(StrEnum):
    """Supported Korean-equity market filters for the daily MVP."""

    KOSPI = "KOSPI"
    KOSDAQ = "KOSDAQ"


@dataclass(frozen=True, slots=True)
class FscRawPage:
    """One immutable provider page with credential-free request provenance."""

    page_number: int
    num_rows: int
    total_count: int
    raw_response: bytes
    source_url: str
    query_parameters: Mapping[str, str | int]
    fetched_at: datetime


@dataclass(frozen=True, slots=True)
class FscDailySnapshot:
    """A complete date-and-market snapshot derived from every advertised page."""

    market: FscMarket
    as_of_date: date
    bars: tuple[MarketBar, ...]
    instruments: tuple[InstrumentSnapshot, ...]
    pages: tuple[FscRawPage, ...]
    source_schema_version: str = FSC_STOCK_PRICE_SOURCE_SCHEMA_VERSION
    price_basis: str = FSC_PRICE_BASIS

    def __post_init__(self) -> None:
        if not self.pages:
            raise ValueError("An FSC daily snapshot must retain at least one raw page")
        if len(self.bars) != len(self.instruments):
            raise ValueError("FSC bars and identity observations must have equal lengths")
        if any(page.total_count != len(self.bars) for page in self.pages):
            raise ValueError("FSC page totals must equal the normalized row count")
        if self.source_schema_version != FSC_STOCK_PRICE_SOURCE_SCHEMA_VERSION:
            raise ValueError("Unsupported FSC stock-price source schema version")
        if self.price_basis != FSC_PRICE_BASIS:
            raise ValueError("Unsupported FSC stock-price basis")


@dataclass(frozen=True, slots=True)
class FscCompleteMarketDay:
    """A session candidate that is complete only with both configured markets."""

    as_of_date: date
    snapshots: tuple[FscDailySnapshot, ...]

    def __post_init__(self) -> None:
        expected_markets = frozenset(FscMarket)
        observed_markets = frozenset(snapshot.market for snapshot in self.snapshots)
        if len(self.snapshots) != len(expected_markets) or observed_markets != expected_markets:
            raise ValueError("A complete FSC market day requires exactly KOSPI and KOSDAQ")
        if any(snapshot.as_of_date != self.as_of_date for snapshot in self.snapshots):
            raise ValueError("FSC market-day snapshots must share one trade date")
        if any(not snapshot.bars for snapshot in self.snapshots):
            raise ValueError("A complete FSC market day cannot contain an empty market snapshot")

        seen_tickers: set[str] = set()
        for snapshot in self.snapshots:
            for instrument in snapshot.instruments:
                if instrument.ticker in seen_tickers:
                    raise ValueError("A complete FSC market day contains a cross-market ticker conflict")
                seen_tickers.add(instrument.ticker)

    @property
    def bars(self) -> tuple[MarketBar, ...]:
        """Return a deterministic KOSPI-then-KOSDAQ market-bar sequence."""

        by_market = {snapshot.market: snapshot for snapshot in self.snapshots}
        return tuple(bar for market in FscMarket for bar in by_market[market].bars)

    @property
    def instruments(self) -> tuple[InstrumentSnapshot, ...]:
        """Return identity observations in the same deterministic market order."""

        by_market = {snapshot.market: snapshot for snapshot in self.snapshots}
        return tuple(
            instrument
            for market in FscMarket
            for instrument in by_market[market].instruments
        )


@dataclass(frozen=True, slots=True)
class _ParsedPage:
    page_number: int
    num_rows: int
    total_count: int
    rows: tuple[Mapping[str, object], ...]


class FscStockPriceClient:
    """Fetch complete FSC daily snapshots using query-key authentication."""

    def __init__(
        self,
        service_key: str,
        *,
        transport: HttpTransport | None = None,
        base_url: str = DEFAULT_FSC_STOCK_PRICE_API_BASE_URL,
        timeout_seconds: float = 30.0,
    ) -> None:
        if not service_key.strip():
            raise ValueError("FSC serviceKey cannot be blank")
        if not base_url.strip():
            raise ValueError("FSC Stock Price API base URL cannot be blank")
        self._service_key = service_key.strip()
        self._transport = transport or UrllibTransport()
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds

    def fetch_daily_snapshot(
        self,
        market: FscMarket,
        as_of_date: date,
        *,
        num_rows: int = 1_000,
        before_request: Callable[[], None] | None = None,
    ) -> FscDailySnapshot:
        """Fetch and validate all advertised pages for one market and trade date."""

        if isinstance(num_rows, bool) or not isinstance(num_rows, int) or num_rows <= 0:
            raise ValueError("num_rows must be a positive integer")

        endpoint = self._endpoint("getStockPriceInfo")
        requested_page = 1
        advertised_total: int | None = None
        advertised_page_size: int | None = None
        raw_pages: list[FscRawPage] = []
        rows: list[Mapping[str, object]] = []

        while True:
            params: dict[str, str | int] = {
                "serviceKey": self._service_key,
                "resultType": "json",
                "basDt": as_of_date.strftime("%Y%m%d"),
                "mrktCls": market.value,
                "pageNo": requested_page,
                "numOfRows": num_rows,
            }
            if before_request is not None:
                before_request()
            response = self._transport.get(
                endpoint,
                params=params,
                headers={
                    "Accept": "application/json",
                    "User-Agent": "open-source-intelligene/0.1",
                },
                timeout_seconds=self._timeout_seconds,
            )
            parsed = self._parse_page(response, requested_page=requested_page)
            if advertised_total is None:
                advertised_total = parsed.total_count
                advertised_page_size = parsed.num_rows
            elif (
                parsed.total_count != advertised_total
                or parsed.num_rows != advertised_page_size
            ):
                raise SourcePayloadError(
                    "FSC pagination metadata changed before the snapshot completed"
                )

            expected_rows = self._expected_page_row_count(
                page_number=requested_page,
                page_size=parsed.num_rows,
                total_count=parsed.total_count,
            )
            if len(parsed.rows) != expected_rows:
                raise SourcePayloadError(
                    "FSC page row count does not match its pagination metadata"
                )

            safe_params = {key: value for key, value in params.items() if key != "serviceKey"}
            raw_pages.append(
                FscRawPage(
                    page_number=parsed.page_number,
                    num_rows=parsed.num_rows,
                    total_count=parsed.total_count,
                    raw_response=response.body,
                    source_url=redact_url(endpoint),
                    query_parameters=safe_params,
                    fetched_at=datetime.now(timezone.utc),
                )
            )
            rows.extend(parsed.rows)

            total_pages = self._total_pages(parsed.total_count, parsed.num_rows)
            if requested_page >= total_pages:
                break
            requested_page += 1

        if advertised_total is None or len(rows) != advertised_total:
            raise SourcePayloadError("FSC snapshot did not contain every advertised row")

        bars: list[MarketBar] = []
        instruments: list[InstrumentSnapshot] = []
        seen_tickers: set[str] = set()
        for row in rows:
            bar, instrument = self._normalize_row(row, market, as_of_date)
            if bar.ticker in seen_tickers:
                raise SourcePayloadError(
                    "FSC snapshot contains a duplicate or conflicting ticker observation"
                )
            seen_tickers.add(bar.ticker)
            bars.append(bar)
            instruments.append(instrument)

        return FscDailySnapshot(
            market=market,
            as_of_date=as_of_date,
            bars=tuple(bars),
            instruments=tuple(instruments),
            pages=tuple(raw_pages),
        )

    def _endpoint(self, name: str) -> str:
        return f"{self._base_url}/{name}"

    def _parse_page(self, response: HttpResponse, *, requested_page: int) -> _ParsedPage:
        try:
            payload = json.loads(response.body.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            if response.status_code >= 400:
                raise RemoteServiceError(
                    _SERVICE_NAME, str(response.status_code), "HTTP request failed"
                ) from error
            raise SourcePayloadError("FSC Stock Price API returned a non-JSON payload") from error
        if not isinstance(payload, dict):
            raise SourcePayloadError("FSC Stock Price API returned a non-object JSON payload")

        response_node = payload.get("response")
        if not isinstance(response_node, dict):
            if response.status_code >= 400:
                raise RemoteServiceError(
                    _SERVICE_NAME, str(response.status_code), "HTTP request failed"
                )
            raise SourcePayloadError("FSC response is missing the response object")

        header = response_node.get("header")
        if not isinstance(header, dict):
            if response.status_code >= 400:
                raise RemoteServiceError(
                    _SERVICE_NAME, str(response.status_code), "HTTP request failed"
                )
            raise SourcePayloadError("FSC response is missing the header object")

        result_code = _optional_text(header, "resultCode")
        result_message = self._redact_secret(
            _optional_text(header, "resultMsg") or "Provider request failed"
        )
        if response.status_code >= 400 or result_code != _SUCCESS_RESULT_CODE:
            status = result_code or str(response.status_code)
            raise RemoteServiceError(_SERVICE_NAME, status, result_message)

        body = response_node.get("body")
        if not isinstance(body, dict):
            raise SourcePayloadError("FSC response is missing the body object")
        page_number = _required_nonnegative_int(body, "pageNo")
        page_size = _required_nonnegative_int(body, "numOfRows")
        total_count = _required_nonnegative_int(body, "totalCount")
        if page_number != requested_page:
            raise SourcePayloadError("FSC response page number does not match the request")
        if page_size <= 0:
            raise SourcePayloadError("FSC response numOfRows must be positive")
        rows = _extract_items(body, total_count=total_count)
        return _ParsedPage(
            page_number=page_number,
            num_rows=page_size,
            total_count=total_count,
            rows=rows,
        )

    def _redact_secret(self, value: str) -> str:
        return value.replace(self._service_key, "***")

    @staticmethod
    def _total_pages(total_count: int, page_size: int) -> int:
        return max(1, (total_count + page_size - 1) // page_size)

    @staticmethod
    def _expected_page_row_count(
        *, page_number: int, page_size: int, total_count: int
    ) -> int:
        rows_before_page = (page_number - 1) * page_size
        return max(0, min(page_size, total_count - rows_before_page))

    @staticmethod
    def _normalize_row(
        row: Mapping[str, object], requested_market: FscMarket, as_of_date: date
    ) -> tuple[MarketBar, InstrumentSnapshot]:
        try:
            trade_date = parse_basic_date(_required_text(row, "basDt"))
        except ValueError as error:
            raise SourcePayloadError("FSC payload contains an invalid basDt") from error
        if trade_date != as_of_date:
            raise SourcePayloadError("FSC payload contains a date outside the requested snapshot")

        observed_market = _required_text(row, "mrktCtg")
        if observed_market.upper() != requested_market.value:
            raise SourcePayloadError("FSC payload contains a market outside the requested snapshot")

        try:
            ticker = normalize_optional_ticker(_required_text(row, "srtnCd"))
        except ValueError as error:
            raise SourcePayloadError("FSC payload contains an invalid short ticker") from error
        if ticker is None:
            raise SourcePayloadError("FSC payload contains a blank short ticker")

        name = _required_text(row, "itmsNm")
        isin = _required_text(row, "isinCd")
        listed_shares = _optional_int(row, "lstgStCnt")
        bar = MarketBar(
            trade_date=trade_date,
            market=observed_market,
            ticker=ticker,
            name=name,
            open_price=_required_decimal(row, "mkp"),
            high_price=_required_decimal(row, "hipr"),
            low_price=_required_decimal(row, "lopr"),
            close_price=_required_decimal(row, "clpr"),
            volume=_optional_int(row, "trqu"),
            turnover_krw=_optional_decimal(row, "trPrc"),
            market_cap_krw=_optional_decimal(row, "mrktTotAmt"),
            listed_shares=listed_shares,
        )
        instrument = InstrumentSnapshot(
            as_of_date=trade_date,
            market=observed_market,
            isin=isin,
            ticker=ticker,
            name=name,
            listing_date=None,
            security_group=None,
            listed_shares=listed_shares,
        )
        return bar, instrument


def _optional_text(row: Mapping[str, object], key: str) -> str | None:
    value = row.get(key)
    if value is None:
        return None
    text = str(value).strip()
    if not text or text == "-":
        return None
    return text


def _required_text(row: Mapping[str, object], key: str) -> str:
    value = _optional_text(row, key)
    if value is None:
        raise SourcePayloadError(f"FSC payload is missing required field: {key}")
    return value


def _required_nonnegative_int(row: Mapping[str, object], key: str) -> int:
    text = _required_text(row, key)
    try:
        value = int(text)
    except ValueError as error:
        raise SourcePayloadError(f"FSC pagination field {key!r} is invalid") from error
    if value < 0:
        raise SourcePayloadError(f"FSC pagination field {key!r} cannot be negative")
    return value


def _optional_decimal(row: Mapping[str, object], key: str) -> Decimal | None:
    text = _optional_text(row, key)
    if text is None:
        return None
    try:
        value = Decimal(text.replace(",", ""))
    except InvalidOperation as error:
        raise SourcePayloadError(f"FSC numeric field {key!r} is invalid") from error
    if not value.is_finite():
        raise SourcePayloadError(f"FSC numeric field {key!r} is not finite")
    return value


def _required_decimal(row: Mapping[str, object], key: str) -> Decimal:
    value = _optional_decimal(row, key)
    if value is None:
        raise SourcePayloadError(f"FSC payload is missing required field: {key}")
    return value


def _optional_int(row: Mapping[str, object], key: str) -> int | None:
    value = _optional_decimal(row, key)
    if value is None:
        return None
    if value != value.to_integral_value():
        raise SourcePayloadError(f"FSC integer field {key!r} is non-integral")
    if value < 0:
        raise SourcePayloadError(f"FSC integer field {key!r} cannot be negative")
    return int(value)


def _extract_items(
    body: Mapping[str, object], *, total_count: int
) -> tuple[Mapping[str, object], ...]:
    items = body.get("items")
    if items in (None, ""):
        if total_count == 0:
            return ()
        raise SourcePayloadError("FSC response is missing items for a non-empty page set")

    candidate: object
    if isinstance(items, dict):
        candidate = items.get("item")
    else:
        candidate = items
    if isinstance(candidate, dict):
        candidate = [candidate]
    if not isinstance(candidate, list):
        raise SourcePayloadError("FSC response items are not a JSON array")
    if not all(isinstance(row, dict) for row in candidate):
        raise SourcePayloadError("FSC response items contain a non-object row")
    return tuple(candidate)
