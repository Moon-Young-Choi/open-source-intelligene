"""Canonical, source-neutral records at the data-ingestion boundary."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
import re


_MARKET_TICKER_RE = re.compile(r"^[0-9A-Z]{6}$")


def parse_basic_date(value: str) -> date:
    """Parse the YYYYMMDD dates returned by both official APIs."""

    normalized = value.strip().replace("-", "")
    if len(normalized) != 8 or not normalized.isdigit():
        raise ValueError(f"Expected a YYYYMMDD date, received {value!r}")
    return date.fromisoformat(f"{normalized[:4]}-{normalized[4:6]}-{normalized[6:]}")


def normalize_optional_ticker(value: object | None) -> str | None:
    """Keep leading zeroes and map blank source values to ``None``."""

    if value is None:
        return None
    ticker = str(value).strip()
    if not ticker or ticker == "-":
        return None
    normalized = ticker.upper()
    if not _MARKET_TICKER_RE.fullmatch(normalized):
        raise ValueError(f"Expected a six-character market ticker, received {value!r}")
    return normalized


@dataclass(frozen=True, slots=True)
class CorpCode:
    """DART's company identifier and its latest reported stock-code mapping."""

    corp_code: str
    corp_name: str
    stock_code: str | None
    modify_date: date | None

    def __post_init__(self) -> None:
        if len(self.corp_code) != 8 or not self.corp_code.isdigit():
            raise ValueError(f"Invalid DART corporate code: {self.corp_code!r}")
        if not self.corp_name:
            raise ValueError("A DART corporate name is required")


@dataclass(frozen=True, slots=True)
class DisclosureRecord:
    """An immutable filing-index row; correction flags remain provenance metadata."""

    rcept_no: str
    receipt_date: date
    corp_code: str
    corp_name: str
    stock_code: str | None
    report_name: str
    corporate_class: str | None
    filer_name: str | None
    remarks: str | None

    def __post_init__(self) -> None:
        if len(self.rcept_no) != 14 or not self.rcept_no.isdigit():
            raise ValueError(f"Invalid DART receipt number: {self.rcept_no!r}")
        if len(self.corp_code) != 8 or not self.corp_code.isdigit():
            raise ValueError(f"Invalid DART corporate code: {self.corp_code!r}")
        if not self.report_name:
            raise ValueError("A disclosure report name is required")

    @property
    def has_correction_marker(self) -> bool:
        """Expose correction lineage without turning it into a model feature."""

        return "정정" in self.report_name or bool(self.remarks and "정" in self.remarks)


@dataclass(frozen=True, slots=True)
class MarketBar:
    """A daily market observation, deliberately kept as raw source fields."""

    trade_date: date
    market: str
    ticker: str
    name: str
    open_price: Decimal | None
    high_price: Decimal | None
    low_price: Decimal | None
    close_price: Decimal
    volume: int | None
    turnover_krw: Decimal | None
    market_cap_krw: Decimal | None
    listed_shares: int | None

    def __post_init__(self) -> None:
        normalize_optional_ticker(self.ticker)
        if not self.market:
            raise ValueError("A market label is required")
        if not self.name:
            raise ValueError("An instrument name is required")
        if self.close_price < 0:
            raise ValueError("Close price cannot be negative")
        for value in (self.open_price, self.high_price, self.low_price):
            if value is not None and value < 0:
                raise ValueError("OHLC prices cannot be negative")
        if self.volume is not None and self.volume < 0:
            raise ValueError("Volume cannot be negative")


@dataclass(frozen=True, slots=True)
class InstrumentSnapshot:
    """A point-in-time instrument identity observation used for identifier joins."""

    as_of_date: date
    market: str
    isin: str
    ticker: str
    name: str
    listing_date: date | None
    security_group: str | None
    listed_shares: int | None

    def __post_init__(self) -> None:
        normalize_optional_ticker(self.ticker)
        if not self.isin:
            raise ValueError("An ISIN is required")
        if not self.name:
            raise ValueError("An instrument name is required")
