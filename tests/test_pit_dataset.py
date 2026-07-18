from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from open_source_intelligene.document import DocumentBundleRef
from open_source_intelligene.ingestion.models import DisclosureRecord, InstrumentSnapshot, MarketBar
from open_source_intelligene.pit import DailyDatasetExampleBuilder, ObservedSessionCalendar


SESSIONS = (
    date(2024, 1, 2),
    date(2024, 1, 3),
    date(2024, 1, 4),
    date(2024, 1, 5),
    date(2024, 1, 8),
    date(2024, 1, 9),
    date(2024, 1, 10),
    date(2024, 1, 11),
    date(2024, 1, 12),
)


def _disclosure() -> DisclosureRecord:
    return DisclosureRecord(
        rcept_no="20240105000001",
        receipt_date=date(2024, 1, 5),
        corp_code="00126380",
        corp_name="Issuer",
        stock_code="005930",
        report_name="Filing",
        corporate_class="Y",
        filer_name="Issuer",
        remarks=None,
    )


def _document(rcept_no: str = "20240105000001") -> DocumentBundleRef:
    return DocumentBundleRef(
        rcept_no=rcept_no,
        archive_sha256="a" * 64,
        normalizer_version="0.2",
        entries_artifact_sha256="b" * 64,
        blocks_artifact_sha256="c" * 64,
    )


def _instrument() -> InstrumentSnapshot:
    return InstrumentSnapshot(
        as_of_date=date(2024, 1, 4),
        market="KOSPI",
        isin="KR7005930003",
        ticker="005930",
        name="Issuer",
        listing_date=date(1975, 6, 11),
        security_group="equity",
        listed_shares=5_969_782_550,
    )


def _bar(session: date, *, open_price: Decimal | None = Decimal("100")) -> MarketBar:
    close_price = Decimal("100") + Decimal(SESSIONS.index(session) + 1)
    return MarketBar(
        trade_date=session,
        market="KOSPI",
        ticker="005930",
        name="Issuer",
        open_price=open_price,
        high_price=close_price + Decimal("1"),
        low_price=Decimal("99"),
        close_price=close_price,
        volume=1_000_000,
        turnover_krw=Decimal("100000000"),
        market_cap_krw=Decimal("420000000000000"),
        listed_shares=5_969_782_550,
    )


def _builder() -> DailyDatasetExampleBuilder:
    return DailyDatasetExampleBuilder(
        ObservedSessionCalendar(SESSIONS), lookback_sessions=3, horizons=(1, 3, 5)
    )


def test_builder_binds_document_to_pre_event_context_and_future_path() -> None:
    example = _builder().build(
        _disclosure(),
        document=_document(),
        instruments=[_instrument()],
        market_bars=[_bar(session) for session in SESSIONS],
    )

    assert example.document.rcept_no == example.disclosure.rcept_no
    assert [bar.trade_date for bar in example.observation.market_context] == [
        date(2024, 1, 2),
        date(2024, 1, 3),
        date(2024, 1, 4),
    ]
    assert example.label.entry_session == date(2024, 1, 8)
    assert [bar.trade_date for bar in example.label.bars] == list(SESSIONS[4:])
    assert example.label.target_for(1).exit_session == date(2024, 1, 8)
    assert example.label.target_for(3).exit_session == date(2024, 1, 10)
    assert example.label.target_for(5).open_to_close_return == Decimal("0.09")


def test_builder_rejects_document_from_a_different_receipt() -> None:
    with pytest.raises(ValueError, match="Document bundle receipt number"):
        _builder().build(
            _disclosure(),
            document=_document("20240105000002"),
            instruments=[_instrument()],
            market_bars=[_bar(session) for session in SESSIONS],
        )


def test_builder_rejects_missing_execution_open_price() -> None:
    bars = [
        _bar(session, open_price=None if session == date(2024, 1, 8) else Decimal("100"))
        for session in SESSIONS
    ]

    with pytest.raises(ValueError, match="no open price"):
        _builder().build(
            _disclosure(),
            document=_document(),
            instruments=[_instrument()],
            market_bars=bars,
        )


def test_builder_rejects_missing_future_session_instead_of_padding() -> None:
    bars = [_bar(session) for session in SESSIONS if session != date(2024, 1, 10)]

    with pytest.raises(ValueError, match="post-execution KRX history"):
        _builder().build(
            _disclosure(),
            document=_document(),
            instruments=[_instrument()],
            market_bars=bars,
        )
