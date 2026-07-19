from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Callable, Mapping
from datetime import date

import pytest

from open_source_intelligene.ingestion.dart import DartClient, dart_query_fingerprint
from open_source_intelligene.ingestion.errors import DocumentUnavailable
from open_source_intelligene.ingestion.http import HttpResponse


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
        self.calls.append({"url": url, "params": dict(params or {}), "headers": dict(headers or {})})
        return self.callback(url, params or {}, headers or {})


def _zip_bytes(files: Mapping[str, bytes]) -> bytes:
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        for name, contents in files.items():
            archive.writestr(name, contents)
    return payload.getvalue()


def test_corp_code_snapshot_preserves_blank_stock_codes_and_hides_key() -> None:
    xml = b"""<result>
      <list><corp_code>00126380</corp_code><corp_name>Samsung</corp_name><stock_code>005930</stock_code><modify_date>20240102</modify_date></list>
      <list><corp_code>00164779</corp_code><corp_name>Private Corp</corp_name><stock_code>0068Y0</stock_code><modify_date></modify_date></list>
    </result>"""
    archive = _zip_bytes({"CORPCODE.xml": xml})
    transport = CallbackTransport(
        lambda url, params, headers: HttpResponse(url, 200, {}, archive)
    )

    snapshot = DartClient("not-in-source-url", transport=transport).snapshot_corp_codes()

    assert [record.stock_code for record in snapshot.records] == ["005930", "0068Y0"]
    assert snapshot.records[0].modify_date == date(2024, 1, 2)
    assert "not-in-source-url" not in snapshot.source_url
    assert transport.calls[0]["params"] == {"crtfc_key": "not-in-source-url"}
    assert snapshot.query_parameters == {}
    assert snapshot.query_fingerprint == dart_query_fingerprint({})


def test_disclosure_pages_keep_corrections_and_paginate() -> None:
    def response(url: str, params: Mapping[str, object], headers: Mapping[str, str]) -> HttpResponse:
        page = int(str(params["page_no"]))
        items = [
            {
                "rcept_no": f"2024010200000{page}",
                "rcept_dt": "20240102",
                "corp_code": "00126380",
                "corp_name": "삼성전자",
                "stock_code": "005930",
                "report_nm": "[기재정정]사업보고서" if page == 2 else "사업보고서",
                "corp_cls": "Y",
                "flr_nm": "삼성전자",
                "rm": "정" if page == 2 else "",
            }
        ]
        body = json.dumps({"status": "000", "total_page": 2, "list": items}).encode()
        return HttpResponse(url, 200, {}, body)

    transport = CallbackTransport(response)
    pages = list(
        DartClient("key", transport=transport).iter_disclosure_pages(
            start_date=date(2024, 1, 1),
            end_date=date(2024, 1, 2),
            corporate_class="Y",
            corp_code="00126380",
            disclosure_type="A",
        )
    )

    assert [len(page.records) for page in pages] == [1, 1]
    assert pages[1].records[0].has_correction_marker
    assert all(call["params"]["last_reprt_at"] == "N" for call in transport.calls)
    assert transport.calls[-1]["params"]["page_no"] == 2
    assert "crtfc_key" not in pages[0].query_parameters
    assert pages[0].query_parameters["bgn_de"] == "20240101"
    assert pages[0].query_parameters == {
        "bgn_de": "20240101",
        "corp_cls": "Y",
        "corp_code": "00126380",
        "end_de": "20240102",
        "last_reprt_at": "N",
        "page_count": "100",
        "page_no": "1",
        "pblntf_ty": "A",
        "sort": "date",
        "sort_mth": "asc",
    }
    assert pages[0].query_fingerprint == dart_query_fingerprint(
        pages[0].query_parameters
    )
    assert pages[0].query_fingerprint != pages[1].query_fingerprint


def test_disclosure_no_data_response_remains_an_exact_empty_page() -> None:
    raw = json.dumps({"status": "013", "message": "no data"}).encode()
    transport = CallbackTransport(
        lambda url, _params, _headers: HttpResponse(url, 200, {}, raw)
    )

    pages = list(
        DartClient("key", transport=transport).iter_disclosure_pages(
            start_date=date(2024, 1, 1),
            end_date=date(2024, 1, 1),
            corporate_class="K",
        )
    )

    assert len(pages) == 1
    assert pages[0].records == ()
    assert pages[0].raw_response == raw
    assert pages[0].page_number == pages[0].total_pages == 1


def test_document_archive_retains_only_credential_free_query_provenance() -> None:
    archive = _zip_bytes({"main.xml": b"<html/>"})
    transport = CallbackTransport(
        lambda url, params, headers: HttpResponse(url, 200, {}, archive)
    )

    document = DartClient("secret", transport=transport).fetch_document_archive(
        "20240102000001"
    )

    assert document.query_parameters == {"rcept_no": "20240102000001"}
    assert document.query_fingerprint == dart_query_fingerprint(document.query_parameters)
    assert "secret" not in json.dumps(document.query_parameters)


def test_document_unavailable_is_typed_and_key_is_not_exposed() -> None:
    body = b"<result><status>014</status><message>file unavailable</message></result>"
    transport = CallbackTransport(lambda url, params, headers: HttpResponse(url, 200, {}, body))

    with pytest.raises(DocumentUnavailable) as error:
        DartClient("very-secret-key", transport=transport).fetch_document_archive("20240102000001")

    assert "very-secret-key" not in str(error.value)
