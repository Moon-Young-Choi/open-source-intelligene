"""Official OpenDART adapter with immutable filing-index and document contracts."""

from __future__ import annotations

import io
import hashlib
import json
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import PurePosixPath
from typing import Iterator, Mapping
from xml.etree import ElementTree

from .errors import DocumentUnavailable, RemoteServiceError, SourcePayloadError
from .http import HttpResponse, HttpTransport, UrllibTransport
from .models import CorpCode, DisclosureRecord, normalize_optional_ticker, parse_basic_date


DEFAULT_DART_API_BASE_URL = "https://opendart.fss.or.kr/api"
DART_CORP_CODE_ROW_SCHEMA_VERSION = "1.0"
DART_DISCLOSURE_INDEX_ROW_SCHEMA_VERSION = "1.0"
DART_DOCUMENT_ROW_SCHEMA_VERSION = "1.0"
DART_QUERY_FINGERPRINT_VERSION = "1"
_NO_DATA_STATUS = "013"
_UNAVAILABLE_DOCUMENT_STATUSES = {"013", "014"}
_SENSITIVE_QUERY_KEYS = {"crtfc_key", "api_key", "auth_key", "servicekey"}


def canonical_dart_query_parameters(
    parameters: Mapping[str, str | int | None],
) -> dict[str, str]:
    """Return the exact wire-level query shape without credentials or empty values."""

    return dict(
        sorted(
            (
                str(key),
                str(value),
            )
            for key, value in parameters.items()
            if str(key).lower() not in _SENSITIVE_QUERY_KEYS
            and value is not None
            and value != ""
        )
    )


def dart_query_fingerprint(parameters: Mapping[str, str | int | None]) -> str:
    """Hash a canonical credential-free DART query parameter mapping."""

    canonical = canonical_dart_query_parameters(parameters)
    payload = json.dumps(
        canonical,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _set_query_provenance(instance: object, parameters: Mapping[str, str | int | None]) -> None:
    canonical = canonical_dart_query_parameters(parameters)
    expected_fingerprint = dart_query_fingerprint(canonical)
    provided_fingerprint = getattr(instance, "query_fingerprint")
    if provided_fingerprint and provided_fingerprint != expected_fingerprint:
        raise ValueError("DART query fingerprint does not match its canonical parameters")
    object.__setattr__(instance, "query_parameters", canonical)
    object.__setattr__(instance, "query_fingerprint", expected_fingerprint)


@dataclass(frozen=True, slots=True)
class CorpCodeSnapshot:
    records: tuple[CorpCode, ...]
    archive: bytes
    source_url: str
    fetched_at: datetime
    query_parameters: Mapping[str, str | int | None] = field(default_factory=dict)
    query_fingerprint: str = ""

    def __post_init__(self) -> None:
        _set_query_provenance(self, self.query_parameters)


@dataclass(frozen=True, slots=True)
class DisclosurePage:
    records: tuple[DisclosureRecord, ...]
    page_number: int
    total_pages: int
    query_parameters: Mapping[str, str | int]
    raw_response: bytes
    source_url: str
    fetched_at: datetime
    query_fingerprint: str = ""

    def __post_init__(self) -> None:
        _set_query_provenance(self, self.query_parameters)


@dataclass(frozen=True, slots=True)
class DocumentArchive:
    rcept_no: str
    archive: bytes
    member_names: tuple[str, ...]
    source_url: str
    fetched_at: datetime
    query_parameters: Mapping[str, str | int | None] = field(default_factory=dict)
    query_fingerprint: str = ""

    def __post_init__(self) -> None:
        parameters = self.query_parameters or {"rcept_no": self.rcept_no}
        _set_query_provenance(self, parameters)
        if self.query_parameters.get("rcept_no") != self.rcept_no:
            raise ValueError("DART document query must contain its exact receipt number")


class DartClient:
    """Call only documented OpenDART endpoints; no DART HTML scraping is required."""

    def __init__(
        self,
        api_key: str,
        *,
        transport: HttpTransport | None = None,
        base_url: str = DEFAULT_DART_API_BASE_URL,
        timeout_seconds: float = 30.0,
    ) -> None:
        if not api_key.strip():
            raise ValueError("OpenDART API key cannot be blank")
        self._api_key = api_key.strip()
        self._transport = transport or UrllibTransport()
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds

    def snapshot_corp_codes(self) -> CorpCodeSnapshot:
        """Download the official corporation-code ZIP and parse its XML contents."""

        endpoint = self._endpoint("corpCode.xml")
        params = {"crtfc_key": self._api_key}
        response = self._get_binary(endpoint, params)
        records = self._parse_corp_code_archive(response.body)
        return CorpCodeSnapshot(
            records=records,
            archive=response.body,
            source_url=endpoint,
            fetched_at=datetime.now(timezone.utc),
            query_parameters=params,
        )

    def iter_disclosure_pages(
        self,
        *,
        start_date: date,
        end_date: date,
        corporate_class: str | None = None,
        corp_code: str | None = None,
        disclosure_type: str | None = None,
        before_request: Callable[[], None] | None = None,
    ) -> Iterator[DisclosurePage]:
        """Yield every index page while retaining corrections as independent rows."""

        if end_date < start_date:
            raise ValueError("end_date cannot precede start_date")
        if corp_code is None and (end_date - start_date).days > 92:
            raise ValueError(
                "OpenDART limits no-corporation disclosure searches to three months; "
                "split the requested date range."
            )
        if corp_code is not None and (len(corp_code) != 8 or not corp_code.isdigit()):
            raise ValueError("corp_code must be an eight-digit DART corporate code")
        if corporate_class is not None and corporate_class not in {"Y", "K", "N", "E"}:
            raise ValueError("corporate_class must be one of Y, K, N, or E")

        page_number = 1
        endpoint = self._endpoint("list.json")
        while True:
            params = {
                "crtfc_key": self._api_key,
                "bgn_de": start_date.strftime("%Y%m%d"),
                "end_de": end_date.strftime("%Y%m%d"),
                "last_reprt_at": "N",
                "corp_code": corp_code,
                "corp_cls": corporate_class,
                "pblntf_ty": disclosure_type,
                "sort": "date",
                "sort_mth": "asc",
                "page_no": page_number,
                "page_count": 100,
            }
            if before_request is not None:
                before_request()
            response, payload = self._get_json(endpoint, params, allow_no_data=True)
            if payload is None:
                yield DisclosurePage(
                    records=(),
                    page_number=1,
                    total_pages=1,
                    query_parameters=canonical_dart_query_parameters(params),
                    raw_response=response.body,
                    source_url=endpoint,
                    fetched_at=datetime.now(timezone.utc),
                )
                return

            total_pages = int(payload.get("total_page") or 1)
            items = payload.get("list") or []
            if not isinstance(items, list):
                raise SourcePayloadError("OpenDART list response has a non-list 'list' field")
            records = tuple(self._normalize_disclosure(item) for item in items)
            safe_query_parameters = canonical_dart_query_parameters(params)
            yield DisclosurePage(
                records=records,
                page_number=page_number,
                total_pages=total_pages,
                query_parameters=safe_query_parameters,
                raw_response=response.body,
                source_url=endpoint,
                fetched_at=datetime.now(timezone.utc),
            )
            if page_number >= total_pages:
                return
            page_number += 1

    def fetch_document_archive(self, rcept_no: str) -> DocumentArchive:
        """Fetch a filing's original ZIP without choosing a representative HTML file."""

        if len(rcept_no) != 14 or not rcept_no.isdigit():
            raise ValueError("rcept_no must be a fourteen-digit DART receipt number")
        endpoint = self._endpoint("document.xml")
        params = {"crtfc_key": self._api_key, "rcept_no": rcept_no}
        response = self._get_binary(endpoint, params)
        members = self._inspect_zip(response.body)
        return DocumentArchive(
            rcept_no=rcept_no,
            archive=response.body,
            member_names=members,
            source_url=endpoint,
            fetched_at=datetime.now(timezone.utc),
            query_parameters=params,
        )

    def _endpoint(self, name: str) -> str:
        return f"{self._base_url}/{name}"

    def _get_json(
        self,
        endpoint: str,
        params: Mapping[str, str | int | None],
        *,
        allow_no_data: bool = False,
    ) -> tuple[HttpResponse, Mapping[str, object] | None]:
        response = self._transport.get(
            endpoint,
            params=params,
            headers={"Accept": "application/json", "User-Agent": "open-source-intelligene/0.1"},
            timeout_seconds=self._timeout_seconds,
        )
        try:
            payload = json.loads(response.body.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise SourcePayloadError("OpenDART returned a non-JSON disclosure response") from error
        if not isinstance(payload, dict):
            raise SourcePayloadError("OpenDART returned a non-object JSON response")

        status = str(payload.get("status", "HTTP" if response.status_code >= 400 else ""))
        message = str(payload.get("message", "Unknown OpenDART response"))
        if status == "000" and response.status_code < 400:
            return response, payload
        if allow_no_data and status == _NO_DATA_STATUS:
            return response, None
        raise RemoteServiceError("OpenDART", status or str(response.status_code), message)

    def _get_binary(
        self,
        endpoint: str,
        params: Mapping[str, str | int | None],
    ) -> HttpResponse:
        response = self._transport.get(
            endpoint,
            params=params,
            headers={"Accept": "application/zip", "User-Agent": "open-source-intelligene/0.1"},
            timeout_seconds=self._timeout_seconds,
        )
        if zipfile.is_zipfile(io.BytesIO(response.body)) and response.status_code < 400:
            return response

        status, message = self._parse_binary_error(response.body, response.status_code)
        if endpoint.endswith("document.xml") and status in _UNAVAILABLE_DOCUMENT_STATUSES:
            raise DocumentUnavailable("OpenDART", status, message)
        raise RemoteServiceError("OpenDART", status, message)

    @staticmethod
    def _parse_corp_code_archive(archive: bytes) -> tuple[CorpCode, ...]:
        members = DartClient._inspect_zip(archive)
        xml_members = [member for member in members if member.lower().endswith(".xml")]
        if not xml_members:
            raise SourcePayloadError("OpenDART corporation-code ZIP has no XML member")
        with zipfile.ZipFile(io.BytesIO(archive)) as compressed:
            xml_bytes = compressed.read(xml_members[0])
        try:
            root = ElementTree.fromstring(xml_bytes)
        except ElementTree.ParseError as error:
            raise SourcePayloadError("OpenDART corporation-code XML is malformed") from error

        records: list[CorpCode] = []
        for node in root.findall(".//list"):
            corp_code = (node.findtext("corp_code") or "").strip()
            corp_name = (node.findtext("corp_name") or "").strip()
            stock_code = normalize_optional_ticker(node.findtext("stock_code"))
            modify_raw = (node.findtext("modify_date") or "").strip()
            modify_date = parse_basic_date(modify_raw) if modify_raw else None
            records.append(
                CorpCode(
                    corp_code=corp_code,
                    corp_name=corp_name,
                    stock_code=stock_code,
                    modify_date=modify_date,
                )
            )
        if not records:
            raise SourcePayloadError("OpenDART corporation-code XML contains no company records")
        return tuple(records)

    @staticmethod
    def _inspect_zip(archive: bytes) -> tuple[str, ...]:
        if not zipfile.is_zipfile(io.BytesIO(archive)):
            raise SourcePayloadError("Expected a ZIP payload from OpenDART")
        with zipfile.ZipFile(io.BytesIO(archive)) as compressed:
            infos = compressed.infolist()
            if len(infos) > 10_000:
                raise SourcePayloadError("OpenDART ZIP has too many members")
            if sum(info.file_size for info in infos) > 1_000_000_000:
                raise SourcePayloadError("OpenDART ZIP exceeds the configured uncompressed size guard")
            names: list[str] = []
            for info in infos:
                path = PurePosixPath(info.filename)
                if path.is_absolute() or ".." in path.parts:
                    raise SourcePayloadError("OpenDART ZIP contains an unsafe member path")
                names.append(info.filename)
        return tuple(names)

    @staticmethod
    def _normalize_disclosure(item: object) -> DisclosureRecord:
        if not isinstance(item, dict):
            raise SourcePayloadError("OpenDART list item is not a JSON object")
        return DisclosureRecord(
            rcept_no=str(item.get("rcept_no", "")).strip(),
            receipt_date=parse_basic_date(str(item.get("rcept_dt", ""))),
            corp_code=str(item.get("corp_code", "")).strip(),
            corp_name=str(item.get("corp_name", "")).strip(),
            stock_code=normalize_optional_ticker(item.get("stock_code")),
            report_name=str(item.get("report_nm", "")).strip(),
            corporate_class=str(item.get("corp_cls", "")).strip() or None,
            filer_name=str(item.get("flr_nm", "")).strip() or None,
            remarks=str(item.get("rm", "")).strip() or None,
        )

    @staticmethod
    def _parse_binary_error(body: bytes, http_status: int) -> tuple[str, str]:
        try:
            json_payload = json.loads(body.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            json_payload = None
        if isinstance(json_payload, dict):
            return str(json_payload.get("status", http_status)), str(
                json_payload.get("message", "OpenDART binary endpoint failed")
            )
        try:
            root = ElementTree.fromstring(body)
        except ElementTree.ParseError:
            return str(http_status), "OpenDART did not return a ZIP or a readable error payload"
        return (
            (root.findtext(".//status") or str(http_status)).strip(),
            (root.findtext(".//message") or "OpenDART binary endpoint failed").strip(),
        )
