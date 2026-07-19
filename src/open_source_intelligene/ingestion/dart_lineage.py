"""Official DART filing-viewer adapter for exact correction-family receipt links."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from collections.abc import Callable

from .errors import RemoteServiceError, SourcePayloadError
from .http import HttpTransport, UrllibTransport, redact_url


DEFAULT_DART_FILING_VIEWER_URL = "https://dart.fss.or.kr/dsaf001/main.do"
DART_CORRECTION_FAMILY_ROW_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True, slots=True)
class CorrectionFamilySnapshot:
    requested_rcept_no: str
    family_receipts: tuple[str, ...]
    raw_response: bytes
    source_url: str
    fetched_at: datetime
    query_parameters: dict[str, str]

    def __post_init__(self) -> None:
        if len(self.requested_rcept_no) != 14 or not self.requested_rcept_no.isdigit():
            raise ValueError("Requested DART receipt must contain fourteen digits")
        if self.family_receipts != tuple(sorted(set(self.family_receipts))):
            raise ValueError("DART correction-family receipts must be sorted and unique")
        if self.requested_rcept_no not in self.family_receipts:
            raise ValueError("DART correction family does not contain the requested receipt")
        if self.query_parameters != {"rcpNo": self.requested_rcept_no}:
            raise ValueError("DART correction-family query provenance is inconsistent")


class _FamilySelectParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.family_select_count = 0
        self._inside_family = False
        self.receipts: list[str] = []

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        values = dict(attrs)
        if tag.casefold() == "select" and values.get("id") == "family":
            if self._inside_family:
                raise SourcePayloadError("DART family selector is nested or malformed")
            self.family_select_count += 1
            self._inside_family = True
            return
        if tag.casefold() != "option" or not self._inside_family:
            return
        value = values.get("value") or ""
        if value == "null":
            return
        prefix = "rcpNo="
        if not value.startswith(prefix):
            raise SourcePayloadError("DART family option has an unknown value contract")
        rcept_no = value.removeprefix(prefix)
        if len(rcept_no) != 14 or not rcept_no.isdigit():
            raise SourcePayloadError("DART family option receipt number is invalid")
        self.receipts.append(rcept_no)

    def handle_endtag(self, tag: str) -> None:
        if tag.casefold() == "select" and self._inside_family:
            self._inside_family = False


def parse_correction_family_html(content: bytes, requested_rcept_no: str) -> tuple[str, ...]:
    """Parse only the official selector values; visible labels never drive lineage."""

    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise SourcePayloadError("DART filing detail is not UTF-8 HTML") from error
    parser = _FamilySelectParser()
    try:
        parser.feed(text)
        parser.close()
    except (SourcePayloadError, AssertionError) as error:
        if isinstance(error, SourcePayloadError):
            raise
        raise SourcePayloadError("DART family selector HTML is malformed") from error
    if parser.family_select_count != 1:
        raise SourcePayloadError("DART filing detail lacks one exact family selector")
    receipts = tuple(sorted(set(parser.receipts)))
    if len(receipts) != len(parser.receipts):
        raise SourcePayloadError("DART family selector repeats a receipt number")
    if requested_rcept_no not in receipts:
        raise SourcePayloadError("DART family selector omits the requested receipt")
    return receipts


class DartCorrectionFamilyClient:
    """Fetch the public official filing page and retain its exact family selector."""

    def __init__(
        self,
        *,
        transport: HttpTransport | None = None,
        viewer_url: str = DEFAULT_DART_FILING_VIEWER_URL,
        timeout_seconds: float = 30.0,
    ) -> None:
        if not viewer_url.strip():
            raise ValueError("DART filing viewer URL cannot be blank")
        self._transport = transport or UrllibTransport()
        self._viewer_url = viewer_url
        self._timeout_seconds = timeout_seconds

    def fetch_family(
        self,
        rcept_no: str,
        *,
        before_request: Callable[[], None] | None = None,
    ) -> CorrectionFamilySnapshot:
        if len(rcept_no) != 14 or not rcept_no.isdigit():
            raise ValueError("rcept_no must contain fourteen digits")
        params = {"rcpNo": rcept_no}
        if before_request is not None:
            before_request()
        response = self._transport.get(
            self._viewer_url,
            params=params,
            headers={
                "Accept": "text/html",
                "User-Agent": "open-source-intelligene/0.1",
            },
            timeout_seconds=self._timeout_seconds,
        )
        if response.status_code >= 400:
            raise RemoteServiceError(
                "DART filing viewer",
                str(response.status_code),
                "HTTP request failed",
            )
        receipts = parse_correction_family_html(response.body, rcept_no)
        return CorrectionFamilySnapshot(
            requested_rcept_no=rcept_no,
            family_receipts=receipts,
            raw_response=response.body,
            source_url=redact_url(self._viewer_url),
            fetched_at=datetime.now(timezone.utc),
            query_parameters=params,
        )
