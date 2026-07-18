"""Small dependency-free HTTP boundary used by the official source adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from urllib.request import Request, urlopen

from .errors import NetworkError


_SENSITIVE_QUERY_KEYS = {"crtfc_key", "api_key", "auth_key", "servicekey"}


@dataclass(frozen=True, slots=True)
class HttpResponse:
    """A raw HTTP response, retained so callers can persist exact source bytes."""

    url: str
    status_code: int
    headers: Mapping[str, str]
    body: bytes


class HttpTransport(Protocol):
    """Testable transport protocol; production code uses :class:`UrllibTransport`."""

    def get(
        self,
        url: str,
        *,
        params: Mapping[str, str | int | None] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_seconds: float = 30.0,
    ) -> HttpResponse:
        """Issue a GET request and return both success and HTTP-error bodies."""


def redact_url(url: str) -> str:
    """Return a safe URL representation that never exposes API credentials."""

    parts = urlsplit(url)
    query = [
        (key, "***" if key.lower() in _SENSITIVE_QUERY_KEYS else value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
    ]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))


class UrllibTransport:
    """Standard-library transport with no implicit retries or hidden caching."""

    def get(
        self,
        url: str,
        *,
        params: Mapping[str, str | int | None] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_seconds: float = 30.0,
    ) -> HttpResponse:
        query = {
            key: str(value)
            for key, value in (params or {}).items()
            if value is not None and value != ""
        }
        separator = "&" if "?" in url else "?"
        request_url = f"{url}{separator}{urlencode(query)}" if query else url
        request = Request(request_url, headers=dict(headers or {}), method="GET")

        try:
            with urlopen(request, timeout=timeout_seconds) as response:  # noqa: S310 - explicit public API URL
                return HttpResponse(
                    url=request_url,
                    status_code=response.status,
                    headers=dict(response.headers.items()),
                    body=response.read(),
                )
        except HTTPError as error:
            return HttpResponse(
                url=request_url,
                status_code=error.code,
                headers=dict(error.headers.items()) if error.headers else {},
                body=error.read(),
            )
        except URLError as error:
            safe_url = redact_url(request_url)
            raise NetworkError(f"Could not reach remote source: {safe_url}") from error
