"""Typed failures for external data ingestion.

The exception messages intentionally exclude credentials.  OpenDART requires a
query-string key, whereas KRX requires a request header; neither should reach a
log, manifest, or traceback message produced by this package.
"""

from __future__ import annotations


class IngestionError(RuntimeError):
    """Base class for failures at the source-data boundary."""


class MissingCredentialError(IngestionError):
    """Raised when a command needs an API credential that is not configured."""


class NetworkError(IngestionError):
    """Raised when a remote source cannot be reached."""


class RemoteServiceError(IngestionError):
    """Raised when a source accepts a request but rejects or cannot serve it."""

    def __init__(self, service: str, status: str, message: str) -> None:
        self.service = service
        self.status = status
        self.message = message
        super().__init__(f"{service} request failed ({status}): {message}")


class SourcePayloadError(IngestionError):
    """Raised when a response does not match the source's documented payload."""


class DocumentUnavailable(RemoteServiceError):
    """Raised for a DART filing that has no downloadable source document."""


class ImmutableArtifactConflict(IngestionError):
    """Raised if a supposedly immutable local artifact has been corrupted."""
