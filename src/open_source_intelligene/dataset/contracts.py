"""Versioned contracts for deterministic offline model-ready dataset builds."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import date, time
from enum import StrEnum
from typing import Mapping

from ..document import DocumentBlock
from ..pit import DocumentMarketExample


DATASET_BUILD_SPEC_SCHEMA_VERSION = 1
MODEL_READY_EXAMPLE_SCHEMA_VERSION = 1
DATASET_BUILD_RESULT_SCHEMA_VERSION = 1
REGULAR_SESSION_OPEN_POLICY_ID = "korean-equity-regular-open-0900-kst/v1"
FSC_AVAILABILITY_POLICY_ID = "next-complete-business-session-1300-kst/v1"
KST_TIMEZONE_NAME = "Asia/Seoul"
KST_UTC_OFFSET_MINUTES = 9 * 60
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_RECEIPT_NUMBER = re.compile(r"^[0-9]{14}$")


class DatasetContractError(ValueError):
    """The offline dataset contract or its locked inputs are inconsistent."""


def _require_sha256(value: str, *, field_name: str) -> None:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise DatasetContractError(f"{field_name} must be a full lowercase SHA-256")


def _canonical_json_bytes(value: object) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


@dataclass(frozen=True, slots=True)
class DatasetBuildSpecV1:
    """Fixed timing policy plus tunable context/target lengths for dataset v1."""

    lookback_sessions: int = 60
    horizons: tuple[int, ...] = (1, 3, 5)
    schema_version: int = field(
        default=DATASET_BUILD_SPEC_SCHEMA_VERSION,
        init=False,
    )
    session_open_time: time = field(default=time(9, 0), init=False)
    session_timezone_name: str = field(default=KST_TIMEZONE_NAME, init=False)
    session_utc_offset_minutes: int = field(default=KST_UTC_OFFSET_MINUTES, init=False)
    session_open_policy_id: str = field(
        default=REGULAR_SESSION_OPEN_POLICY_ID,
        init=False,
    )
    availability_release_time: time = field(default=time(13, 0), init=False)
    availability_policy_id: str = field(
        default=FSC_AVAILABILITY_POLICY_ID,
        init=False,
    )

    def __post_init__(self) -> None:
        if type(self.lookback_sessions) is not int or self.lookback_sessions <= 0:
            raise DatasetContractError("lookback_sessions must be a positive integer")
        if not isinstance(self.horizons, tuple):
            raise DatasetContractError("horizons must be an immutable tuple")
        if not self.horizons or any(
            type(horizon) is not int or horizon <= 0 for horizon in self.horizons
        ):
            raise DatasetContractError("horizons must contain positive integers")
        if tuple(sorted(set(self.horizons))) != self.horizons:
            raise DatasetContractError("horizons must be unique and sorted ascending")

    @property
    def spec_id(self) -> str:
        """Return the canonical SHA-256 of every dataset-building policy input."""

        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    def to_mapping(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "lookback_sessions": self.lookback_sessions,
            "horizons": list(self.horizons),
            "session_open_time": self.session_open_time.isoformat(),
            "session_timezone_name": self.session_timezone_name,
            "session_utc_offset_minutes": self.session_utc_offset_minutes,
            "session_open_policy_id": self.session_open_policy_id,
            "availability_release_time": self.availability_release_time.isoformat(),
            "availability_policy_id": self.availability_policy_id,
        }

    def canonical_bytes(self) -> bytes:
        return _canonical_json_bytes(self.to_mapping())

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> DatasetBuildSpecV1:
        """Restore only the exact fixed policy and tunable values of schema v1."""

        expected = {
            "schema_version",
            "lookback_sessions",
            "horizons",
            "session_open_time",
            "session_timezone_name",
            "session_utc_offset_minutes",
            "session_open_policy_id",
            "availability_release_time",
            "availability_policy_id",
        }
        if set(value) != expected:
            raise DatasetContractError("Dataset build spec fields differ from schema v1")
        if (
            type(value["schema_version"]) is not int
            or value["schema_version"] != DATASET_BUILD_SPEC_SCHEMA_VERSION
        ):
            raise DatasetContractError("Unsupported dataset build spec schema")
        if type(value["lookback_sessions"]) is not int:
            raise DatasetContractError("lookback_sessions must be an integer")
        horizons = value["horizons"]
        if not isinstance(horizons, list) or any(type(item) is not int for item in horizons):
            raise DatasetContractError("horizons must be an integer array")
        spec = cls(
            lookback_sessions=value["lookback_sessions"],
            horizons=tuple(horizons),
        )
        if dict(value) != spec.to_mapping():
            raise DatasetContractError("Dataset build spec policy differs from schema v1")
        return spec


class ExclusionReason(StrEnum):
    """Stable, non-overlapping reasons for excluding one disclosure."""

    UNLISTED_DISCLOSURE = "unlisted_disclosure"
    MISSING_DOCUMENT = "missing_document"
    EMPTY_DOCUMENT_BLOCKS = "empty_document_blocks"
    ENTRY_SESSION_UNAVAILABLE = "entry_session_unavailable"
    INSUFFICIENT_CONTEXT = "insufficient_context"
    IDENTITY_UNRESOLVED = "identity_unresolved"
    IDENTITY_AMBIGUOUS = "identity_ambiguous"
    IDENTITY_CONTINUITY = "identity_continuity"
    CONTEXT_BAR_ERROR = "context_bar_error"
    LABEL_BAR_ERROR = "label_bar_error"
    ENTRY_OPEN_ERROR = "entry_open_error"


@dataclass(frozen=True, slots=True)
class ExclusionRecordV1:
    """One deterministic eligibility outcome; it never represents corruption."""

    rcept_no: str
    receipt_date: date
    reason: ExclusionReason
    source_lock_id: str
    build_spec_id: str

    def __post_init__(self) -> None:
        if not _RECEIPT_NUMBER.fullmatch(self.rcept_no):
            raise DatasetContractError("Exclusion receipt number must contain 14 digits")
        if not isinstance(self.receipt_date, date):
            raise DatasetContractError("Exclusion receipt_date must be a date")
        if not isinstance(self.reason, ExclusionReason):
            raise DatasetContractError("Exclusion reason must use the stable enum")
        _require_sha256(self.source_lock_id, field_name="source_lock_id")
        _require_sha256(self.build_spec_id, field_name="build_spec_id")

    @property
    def exclusion_id(self) -> str:
        return hashlib.sha256(
            _canonical_json_bytes(
                {
                    "rcept_no": self.rcept_no,
                    "receipt_date": self.receipt_date.isoformat(),
                    "reason": self.reason.value,
                    "source_lock_id": self.source_lock_id,
                    "build_spec_id": self.build_spec_id,
                }
            )
        ).hexdigest()


@dataclass(frozen=True, slots=True)
class ModelReadyExampleV1:
    """One retained document/market example with exact build provenance."""

    observation_id: str
    source_lock_id: str
    build_spec_id: str
    calendar_fingerprint: str
    document_blocks: tuple[DocumentBlock, ...]
    example: DocumentMarketExample
    schema_version: int = field(
        default=MODEL_READY_EXAMPLE_SCHEMA_VERSION,
        init=False,
    )

    def __post_init__(self) -> None:
        _require_sha256(self.observation_id, field_name="observation_id")
        _require_sha256(self.source_lock_id, field_name="source_lock_id")
        _require_sha256(self.build_spec_id, field_name="build_spec_id")
        _require_sha256(
            self.calendar_fingerprint,
            field_name="calendar_fingerprint",
        )
        if not self.document_blocks:
            raise DatasetContractError("A retained example requires document blocks")
        if self.example.observation.instrument_availability.calendar_fingerprint != (
            self.calendar_fingerprint
        ):
            raise DatasetContractError(
                "Example availability provenance differs from the build calendar"
            )

    @property
    def rcept_no(self) -> str:
        return self.example.disclosure.rcept_no

    @property
    def receipt_date(self) -> date:
        return self.example.disclosure.receipt_date


@dataclass(frozen=True, slots=True)
class DatasetBuildResult:
    """Deterministic retained/excluded partition for every locked disclosure."""

    source_lock_id: str
    build_spec: DatasetBuildSpecV1
    calendar_fingerprint: str
    examples: tuple[ModelReadyExampleV1, ...]
    exclusions: tuple[ExclusionRecordV1, ...]
    schema_version: int = field(
        default=DATASET_BUILD_RESULT_SCHEMA_VERSION,
        init=False,
    )

    def __post_init__(self) -> None:
        _require_sha256(self.source_lock_id, field_name="source_lock_id")
        _require_sha256(
            self.calendar_fingerprint,
            field_name="calendar_fingerprint",
        )
        if not isinstance(self.build_spec, DatasetBuildSpecV1):
            raise DatasetContractError("build_spec must be DatasetBuildSpecV1")
        expected_spec_id = self.build_spec.spec_id
        example_keys: list[tuple[date, str]] = []
        for example in self.examples:
            if example.source_lock_id != self.source_lock_id:
                raise DatasetContractError("Example source lock differs from build result")
            if example.build_spec_id != expected_spec_id:
                raise DatasetContractError("Example spec differs from build result")
            if example.calendar_fingerprint != self.calendar_fingerprint:
                raise DatasetContractError("Example calendar differs from build result")
            example_keys.append((example.receipt_date, example.rcept_no))
        exclusion_keys: list[tuple[date, str]] = []
        for exclusion in self.exclusions:
            if exclusion.source_lock_id != self.source_lock_id:
                raise DatasetContractError("Exclusion source lock differs from build result")
            if exclusion.build_spec_id != expected_spec_id:
                raise DatasetContractError("Exclusion spec differs from build result")
            exclusion_keys.append((exclusion.receipt_date, exclusion.rcept_no))
        outcomes = example_keys + exclusion_keys
        if len(set(outcomes)) != len(outcomes):
            raise DatasetContractError("A disclosure has more than one dataset outcome")
        if example_keys != sorted(example_keys) or exclusion_keys != sorted(exclusion_keys):
            raise DatasetContractError(
                "Retained and excluded outcomes must each be deterministically ordered"
            )

    @property
    def spec_id(self) -> str:
        return self.build_spec.spec_id

    @property
    def disclosure_count(self) -> int:
        return len(self.examples) + len(self.exclusions)

    @property
    def build_id(self) -> str:
        return hashlib.sha256(
            _canonical_json_bytes(
                {
                    "schema_version": self.schema_version,
                    "source_lock_id": self.source_lock_id,
                    "build_spec_id": self.spec_id,
                    "calendar_fingerprint": self.calendar_fingerprint,
                    "example_observation_ids": [
                        example.observation_id for example in self.examples
                    ],
                    "exclusion_ids": [
                        exclusion.exclusion_id for exclusion in self.exclusions
                    ],
                }
            )
        ).hexdigest()
