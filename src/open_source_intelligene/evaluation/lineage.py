"""Exact DART viewer evidence for correction-family isolation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Mapping, NoReturn

from ..artifacts import (
    ArtifactRef,
    PersistedArtifactReader,
    artifact_ref_from_mapping,
    artifact_ref_to_mapping,
)
from ..ingestion.dart_lineage import (
    DART_CORRECTION_FAMILY_ROW_SCHEMA_VERSION,
    parse_correction_family_html,
)
from ..ingestion.models import DisclosureRecord
from .splits import (
    CorrectionFamilyAssignment,
    CorrectionFamilyRegistry,
    EvaluationContractError,
)


CORRECTION_LINEAGE_LOCK_SCHEMA_VERSION = 1
CORRECTION_LINEAGE_POLICY_ID = "official-dart-family-select-plus-corpus-singletons/v1"


@dataclass(frozen=True, slots=True)
class CorrectionFamilyEvidence:
    requested_rcept_no: str
    family_receipts: tuple[str, ...]
    raw: ArtifactRef
    normalized: ArtifactRef

    def __post_init__(self) -> None:
        if len(self.requested_rcept_no) != 14 or not self.requested_rcept_no.isdigit():
            raise EvaluationContractError("Lineage request receipt number is invalid")
        if self.family_receipts != tuple(sorted(set(self.family_receipts))):
            raise EvaluationContractError("Lineage family receipts must be sorted and unique")
        if self.requested_rcept_no not in self.family_receipts:
            raise EvaluationContractError("Lineage family omits its requested receipt")
        if (self.raw.zone, self.raw.provider, self.raw.collection) != (
            "raw",
            "dart",
            "correction_families",
        ):
            raise EvaluationContractError("Lineage raw artifact contract differs")
        if (
            self.normalized.zone,
            self.normalized.provider,
            self.normalized.collection,
        ) != ("bronze", "dart", "correction_families"):
            raise EvaluationContractError("Lineage normalized artifact contract differs")
        if self.raw.identity != self.normalized.identity:
            raise EvaluationContractError("Lineage raw/normalized identities differ")
        if self.requested_rcept_no not in self.raw.identity:
            raise EvaluationContractError("Lineage artifact identity omits requested receipt")


@dataclass(frozen=True, slots=True)
class CorrectionLineageLockV1:
    corpus_source_lock_id: str
    evidence: tuple[CorrectionFamilyEvidence, ...]
    schema_version: int = field(default=CORRECTION_LINEAGE_LOCK_SCHEMA_VERSION, init=False)

    def __post_init__(self) -> None:
        _sha256(self.corpus_source_lock_id, "corpus source lock ID")
        evidence = tuple(sorted(self.evidence, key=lambda item: item.requested_rcept_no))
        requested = [item.requested_rcept_no for item in evidence]
        if len(set(requested)) != len(requested):
            raise EvaluationContractError("Lineage lock repeats a requested receipt")
        for index, left in enumerate(evidence):
            left_family = set(left.family_receipts)
            for right in evidence[index + 1 :]:
                right_family = set(right.family_receipts)
                if left_family & right_family and left_family != right_family:
                    raise EvaluationContractError(
                        "Overlapping DART family snapshots disagree on membership"
                    )
        object.__setattr__(self, "evidence", evidence)

    @property
    def lock_id(self) -> str:
        return hashlib.sha256(self.canonical_bytes(include_lock_id=False)).hexdigest()

    def to_mapping(self, *, include_lock_id: bool = True) -> dict[str, object]:
        value: dict[str, object] = {
            "schema_version": self.schema_version,
            "corpus_source_lock_id": self.corpus_source_lock_id,
            "derivation_policy_id": CORRECTION_LINEAGE_POLICY_ID,
            "evidence": [
                {
                    "requested_rcept_no": item.requested_rcept_no,
                    "family_receipts": list(item.family_receipts),
                    "raw": artifact_ref_to_mapping(item.raw),
                    "normalized": artifact_ref_to_mapping(item.normalized),
                }
                for item in self.evidence
            ],
        }
        if include_lock_id:
            value["lock_id"] = self.lock_id
        return value

    def canonical_bytes(self, *, include_lock_id: bool = True) -> bytes:
        return _canonical_json(self.to_mapping(include_lock_id=include_lock_id))

    @classmethod
    def from_bytes(cls, content: bytes) -> CorrectionLineageLockV1:
        try:
            value = json.loads(
                content.decode("utf-8"),
                object_pairs_hook=_unique_object,
                parse_float=_reject_float,
                parse_constant=_reject_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise EvaluationContractError(
                "Correction lineage lock is not strict UTF-8 JSON"
            ) from error
        if not isinstance(value, Mapping):
            raise EvaluationContractError("Correction lineage lock must be an object")
        expected = {
            "schema_version",
            "corpus_source_lock_id",
            "derivation_policy_id",
            "evidence",
            "lock_id",
        }
        if set(value) != expected or value["schema_version"] != 1:
            raise EvaluationContractError("Correction lineage fields differ from schema v1")
        if value["derivation_policy_id"] != CORRECTION_LINEAGE_POLICY_ID:
            raise EvaluationContractError("Correction lineage policy differs")
        evidence_value = value["evidence"]
        if not isinstance(evidence_value, list):
            raise EvaluationContractError("Correction lineage evidence must be an array")
        evidence = []
        for item in evidence_value:
            if not isinstance(item, Mapping) or set(item) != {
                "requested_rcept_no",
                "family_receipts",
                "raw",
                "normalized",
            }:
                raise EvaluationContractError("Correction evidence fields differ")
            family_value = item["family_receipts"]
            if not isinstance(family_value, list) or not all(
                isinstance(receipt, str) for receipt in family_value
            ):
                raise EvaluationContractError("Correction family receipts must be strings")
            evidence.append(
                CorrectionFamilyEvidence(
                    requested_rcept_no=_string(item["requested_rcept_no"]),
                    family_receipts=tuple(family_value),
                    raw=artifact_ref_from_mapping(item["raw"]),
                    normalized=artifact_ref_from_mapping(item["normalized"]),
                )
            )
        lock = cls(
            corpus_source_lock_id=_string(value["corpus_source_lock_id"]),
            evidence=tuple(evidence),
        )
        if _string(value["lock_id"]) != lock.lock_id:
            raise EvaluationContractError("Correction lineage lock ID does not match")
        return lock


@dataclass(frozen=True, slots=True)
class LoadedCorrectionLineage:
    source_lock: CorrectionLineageLockV1
    registry: CorrectionFamilyRegistry


class CorrectionLineageLoader:
    def __init__(self, reader: PersistedArtifactReader) -> None:
        self._reader = reader

    def load(
        self,
        source_lock: CorrectionLineageLockV1,
        *,
        corpus_source_lock_id: str,
        disclosures: tuple[DisclosureRecord, ...],
    ) -> LoadedCorrectionLineage:
        if source_lock.corpus_source_lock_id != corpus_source_lock_id:
            raise EvaluationContractError("Lineage lock belongs to another corpus source lock")
        receipts = [item.rcept_no for item in disclosures]
        if len(set(receipts)) != len(receipts):
            raise EvaluationContractError("Corpus disclosures repeat a receipt")
        marked = {
            item.rcept_no for item in disclosures if item.has_correction_marker
        }
        requested = {item.requested_rcept_no for item in source_lock.evidence}
        if requested != marked:
            raise EvaluationContractError(
                "Every and only correction-marked corpus receipt needs viewer evidence"
            )
        for evidence in source_lock.evidence:
            self._verify_evidence(evidence)
        assignments = []
        for rcept_no in sorted(receipts):
            families = {
                evidence.family_receipts
                for evidence in source_lock.evidence
                if rcept_no in evidence.family_receipts
            }
            if len(families) > 1:
                raise EvaluationContractError("Receipt belongs to conflicting DART families")
            family = next(iter(families), (rcept_no,))
            family_id = hashlib.sha256(
                _canonical_json({"official_dart_family_receipts": list(family)})
            ).hexdigest()
            assignments.append(CorrectionFamilyAssignment(rcept_no, family_id))
        registry = CorrectionFamilyRegistry(
            lineage_source_sha256=source_lock.lock_id,
            derivation_policy_id=CORRECTION_LINEAGE_POLICY_ID,
            assignments=tuple(assignments),
        )
        return LoadedCorrectionLineage(source_lock, registry)

    def _verify_evidence(self, evidence: CorrectionFamilyEvidence) -> None:
        raw = self._reader.resolve(evidence.raw)
        normalized = self._reader.resolve(evidence.normalized)
        for artifact in (raw, normalized):
            metadata = artifact.manifest.metadata
            expected = {
                "row_schema_version": DART_CORRECTION_FAMILY_ROW_SCHEMA_VERSION,
                "requested_rcept_no": evidence.requested_rcept_no,
                "raw_sha256": evidence.raw.artifact_sha256,
                "family_receipt_count": len(evidence.family_receipts),
                "derivation_policy_id": "official-dart-select-family-values/v1",
            }
            if any(metadata.get(key) != value for key, value in expected.items()):
                raise EvaluationContractError("Correction lineage manifest metadata differs")
            if metadata.get("query_parameters") != {
                "rcpNo": evidence.requested_rcept_no
            }:
                raise EvaluationContractError("Correction lineage query provenance differs")
        parsed = parse_correction_family_html(
            self._reader.read_bytes(raw), evidence.requested_rcept_no
        )
        if parsed != evidence.family_receipts:
            raise EvaluationContractError("Raw DART family selector differs from its lock")
        rows = self._reader.read_json_lines(normalized)
        expected_rows = tuple(
            {
                "row_schema_version": DART_CORRECTION_FAMILY_ROW_SCHEMA_VERSION,
                "requested_rcept_no": evidence.requested_rcept_no,
                "family_rcept_no": rcept_no,
            }
            for rcept_no in evidence.family_receipts
        )
        if rows != expected_rows:
            raise EvaluationContractError("Normalized DART family rows differ from raw evidence")


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
    ).encode("utf-8")


def _sha256(value: str, name: str) -> None:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise EvaluationContractError(f"Correction lineage {name} must be SHA-256")


def _string(value: object) -> str:
    if not isinstance(value, str):
        raise EvaluationContractError("Expected a correction-lineage JSON string")
    return value


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise EvaluationContractError(f"Duplicate correction-lineage key: {key}")
        result[key] = value
    return result


def _reject_float(value: str) -> NoReturn:
    raise EvaluationContractError(f"Correction-lineage floats are forbidden: {value}")


def _reject_constant(value: str) -> NoReturn:
    raise EvaluationContractError(f"Correction-lineage constants are forbidden: {value}")
