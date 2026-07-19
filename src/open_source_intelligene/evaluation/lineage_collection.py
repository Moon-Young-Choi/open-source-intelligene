"""Bounded returned-artifact-only collection of official DART family evidence."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..artifacts import (
    CorpusSourceLockV1,
    ExactSourceLock,
    LockedArtifactLoader,
    PersistedArtifactReader,
    SourceLockV1,
)
from ..ingestion.dart_lineage import DartCorrectionFamilyClient
from ..ingestion.pipeline import IngestionPipeline
from .lineage import (
    CorrectionFamilyEvidence,
    CorrectionLineageLoader,
    CorrectionLineageLockV1,
)
from .splits import CorrectionFamilyRegistry, EvaluationContractError


ProgressCallback = Callable[[dict[str, object]], None]


@dataclass(frozen=True, slots=True)
class LineageCollectionResult:
    source_lock: CorrectionLineageLockV1
    registry: CorrectionFamilyRegistry
    summary: dict[str, object]
    external_requests_this_run: int


class CorrectionLineageCollector:
    def __init__(
        self,
        *,
        client: DartCorrectionFamilyClient,
        pipeline: IngestionPipeline,
        reader: PersistedArtifactReader,
        progress: ProgressCallback | None = None,
    ) -> None:
        self._client = client
        self._pipeline = pipeline
        self._reader = reader
        self._source_loader = LockedArtifactLoader(reader)
        self._lineage_loader = CorrectionLineageLoader(reader)
        self._progress = progress or (lambda _event: None)

    def collect(
        self,
        corpus_source_lock: ExactSourceLock,
        *,
        retained_rcept_nos: tuple[str, ...],
        maximum_requests: int,
        maximum_raw_bytes: int,
        existing_lock: CorrectionLineageLockV1 | None = None,
    ) -> LineageCollectionResult:
        if maximum_requests < 0 or maximum_raw_bytes <= 0:
            raise EvaluationContractError("Lineage collection budgets are invalid")
        _validate_retained_scope(retained_rcept_nos)
        document_receipts = {
            document.rcept_no for document in corpus_source_lock.dart_documents
        }
        if not set(retained_rcept_nos) <= document_receipts:
            raise EvaluationContractError(
                "Retained lineage scope includes a receipt without a successful document"
            )
        if isinstance(corpus_source_lock, SourceLockV1):
            bundle = self._source_loader.load(corpus_source_lock)
        elif isinstance(corpus_source_lock, CorpusSourceLockV1):
            bundle = self._source_loader.load_corpus(corpus_source_lock)
        else:  # pragma: no cover - ExactSourceLock is closed at type/runtime boundaries
            raise EvaluationContractError("Lineage collection needs an exact source lock")
        disclosures_by_receipt = {
            disclosure.rcept_no: disclosure for disclosure in bundle.disclosures
        }
        if len(disclosures_by_receipt) != len(bundle.disclosures):
            raise EvaluationContractError("Locked DART index repeats a receipt")
        if not set(retained_rcept_nos) <= set(disclosures_by_receipt):
            raise EvaluationContractError(
                "Retained lineage scope is absent from the exact locked DART index"
            )
        disclosures = tuple(
            disclosures_by_receipt[rcept_no] for rcept_no in retained_rcept_nos
        )
        marked = tuple(
            sorted(
                item.rcept_no for item in disclosures if item.has_correction_marker
            )
        )
        if len(marked) > maximum_requests:
            raise EvaluationContractError(
                "Marked receipt count exceeds the preregistered lineage request budget"
            )
        if existing_lock is not None:
            loaded = self._lineage_loader.load(
                existing_lock,
                corpus_source_lock_id=corpus_source_lock.lock_id,
                disclosures=disclosures,
            )
            admitted_raw_bytes = sum(
                self._reader.resolve(item.raw).manifest.byte_count
                for item in existing_lock.evidence
            )
            if admitted_raw_bytes > maximum_raw_bytes:
                raise EvaluationContractError(
                    "Existing lineage raw evidence exceeds the admitted-byte budget"
                )
            return self._result(
                existing_lock,
                loaded.registry,
                admitted_raw_bytes,
                external_requests_this_run=0,
            )

        request_count = 0
        raw_bytes = 0
        evidence = []
        for index, rcept_no in enumerate(marked, start=1):
            def reserve_request() -> None:
                nonlocal request_count
                if request_count + 1 > maximum_requests:
                    raise EvaluationContractError(
                        "Lineage request budget would be exceeded"
                    )
                request_count += 1

            snapshot = self._client.fetch_family(
                rcept_no,
                before_request=reserve_request,
            )
            if raw_bytes + len(snapshot.raw_response) > maximum_raw_bytes:
                raise EvaluationContractError(
                    "Lineage raw response would exceed its admitted-byte budget"
                )
            raw_bytes += len(snapshot.raw_response)
            persisted = self._pipeline.persist_correction_family(snapshot)
            if persisted.normalized is None:
                raise EvaluationContractError(
                    "Persisted correction family has no normalized companion"
                )
            evidence.append(
                CorrectionFamilyEvidence(
                    requested_rcept_no=rcept_no,
                    family_receipts=snapshot.family_receipts,
                    raw=self._reader.reference_from_manifest_path(
                        persisted.raw.manifest_path
                    ),
                    normalized=self._reader.reference_from_manifest_path(
                        persisted.normalized.manifest_path
                    ),
                )
            )
            self._progress(
                {
                    "stage": "correction_lineage",
                    "completed": index,
                    "total": len(marked),
                }
            )
        source_lock = CorrectionLineageLockV1(
            corpus_source_lock_id=corpus_source_lock.lock_id,
            evidence=tuple(evidence),
        )
        loaded = self._lineage_loader.load(
            source_lock,
            corpus_source_lock_id=corpus_source_lock.lock_id,
            disclosures=disclosures,
        )
        return self._result(
            source_lock,
            loaded.registry,
            raw_bytes,
            external_requests_this_run=request_count,
        )

    @staticmethod
    def _result(
        source_lock: CorrectionLineageLockV1,
        registry: CorrectionFamilyRegistry,
        raw_bytes: int,
        *,
        external_requests_this_run: int,
    ) -> LineageCollectionResult:
        summary: dict[str, object] = {
            "schema_version": 1,
            "corpus_source_lock_id": source_lock.corpus_source_lock_id,
            "correction_lineage_lock_id": source_lock.lock_id,
            "registry_id": registry.registry_id,
            "assignment_count": len(registry.assignments),
            "viewer_evidence_count": len(source_lock.evidence),
            "external_request_count": len(source_lock.evidence),
            "admitted_raw_byte_count": raw_bytes,
        }
        return LineageCollectionResult(
            source_lock,
            registry,
            summary,
            external_requests_this_run,
        )


def _validate_retained_scope(retained_rcept_nos: tuple[str, ...]) -> None:
    if not isinstance(retained_rcept_nos, tuple) or not retained_rcept_nos:
        raise EvaluationContractError(
            "Lineage collection requires a non-empty retained receipt tuple"
        )
    if any(
        not isinstance(rcept_no, str)
        or len(rcept_no) != 14
        or not rcept_no.isdigit()
        for rcept_no in retained_rcept_nos
    ):
        raise EvaluationContractError("Retained lineage receipt number is invalid")
    if retained_rcept_nos != tuple(sorted(set(retained_rcept_nos))):
        raise EvaluationContractError(
            "Retained lineage receipts must be uniquely sorted"
        )
