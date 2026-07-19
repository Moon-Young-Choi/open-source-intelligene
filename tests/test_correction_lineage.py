from __future__ import annotations

from collections.abc import Mapping
from datetime import date

import pytest

from open_source_intelligene.artifacts import PersistedArtifactReader
from open_source_intelligene.evaluation import (
    CorrectionFamilyEvidence,
    CorrectionLineageLoader,
    CorrectionLineageLockV1,
    EvaluationContractError,
)
from open_source_intelligene.ingestion.dart_lineage import (
    DartCorrectionFamilyClient,
    parse_correction_family_html,
)
from open_source_intelligene.ingestion.errors import SourcePayloadError
from open_source_intelligene.ingestion.http import HttpResponse
from open_source_intelligene.ingestion.models import DisclosureRecord
from open_source_intelligene.ingestion.pipeline import IngestionPipeline
from open_source_intelligene.ingestion.storage import SnapshotStore


ORIGINAL = "20240102000001"
CORRECTION = "20240102000002"


def _html(*, include_selector: bool = True) -> bytes:
    selector = ""
    if include_selector:
        selector = f"""
        <select id="family" onchange="changeFamily(this.value)">
          <option value="null">choose</option>
          <option value="rcpNo={CORRECTION}">untrusted visible label A</option>
          <option value="rcpNo={ORIGINAL}">untrusted visible label B</option>
        </select>
        """
    return f"<html><body>{selector}</body></html>".encode()


class _Transport:
    def __init__(self, body: bytes) -> None:
        self.body = body
        self.calls: list[Mapping[str, str | int | None]] = []

    def get(self, url: str, *, params=None, headers=None, timeout_seconds=30.0):
        self.calls.append(dict(params or {}))
        return HttpResponse(url, 200, {}, self.body)


def _disclosure(rcept_no: str, *, correction: bool) -> DisclosureRecord:
    return DisclosureRecord(
        rcept_no=rcept_no,
        receipt_date=date(2024, 1, 2),
        corp_code="00146232",
        corp_name="ANONYMISED_ISSUER",
        stock_code="000001",
        report_name="[기재정정] filing" if correction else "filing",
        corporate_class="Y",
        filer_name="ANONYMISED_ISSUER",
        remarks="정" if correction else None,
    )


def test_lineage_parser_uses_family_values_not_visible_labels() -> None:
    assert parse_correction_family_html(_html(), CORRECTION) == (
        ORIGINAL,
        CORRECTION,
    )
    with pytest.raises(SourcePayloadError, match="selector"):
        parse_correction_family_html(_html(include_selector=False), CORRECTION)


def test_exact_lineage_artifacts_build_complete_registry(tmp_path) -> None:
    transport = _Transport(_html())
    snapshot = DartCorrectionFamilyClient(transport=transport).fetch_family(CORRECTION)
    persisted = IngestionPipeline(SnapshotStore(tmp_path)).persist_correction_family(
        snapshot
    )
    assert persisted.normalized is not None
    reader = PersistedArtifactReader(tmp_path)
    evidence = CorrectionFamilyEvidence(
        requested_rcept_no=CORRECTION,
        family_receipts=snapshot.family_receipts,
        raw=reader.reference_from_manifest_path(persisted.raw.manifest_path),
        normalized=reader.reference_from_manifest_path(persisted.normalized.manifest_path),
    )
    lock = CorrectionLineageLockV1("c" * 64, (evidence,))
    restored = CorrectionLineageLockV1.from_bytes(lock.canonical_bytes())
    loaded = CorrectionLineageLoader(reader).load(
        restored,
        corpus_source_lock_id="c" * 64,
        disclosures=(
            _disclosure(ORIGINAL, correction=False),
            _disclosure(CORRECTION, correction=True),
        ),
    )

    assert transport.calls == [{"rcpNo": CORRECTION}]
    assert loaded.registry.family_for(ORIGINAL) == loaded.registry.family_for(CORRECTION)
    assert loaded.registry.lineage_source_sha256 == lock.lock_id


def test_lineage_loader_requires_every_marked_receipt(tmp_path) -> None:
    lock = CorrectionLineageLockV1("d" * 64, ())
    with pytest.raises(EvaluationContractError, match="Every and only"):
        CorrectionLineageLoader(PersistedArtifactReader(tmp_path)).load(
            lock,
            corpus_source_lock_id="d" * 64,
            disclosures=(_disclosure(CORRECTION, correction=True),),
        )


def test_unmarked_unlinked_receipt_becomes_source_anchored_singleton(tmp_path) -> None:
    lock = CorrectionLineageLockV1("e" * 64, ())
    loaded = CorrectionLineageLoader(PersistedArtifactReader(tmp_path)).load(
        lock,
        corpus_source_lock_id="e" * 64,
        disclosures=(_disclosure(ORIGINAL, correction=False),),
    )
    assert loaded.registry.family_for(ORIGINAL)
