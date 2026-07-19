"""Safe aggregate quality evidence for a source-locked pilot build."""

from __future__ import annotations

from collections import Counter

from ..artifacts import LockedSourceBundle
from ..dataset import DatasetBuildResult


PILOT_QUALITY_REPORT_SCHEMA_VERSION = 1


def build_pilot_quality_report(
    bundle: LockedSourceBundle,
    result: DatasetBuildResult,
) -> dict[str, object]:
    """Return aggregate counts and invariant results without provider row values."""

    if bundle.source_lock.lock_id != result.source_lock_id:
        raise ValueError("Pilot quality report requires one exact source lock")
    disclosures = bundle.disclosures
    documents_by_receipt = {
        document.lock.rcept_no: document for document in bundle.documents
    }
    entry_statuses = Counter(
        entry.parse_status
        for document in bundle.documents
        for entry in document.entries
    )
    markup_kinds = Counter(
        entry.markup_kind
        for document in bundle.documents
        for entry in document.entries
    )
    block_kinds = Counter(
        block.kind.value
        for document in bundle.documents
        for block in document.blocks
    )
    xbrl_only_documents = sum(
        bool(document.entries)
        and all(entry.markup_kind == "xbrl" for entry in document.entries)
        for document in bundle.documents
    )

    examples = result.examples
    context_lengths = [
        len(example.example.observation.market_context) for example in examples
    ]
    label_lengths = [len(example.example.label.bars) for example in examples]
    ticker_change_examples = 0
    name_change_examples = 0
    listed_share_change_examples = 0
    document_traceable = True
    for model_example in examples:
        example = model_example.example
        identities = (
            *example.observation.market_context_instruments,
            *example.label.instruments,
        )
        ticker_change_examples += len({identity.ticker for identity in identities}) > 1
        name_change_examples += len({identity.name for identity in identities}) > 1
        listed_share_change_examples += (
            len({identity.listed_shares for identity in identities}) > 1
        )
        document = documents_by_receipt.get(model_example.rcept_no)
        document_traceable = document_traceable and document is not None and (
            example.document.archive_sha256 == document.lock.raw.artifact_sha256
            and example.document.entries_artifact_sha256
            == document.lock.entries.artifact_sha256
            and example.document.blocks_artifact_sha256
            == document.lock.blocks.artifact_sha256
        )

    context_before_receipt = all(
        bar.trade_date < model_example.receipt_date
        for model_example in examples
        for bar in model_example.example.observation.market_context
    )
    availability_before_entry = all(
        stamp.available_at < model_example.example.observation.first_execution_at
        for model_example in examples
        for stamp in model_example.example.observation.market_context_availability
    )
    context_label_disjoint = all(
        not (
            {
                bar.trade_date
                for bar in model_example.example.observation.market_context
            }
            & {bar.trade_date for bar in model_example.example.label.bars}
        )
        for model_example in examples
    )
    entry_after_receipt = all(
        model_example.example.observation.first_execution_at.date()
        > model_example.receipt_date
        for model_example in examples
    )
    one_isin_per_example = all(
        len(
            {
                identity.isin
                for identity in (
                    *model_example.example.observation.market_context_instruments,
                    *model_example.example.label.instruments,
                )
            }
        )
        == 1
        for model_example in examples
    )
    exclusion_counts = Counter(exclusion.reason.value for exclusion in result.exclusions)
    snapshots = bundle.fsc_snapshots
    fsc_dates = sorted({snapshot.lock.trade_date for snapshot in snapshots})
    open_dates = {
        snapshot.lock.trade_date
        for snapshot in snapshots
        if snapshot.lock.row_count > 0
    }
    closed_dates = {
        snapshot.lock.trade_date
        for snapshot in snapshots
        if snapshot.lock.row_count == 0
    }

    return {
        "schema_version": PILOT_QUALITY_REPORT_SCHEMA_VERSION,
        "source_lock_id": result.source_lock_id,
        "build_id": result.build_id,
        "build_spec_id": result.spec_id,
        "calendar_fingerprint": result.calendar_fingerprint,
        "source": {
            "pilot_start": bundle.source_lock.pilot_start.isoformat(),
            "pilot_end": bundle.source_lock.pilot_end.isoformat(),
            "disclosure_count": len(disclosures),
            "correction_marker_count": sum(
                disclosure.has_correction_marker for disclosure in disclosures
            ),
            "document_count": len(bundle.documents),
            "missing_document_count": len(disclosures) - len(bundle.documents),
            "document_entry_count": sum(
                len(document.entries) for document in bundle.documents
            ),
            "document_block_count": sum(
                len(document.blocks) for document in bundle.documents
            ),
            "document_parse_status_counts": dict(sorted(entry_statuses.items())),
            "document_markup_kind_counts": dict(sorted(markup_kinds.items())),
            "document_block_kind_counts": dict(sorted(block_kinds.items())),
            "xbrl_only_document_count": xbrl_only_documents,
            "fsc_coverage_start": fsc_dates[0].isoformat(),
            "fsc_coverage_end": fsc_dates[-1].isoformat(),
            "fsc_open_date_count": len(open_dates),
            "fsc_closed_date_count": len(closed_dates),
            "fsc_snapshot_count": len(snapshots),
        },
        "dataset": {
            "example_count": len(examples),
            "exclusion_count": len(result.exclusions),
            "exclusion_counts": dict(sorted(exclusion_counts.items())),
            "context_length_min": min(context_lengths) if context_lengths else None,
            "context_length_max": max(context_lengths) if context_lengths else None,
            "label_length_min": min(label_lengths) if label_lengths else None,
            "label_length_max": max(label_lengths) if label_lengths else None,
            "ticker_change_example_count": ticker_change_examples,
            "name_change_example_count": name_change_examples,
            "listed_share_change_example_count": listed_share_change_examples,
        },
        "gates": {
            "document_hash_traceable": document_traceable,
            "context_strictly_before_receipt": context_before_receipt,
            "availability_strictly_before_entry": availability_before_entry,
            "context_label_disjoint": context_label_disjoint,
            "entry_strictly_after_receipt": entry_after_receipt,
            "one_isin_per_example": one_isin_per_example,
        },
    }
