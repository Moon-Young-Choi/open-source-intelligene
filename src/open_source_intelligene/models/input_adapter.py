"""Prepare locked dataset examples without adding hand-engineered features."""

from __future__ import annotations

from ..dataset import ModelReadyExampleV1
from ..ingestion.models import MarketBar
from .contracts import (
    DocumentBlockModelInput,
    DocumentModelInput,
    MarketModelInput,
    MarketSessionModelInput,
    ModelInputProvenance,
    PreparedModelExample,
)


def _market_session(bar: MarketBar) -> MarketSessionModelInput:
    values = (
        bar.open_price,
        bar.high_price,
        bar.low_price,
        bar.close_price,
        bar.volume,
        bar.turnover_krw,
        bar.market_cap_krw,
        bar.listed_shares,
    )
    return MarketSessionModelInput(
        values=values,
        observed_mask=tuple(value is not None for value in values),
    )


class ModelInputAdapter:
    """Separate document/market features from labels and audit-only provenance."""

    def prepare(self, source: ModelReadyExampleV1) -> PreparedModelExample:
        document = DocumentModelInput(
            blocks=tuple(
                DocumentBlockModelInput(
                    source_entry=block.source_entry,
                    entry_index=block.entry_index,
                    block_index=block.block_index,
                    kind=block.kind,
                    text=block.text,
                    dom_path=block.dom_path,
                    path_namespace=block.path_namespace,
                    table_id=block.table_id,
                    parent_table_id=block.parent_table_id,
                    row_index=block.row_index,
                    column_index=block.column_index,
                    rowspan=block.rowspan,
                    colspan=block.colspan,
                    cell_tag=block.cell_tag,
                )
                for block in source.document_blocks
            )
        )
        observation = source.example.observation
        market = MarketModelInput(
            sessions=tuple(_market_session(bar) for bar in observation.market_context)
        )
        document_ref = source.example.document
        provenance = ModelInputProvenance(
            observation_id=source.observation_id,
            source_lock_id=source.source_lock_id,
            build_spec_id=source.build_spec_id,
            calendar_fingerprint=source.calendar_fingerprint,
            rcept_no=source.rcept_no,
            archive_sha256=document_ref.archive_sha256,
            entries_artifact_sha256=document_ref.entries_artifact_sha256,
            blocks_artifact_sha256=document_ref.blocks_artifact_sha256,
            context_dates=tuple(
                bar.trade_date.isoformat() for bar in observation.market_context
            ),
            context_available_at=tuple(
                stamp.available_at.isoformat()
                for stamp in observation.market_context_availability
            ),
            entry_at=observation.first_execution_at.isoformat(),
        )
        return PreparedModelExample(
            document=document,
            market=market,
            label=source.example.label,
            provenance=provenance,
        )
