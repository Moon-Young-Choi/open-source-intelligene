from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from open_source_intelligene.document import BlockKind
from open_source_intelligene.models import (
    DocumentBlockModelInput,
    DocumentChunkConfig,
    DocumentModelInput,
    ModelContractError,
    PretrainedWeightRevision,
    build_document_chunk_plan,
)
from open_source_intelligene.models.patchtst_adapter import _verify_fork
from open_source_intelligene.models.revisions import PATCHTST_REVISION


class FakeTokenizer:
    pad_token_id = 0

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return [index + 10 for index, _ in enumerate(text)]

    def num_special_tokens_to_add(self, *, pair: bool) -> int:
        assert not pair
        return 2

    def prepare_for_model(
        self,
        ids: list[int],
        *,
        add_special_tokens: bool,
        padding: bool,
        truncation: bool,
        return_attention_mask: bool,
        return_special_tokens_mask: bool,
    ) -> dict[str, list[int]]:
        assert add_special_tokens
        assert not padding
        assert not truncation
        assert return_attention_mask
        assert return_special_tokens_mask
        return {
            "input_ids": [1, *ids, 2],
            "attention_mask": [1] * (len(ids) + 2),
            "special_tokens_mask": [1, *([0] * len(ids)), 1],
        }


def _block(index: int, text: str) -> DocumentBlockModelInput:
    return DocumentBlockModelInput(
        source_entry="document.html",
        entry_index=0,
        block_index=index,
        kind=BlockKind.PARAGRAPH,
        text=text,
        dom_path=f"/html/body/p[{index + 1}]",
        path_namespace="html",
        table_id=None,
        parent_table_id=None,
        row_index=None,
        column_index=None,
        rowspan=None,
        colspan=None,
        cell_tag=None,
    )


def test_document_chunk_plan_keeps_every_token_and_block_mapping() -> None:
    tokenizer = FakeTokenizer()
    document = DocumentModelInput(blocks=(_block(0, "alpha"), _block(1, "beta")))

    plan = build_document_chunk_plan(
        document,
        tokenizer,
        DocumentChunkConfig(max_length=32),
    )

    assert len(plan.chunks) > 2
    assert len(plan.plan_sha256) == 64
    for block_position, block in enumerate(document.blocks):
        expected = len(tokenizer.encode(
            (
                f"[block kind={block.kind.value} entry={block.entry_index} "
                f"index={block.block_index} path={block.path_namespace}:{block.dom_path} "
                "table=- cell=-]\n"
                f"{block.text}"
            ),
            add_special_tokens=False,
        ))
        assert plan.block_token_counts[block_position] == expected
        observed = sum(
            position == block_position
            for chunk in plan.chunks
            for position in chunk.block_positions
        )
        assert observed == expected
    assert all(len(chunk.input_ids) <= 32 for chunk in plan.chunks)


def test_document_chunk_plan_fails_instead_of_truncating_at_compute_bound() -> None:
    document = DocumentModelInput(blocks=(_block(0, "long disclosure body"),))

    with pytest.raises(ModelContractError, match="exceeding max_chunks"):
        build_document_chunk_plan(
            document,
            FakeTokenizer(),
            DocumentChunkConfig(max_length=16, max_chunks=1),
        )


def test_pretrained_weight_revision_requires_immutable_hash() -> None:
    with pytest.raises(ModelContractError, match="immutable full Git hash"):
        PretrainedWeightRevision(model_id="monologg/kobigbird-bert-base", revision="main")

    revision = PretrainedWeightRevision(
        model_id="monologg/kobigbird-bert-base",
        revision="a" * 40,
    )
    assert revision.revision == "a" * 40


def test_patchtst_fork_guard_rejects_dirty_worktree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses = iter(
        (
            SimpleNamespace(stdout=f"{PATCHTST_REVISION.source_revision}\n"),
            SimpleNamespace(stdout="?? untracked-runtime.py\n"),
        )
    )
    monkeypatch.setattr(
        "open_source_intelligene.models.patchtst_adapter.subprocess.run",
        lambda *args, **kwargs: next(responses),
    )

    with pytest.raises(ModelContractError, match="worktree differs"):
        _verify_fork(tmp_path)
