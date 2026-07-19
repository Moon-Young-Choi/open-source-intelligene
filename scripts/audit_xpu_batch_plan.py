"""Print only aggregate, label-free task counts for the fixed XPU cache plan."""

from __future__ import annotations

import json
from argparse import Namespace
from math import ceil

from transformers import AutoTokenizer

from open_source_intelligene.interview.cli import _context
from open_source_intelligene.interview.runtime import embedding_inputs, kobigbird_config
from open_source_intelligene.interview.xpu_execution import read_xpu_embedding_experiment
from open_source_intelligene.models.document_chunks import (
    DocumentChunkConfig,
    build_document_chunk_plan,
)
from open_source_intelligene.project_paths import repository_root


def main() -> None:
    root = repository_root()
    args = Namespace(
        plan=root / "configs" / "interview-research-slice.json",
        encoder_amendment=root / "configs" / "interview-ibm-patchtst-amendment.json",
        data_root=root / "data",
        dataset_output_root=root / "data" / "processed" / "interview-a6d200",
        dataset_build_id=(
            "6e0270a38fad96d8fe8953d7ba6dcbcebf6529b1813e10676e36ea450fb2a077"
        ),
        dataset_manifest_sha256=(
            "54c48e727202392cefc3958d0a4707d627e61e415b091c38a3f10dffe3e221d0"
        ),
        lineage_lock=root / "artifacts" / "interview-a6d200" / "lineage-lock.json",
        lineage_lock_id=(
            "0b1f8014e537e9b0b8b90e2776f767ceab539eb495f148550ed49de1989fd1e6"
        ),
    )
    context = _context(args)
    inputs = embedding_inputs(context)
    config = kobigbird_config(context.plan, context.encoder_amendment)
    experiment = read_xpu_embedding_experiment(
        root / "configs" / "interview-xpu-embedding.json"
    )
    snapshot = (
        root
        / "artifacts"
        / "model-snapshots"
        / "kobigbird"
        / "8a37e13f8166f9c9ffbd32c4040ef0d919406b66"
    )
    tokenizer = AutoTokenizer.from_pretrained(
        str(snapshot),
        local_files_only=True,
        use_fast=False,
    )
    chunk_config = DocumentChunkConfig(config.chunk_length, config.max_chunks)
    chunk_counts = tuple(
        len(build_document_chunk_plan(item.document, tokenizer, chunk_config).chunks)
        for item in inputs
    )
    batch_size = experiment.kobigbird_chunk_batch_size
    result = {
        "batch_size": batch_size,
        "batch4_kobigbird_forward_calls": sum(
            ceil(chunk_count / batch_size) for chunk_count in chunk_counts
        ),
        "chunk_count_distribution": {
            str(value): chunk_counts.count(value) for value in sorted(set(chunk_counts))
        },
        "full_build_encoder_tasks": {
            "document_encode": len(inputs),
            "market_encode": len(inputs),
            "runtime_transfer": 1,
        },
        "maximum_chunks_per_observation": max(chunk_counts),
        "minimum_chunks_per_observation": min(chunk_counts),
        "observation_count": len(inputs),
        "post_build_determinism_tasks": {
            "document_encode": 3,
            "market_encode": 3,
        },
        "target_accessed": False,
        "total_chunks": sum(chunk_counts),
    }
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
