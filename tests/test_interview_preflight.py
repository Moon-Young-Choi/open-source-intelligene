from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from open_source_intelligene.interview import InterviewPlanError
from open_source_intelligene.interview.preflight import (
    EmbeddingPreflightManifestV1,
    read_embedding_preflight,
    write_embedding_preflight,
)


def _manifest() -> EmbeddingPreflightManifestV1:
    return EmbeddingPreflightManifestV1(
        plan_id="1" * 64,
        corpus_source_lock_id="2" * 64,
        dataset_build_id="3" * 64,
        dataset_manifest_sha256="4" * 64,
        lineage_lock_id="5" * 64,
        correction_registry_id="6" * 64,
        fixed_split_id="7" * 64,
        executable_code_sha256="8" * 64,
        encoder_amendment_id="9" * 64,
        train_observation_ids=("a" * 64,),
        validation_observation_ids=("b" * 64,),
        test_observation_ids=("c" * 64,),
        fixed_split_exclusion_counts=(
            ("earlier_correction_family", 0),
            ("entry_outside_plan", 1),
            ("label_crosses_partition", 0),
        ),
    )


def test_embedding_preflight_round_trips_and_binds_support(tmp_path: Path) -> None:
    manifest = _manifest()
    path = tmp_path / "embedding-preflight.json"

    write_embedding_preflight(path, manifest)
    write_embedding_preflight(path, manifest)
    restored = read_embedding_preflight(path)

    assert restored == manifest
    assert len(restored.preflight_id) == 64
    assert len(restored.embedding_support_sha256) == 64
    assert restored.observation_ids == ("a" * 64, "b" * 64, "c" * 64)


def test_embedding_preflight_rejects_partition_overlap_and_drift(tmp_path: Path) -> None:
    manifest = _manifest()
    with pytest.raises(InterviewPlanError, match="repeats support"):
        replace(manifest, test_observation_ids=("a" * 64,))

    path = tmp_path / "embedding-preflight.json"
    write_embedding_preflight(path, manifest)
    changed = replace(manifest, executable_code_sha256="d" * 64)
    with pytest.raises(InterviewPlanError, match="differs"):
        write_embedding_preflight(path, changed)


def test_embedding_preflight_rejects_declared_id_tampering() -> None:
    value = _manifest().to_mapping()
    value["preflight_id"] = "f" * 64
    content = (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        + "\n"
    ).encode("utf-8")

    with pytest.raises(InterviewPlanError, match="ID differs"):
        EmbeddingPreflightManifestV1.from_bytes(content)
