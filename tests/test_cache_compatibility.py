from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from open_source_intelligene.models.cache_compatibility import (
    ENCODER_CACHE_CODE_PATHS,
    build_encoder_cache_code_lock,
    read_embedding_cache_compatibility,
    verify_embedding_cache_compatibility,
)
from open_source_intelligene.models.contracts import ModelContractError
from open_source_intelligene.models.embedding_cache import FrozenEmbeddingCacheReader
from open_source_intelligene.project_paths import repository_root


RECEIPT_PATH = (
    repository_root() / "configs" / "interview-embedding-cache-compatibility.json"
)
CACHE_PATH = (
    repository_root()
    / "artifacts"
    / "interview-a6d200"
    / "embedding-cache-enc-7b1f2c72"
    / "ec-b0a6f82cb4fb"
)


def test_encoder_code_lock_excludes_decoder_changes_but_detects_encoder_changes(
    tmp_path: Path,
) -> None:
    source_root = repository_root()
    for relative_path in ENCODER_CACHE_CODE_PATHS:
        source = source_root / relative_path
        target = tmp_path / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())

    original = build_encoder_cache_code_lock(tmp_path)
    decoder = tmp_path / "src/open_source_intelligene/models/torch_components.py"
    decoder.write_text("# decoder-only change\n", encoding="utf-8")
    assert build_encoder_cache_code_lock(tmp_path) == original

    encoder_input = tmp_path / ENCODER_CACHE_CODE_PATHS[-1]
    encoder_input.write_bytes(encoder_input.read_bytes() + b"\n")
    assert build_encoder_cache_code_lock(tmp_path) != original


def test_checked_in_cache_compatibility_receipt_is_canonical() -> None:
    receipt = read_embedding_cache_compatibility(RECEIPT_PATH)

    assert receipt.compatibility_id == (
        "0d1e3047525471a67d98f87aa886beae8bd957d0e754c9c0c36aff407a2a9227"
    )
    assert receipt.cache_id == (
        "c4cadb1f125d7cdc1361d084a0188eaafa88f955e8fd641b2f944ed8d8b9cd6d"
    )
    assert receipt.observation_count == 36
    assert receipt.canonical_bytes() == RECEIPT_PATH.read_bytes()


@pytest.mark.skipif(not CACHE_PATH.is_dir(), reason="official ignored embedding cache absent")
def test_official_cache_passes_receipt_and_tamper_checks() -> None:
    receipt = read_embedding_cache_compatibility(RECEIPT_PATH)
    artifact = FrozenEmbeddingCacheReader(CACHE_PATH).read()
    current_lock = build_encoder_cache_code_lock(repository_root())

    assert (
        verify_embedding_cache_compatibility(
            receipt,
            artifact,
            current_encoder_code_lock=current_lock,
        )
        == receipt.compatibility_id
    )
    with pytest.raises(ModelContractError, match="manifest differs"):
        verify_embedding_cache_compatibility(
            replace(receipt, cache_manifest_sha256="0" * 64),
            artifact,
            current_encoder_code_lock=current_lock,
        )
    with pytest.raises(ModelContractError, match="code boundary differs"):
        verify_embedding_cache_compatibility(
            receipt,
            artifact,
            current_encoder_code_lock=replace(
                current_lock,
                files=(
                    replace(current_lock.files[0], sha256="0" * 64),
                    *current_lock.files[1:],
                ),
            ),
        )
