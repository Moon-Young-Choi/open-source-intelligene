from __future__ import annotations

import json
from pathlib import Path

from open_source_intelligene.models import build_model_code_lock


def test_checked_in_executable_code_lock_matches_repository() -> None:
    repository_root = Path(__file__).resolve().parents[1]
    persisted = json.loads(
        (repository_root / "configs" / "executable-code-lock.json").read_text(
            encoding="utf-8"
        )
    )
    current = build_model_code_lock(repository_root)

    assert persisted["schema_version"] == "1.0"
    assert persisted["scope"] == (
        "all package Python plus dependency and runtime-configuration inputs"
    )
    assert persisted["tree_sha256"] == current.tree_sha256
    assert persisted["files"] == current.to_mapping()["files"]
