from __future__ import annotations

import pytest

from open_source_intelligene.project_paths import (
    ProjectPathError,
    repository_root,
    require_artifact_path,
    require_cache_compatibility_path,
    require_data_path,
    require_data_root,
    require_env_path,
    require_plan_path,
    require_processed_path,
)


def test_irvs_sensitive_paths_are_confined_to_ignored_project_roots() -> None:
    root = repository_root()
    forbidden = root / "docs" / "__irvs-forbidden__"
    assert require_plan_path(root / "configs" / "interview-research-slice.json").is_absolute()
    assert require_cache_compatibility_path(
        root / "configs" / "interview-embedding-cache-compatibility.json"
    ).is_absolute()
    assert require_data_root(root / "data") == (root / "data").resolve()
    assert require_data_path(root / "data" / "pilot" / "source-lock.json").is_absolute()
    assert require_processed_path(root / "data" / "processed" / "irvs").is_absolute()
    assert require_artifact_path(root / "artifacts" / "irvs" / "report.json").is_absolute()
    assert require_env_path(root / ".env") == (root / ".env").resolve()

    checks = (
        lambda: require_plan_path(forbidden / "plan.json"),
        lambda: require_cache_compatibility_path(forbidden / "receipt.json"),
        lambda: require_data_root(forbidden),
        lambda: require_data_path(forbidden / "raw.json"),
        lambda: require_processed_path(root / "data" / "raw" / "build"),
        lambda: require_artifact_path(root / "report.json"),
        lambda: require_env_path(forbidden / ".env"),
    )
    for check in checks:
        with pytest.raises(ProjectPathError):
            check()
