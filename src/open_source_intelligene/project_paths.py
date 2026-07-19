"""Fail-closed project-local path policy for sensitive IRVS artifacts."""

from __future__ import annotations

from pathlib import Path


class ProjectPathError(ValueError):
    """A provider-derived or model artifact path escaped its ignored root."""


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _require_within(path: Path, root: Path, *, label: str) -> Path:
    target = path.expanduser().resolve()
    boundary = root.resolve()
    if target != boundary and boundary not in target.parents:
        raise ProjectPathError(f"{label} must remain under {boundary.name}/")
    return target


def require_plan_path(path: Path) -> Path:
    target = _require_within(
        path,
        repository_root() / "configs",
        label="Plan path",
    )
    if target.name != "interview-research-slice.json":
        raise ProjectPathError("IRVS commands require the checked-in interview plan")
    return target


def require_encoder_amendment_path(path: Path) -> Path:
    target = _require_within(
        path,
        repository_root() / "configs",
        label="Encoder amendment path",
    )
    if target.name != "interview-ibm-patchtst-amendment.json":
        raise ProjectPathError("IRVS commands require the checked-in encoder amendment")
    return target


def require_cache_compatibility_path(path: Path) -> Path:
    target = _require_within(
        path,
        repository_root() / "configs",
        label="Cache compatibility path",
    )
    if target.name != "interview-embedding-cache-compatibility.json":
        raise ProjectPathError(
            "IRVS commands require the checked-in cache compatibility receipt"
        )
    return target


def require_xpu_experiment_config_path(path: Path) -> Path:
    target = _require_within(
        path,
        repository_root() / "configs",
        label="XPU experiment config path",
    )
    if target.name != "interview-xpu-embedding.json":
        raise ProjectPathError("XPU commands require the checked-in experiment config")
    return target


def require_data_root(path: Path) -> Path:
    target = path.expanduser().resolve()
    expected = (repository_root() / "data").resolve()
    if target != expected:
        raise ProjectPathError("Provider data root must be the project-local data/ root")
    return target


def require_data_path(path: Path, *, label: str = "Data path") -> Path:
    return _require_within(path, repository_root() / "data", label=label)


def require_processed_path(path: Path, *, label: str = "Processed path") -> Path:
    return _require_within(
        path,
        repository_root() / "data" / "processed",
        label=label,
    )


def require_artifact_path(path: Path, *, label: str = "Artifact path") -> Path:
    return _require_within(
        path,
        repository_root() / "artifacts",
        label=label,
    )


def require_xpu_artifact_path(path: Path, *, label: str = "XPU artifact path") -> Path:
    return _require_within(
        path,
        repository_root() / "artifacts" / "interview-xpu-a6d200",
        label=label,
    )


def require_env_path(path: Path) -> Path:
    target = path.expanduser().resolve()
    expected = (repository_root() / ".env").resolve()
    if target != expected:
        raise ProjectPathError("Credential file must be the project-local ignored .env")
    return target
