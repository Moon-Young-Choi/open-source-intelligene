"""Stable local paths for the multi-repository workspace."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
FORKS_ROOT = WORKSPACE_ROOT / "forks"


def fork_path(name: str) -> Path:
    """Return an adjacent fork path without requiring it to be importable."""

    candidate = (FORKS_ROOT / name).resolve()
    if FORKS_ROOT.resolve() not in candidate.parents:
        raise ValueError(f"Fork path escapes workspace: {name!r}")
    return candidate
