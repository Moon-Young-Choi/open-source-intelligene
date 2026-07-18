"""Explicit local configuration for source credentials and data locations."""

from __future__ import annotations

import os
from pathlib import Path

from ..paths import PROJECT_ROOT
from .errors import MissingCredentialError


def load_dotenv(path: Path | None = None) -> None:
    """Load a minimal local ``.env`` file without adding a runtime dependency.

    Existing process environment variables take precedence.  The file is a
    convenience for local research only and is ignored by Git.
    """

    env_path = (path or PROJECT_ROOT / ".env").expanduser()
    if not env_path.is_file():
        return
    for line_number, raw_line in enumerate(env_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line.removeprefix("export ").lstrip()
        if "=" not in line:
            raise ValueError(f"Invalid .env line {line_number}: expected KEY=VALUE")
        key, value = line.split("=", maxsplit=1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if not key:
            raise ValueError(f"Invalid .env line {line_number}: blank key")
        os.environ.setdefault(key, value)


def required_environment_value(name: str) -> str:
    """Read a credential without exposing it in an exception or log."""

    value = os.getenv(name, "").strip()
    if not value:
        raise MissingCredentialError(f"Set {name} in a local .env file or process environment")
    return value


def configured_data_root() -> Path:
    """Return the local, Git-ignored dataset root for raw and bronze artifacts."""

    configured = os.getenv("OPEN_SOURCE_INTELLIGENE_DATA_ROOT", "").strip()
    return Path(configured).expanduser() if configured else PROJECT_ROOT / "data"
