"""Exact content lock for repository executable code and runtime configuration."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .contracts import ModelContractError


MODEL_CODE_ROOTS = (
    "src/open_source_intelligene",
)
MODEL_CONFIG_PATHS = (
    "pyproject.toml",
    "requirements.lock",
    "requirements.lock.meta.json",
    "configs/base.yaml",
    "configs/external-repositories.lock.json",
    "configs/interview-research-slice.json",
    "configs/interview-ibm-patchtst-amendment.json",
    "configs/interview-embedding-cache-compatibility.json",
    "configs/interview-xpu-embedding.json",
)


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
    ).encode("utf-8")


@dataclass(frozen=True, slots=True)
class ModelCodeFile:
    relative_path: str
    sha256: str
    byte_count: int


@dataclass(frozen=True, slots=True)
class ModelCodeLock:
    files: tuple[ModelCodeFile, ...]

    def __post_init__(self) -> None:
        paths = [file.relative_path for file in self.files]
        if not paths or paths != sorted(set(paths)):
            raise ModelContractError("Model code lock paths must be non-empty, sorted, unique")
        if any(file.byte_count < 0 or len(file.sha256) != 64 for file in self.files):
            raise ModelContractError("Model code lock file metadata is invalid")

    def to_mapping(self) -> dict[str, object]:
        return {
            "files": [
                {
                    "relative_path": file.relative_path,
                    "sha256": file.sha256,
                    "byte_count": file.byte_count,
                }
                for file in self.files
            ]
        }

    @property
    def tree_sha256(self) -> str:
        return hashlib.sha256(_canonical_json(self.to_mapping())).hexdigest()


def build_model_code_lock(repository_root: Path) -> ModelCodeLock:
    """Hash all package Python plus dependency and runtime-configuration inputs."""

    root = repository_root.resolve(strict=True)
    paths: list[Path] = []
    for relative_root in MODEL_CODE_ROOTS:
        directory = (root / relative_root).resolve(strict=True)
        if root not in directory.parents:
            raise ModelContractError("Model code directory escaped the repository")
        paths.extend(path for path in directory.rglob("*.py") if path.is_file())
    for relative_path in MODEL_CONFIG_PATHS:
        path = (root / relative_path).resolve(strict=True)
        if root not in path.parents or not path.is_file():
            raise ModelContractError("Model configuration path is invalid")
        paths.append(path)
    records = []
    for path in sorted(set(paths), key=lambda value: value.relative_to(root).as_posix()):
        content = path.read_bytes()
        records.append(
            ModelCodeFile(
                relative_path=path.relative_to(root).as_posix(),
                sha256=hashlib.sha256(content).hexdigest(),
                byte_count=len(content),
            )
        )
    return ModelCodeLock(files=tuple(records))
