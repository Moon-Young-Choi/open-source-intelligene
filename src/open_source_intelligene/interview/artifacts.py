"""Immutable canonical artifacts for the encoder-independent IRVS-5 result."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .evaluation import InterviewEvaluationError, InterviewEvaluationResult


_RESULT_NAME = "irvs-5-evaluation.json"
_MANIFEST_NAME = "irvs-5-manifest.json"
_EXPECTED_FILES = {_RESULT_NAME, _MANIFEST_NAME}


def _canonical_json(value: object) -> bytes:
    try:
        text = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise InterviewEvaluationError("IRVS-5 manifest is not strict canonical JSON") from error
    return (text + "\n").encode("utf-8")


@dataclass(frozen=True, slots=True)
class PersistedInterviewEvaluation:
    result_id: str
    directory: Path
    result_sha256: str
    manifest_sha256: str


class InterviewEvaluationArtifactWriter:
    """Write exactly one immutable result and its deterministic manifest."""

    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root.expanduser().resolve()

    @staticmethod
    def _put_exact(path: Path, content: bytes) -> None:
        if path.exists():
            if not path.is_file() or path.is_symlink() or path.read_bytes() != content:
                raise InterviewEvaluationError(
                    f"Existing IRVS-5 artifact differs: {path.name}"
                )
            return
        with path.open("xb") as output:
            output.write(content)

    def write(self, result: InterviewEvaluationResult) -> PersistedInterviewEvaluation:
        result_bytes = result.canonical_bytes()
        result_sha256 = hashlib.sha256(result_bytes).hexdigest()
        output = {
            "byte_count": len(result_bytes),
            "name": _RESULT_NAME,
            "sha256": result_sha256,
        }
        manifest_bytes = _canonical_json(
            {
                "artifact_kind": "irvs-5-encoder-independent-evaluation",
                "checkpoint_sha256": result.checkpoint_sha256,
                "embedding_id": result.embedding_id,
                "model_run_id": result.model_run_id,
                "one_test_stage_marker": result.one_test_stage_marker,
                "outputs": [output],
                "plan_id": result.plan_id,
                "result_id": result.result_id,
                "schema_version": 1,
                "test_support_digest": result.test.support_digest,
                "train_support_digest": result.baselines.train_support_digest,
                "validation_support_digest": result.validation.support_digest,
            }
        )
        directory = self.output_root / f"irvs-5-{result.result_id[:20]}"
        directory.mkdir(parents=True, exist_ok=True)
        if directory.is_symlink():
            raise InterviewEvaluationError("IRVS-5 artifact directory cannot be a symlink")
        unexpected = {path.name for path in directory.iterdir()} - _EXPECTED_FILES
        if unexpected:
            raise InterviewEvaluationError(
                f"Unexpected files in immutable IRVS-5 directory: {sorted(unexpected)}"
            )
        self._put_exact(directory / _RESULT_NAME, result_bytes)
        self._put_exact(directory / _MANIFEST_NAME, manifest_bytes)
        if {path.name for path in directory.iterdir()} != _EXPECTED_FILES:
            raise InterviewEvaluationError("IRVS-5 artifact output set is incomplete")
        return PersistedInterviewEvaluation(
            result_id=result.result_id,
            directory=directory,
            result_sha256=result_sha256,
            manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        )
