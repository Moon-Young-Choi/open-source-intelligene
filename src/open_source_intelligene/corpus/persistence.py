"""Immutable deterministic corpus preregistration artifacts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .contracts import CorpusPlanV1, CorpusPlanningError


_EXPECTED = {
    "corpus-plan.json",
    "dart-query-plan.jsonl",
    "fsc-date-plan.jsonl",
    "plan-manifest.json",
}


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
    ).encode("utf-8")


@dataclass(frozen=True, slots=True)
class PersistedCorpusPlan:
    plan_id: str
    directory: Path
    manifest_sha256: str


class CorpusPlanWriter:
    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root.expanduser().resolve()

    @staticmethod
    def _put_exact(path: Path, content: bytes) -> None:
        if path.exists():
            if not path.is_file() or path.is_symlink() or path.read_bytes() != content:
                raise CorpusPlanningError(f"Existing corpus plan differs: {path.name}")
            return
        path.write_bytes(content)

    def write(self, plan: CorpusPlanV1) -> PersistedCorpusPlan:
        query_bytes = b"".join(
            _canonical_json(
                {
                    "query_id": query.query_id,
                    "start_date": query.start_date.isoformat(),
                    "end_date": query.end_date.isoformat(),
                    "corporate_class": query.corporate_class,
                    "last_reprt_at": "N",
                    "page_count": 100,
                }
            )
            for query in plan.dart_queries()
        )
        fsc_bytes = b"".join(
            _canonical_json(
                {
                    "date_id": item.date_id,
                    "observed_on": item.observed_on.isoformat(),
                    "markets": list(plan.fsc_markets),
                }
            )
            for item in plan.fsc_dates()
        )
        payloads = {
            "corpus-plan.json": plan.canonical_bytes(),
            "dart-query-plan.jsonl": query_bytes,
            "fsc-date-plan.jsonl": fsc_bytes,
        }
        outputs = [
            {
                "name": name,
                "sha256": hashlib.sha256(content).hexdigest(),
                "byte_count": len(content),
            }
            for name, content in sorted(payloads.items())
        ]
        manifest = _canonical_json(
            {
                "schema_version": 1,
                "plan_id": plan.plan_id,
                "dart_query_count": len(plan.dart_queries()),
                "fsc_weekday_count": len(plan.fsc_dates()),
                "outputs": outputs,
            }
        )
        directory = self.output_root / f"plan-{plan.plan_id[:20]}"
        directory.mkdir(parents=True, exist_ok=True)
        unexpected = {path.name for path in directory.iterdir()} - _EXPECTED
        if unexpected:
            raise CorpusPlanningError(
                f"Unexpected files in immutable corpus plan: {sorted(unexpected)}"
            )
        for name, content in payloads.items():
            self._put_exact(directory / name, content)
        self._put_exact(directory / "plan-manifest.json", manifest)
        if {path.name for path in directory.iterdir()} != _EXPECTED:
            raise CorpusPlanningError("Corpus plan output set is incomplete")
        return PersistedCorpusPlan(
            plan_id=plan.plan_id,
            directory=directory,
            manifest_sha256=hashlib.sha256(manifest).hexdigest(),
        )
