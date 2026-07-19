"""Regenerate or verify the checked-in executable-code content lock."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from open_source_intelligene.models import build_model_code_lock


def _render(repository_root: Path) -> str:
    lock = build_model_code_lock(repository_root)
    payload = {
        "schema_version": "1.0",
        "scope": "all package Python plus dependency and runtime-configuration inputs",
        "tree_sha256": lock.tree_sha256,
        **lock.to_mapping(),
    }
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail if the checked-in lock differs instead of rewriting it",
    )
    args = parser.parse_args()

    repository_root = Path(__file__).resolve().parents[1]
    output_path = repository_root / "configs" / "executable-code-lock.json"
    rendered = _render(repository_root)
    if args.check:
        if not output_path.is_file() or output_path.read_text(encoding="utf-8") != rendered:
            raise SystemExit("Executable code lock is missing or stale.")
        print("Executable code lock is current.")
        return 0

    output_path.write_text(rendered, encoding="utf-8", newline="\n")
    print(f"Updated {output_path.relative_to(repository_root).as_posix()}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
