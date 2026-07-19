"""Shared canonical serialization for deterministic dataset artifacts."""

from __future__ import annotations

import json
from dataclasses import fields, is_dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import Mapping

from .contracts import DatasetContractError


def canonical_json_bytes(value: object) -> bytes:
    """Encode one JSON value exactly as the dataset writer contract requires."""

    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def canonical_json_lines(values: tuple[object, ...]) -> bytes:
    """Encode canonical newline-terminated JSON object rows."""

    return b"".join(canonical_json_bytes(value) for value in values)


def dataset_json_value(value: object) -> object:
    """Convert dataset dataclasses and exact scalars into JSON primitives."""

    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: dataset_json_value(getattr(value, item.name))
            for item in fields(value)
        }
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, Enum):
        return dataset_json_value(value.value)
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise DatasetContractError("Dataset JSON mappings require string keys")
        return {key: dataset_json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [dataset_json_value(item) for item in value]
    if value is None or isinstance(value, (str, int, bool)):
        return value
    raise DatasetContractError(
        f"Unsupported deterministic dataset value: {type(value)!r}"
    )
