"""Strict, lossless restoration of one deterministic processed dataset build."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Mapping

from ..artifacts import (
    ArtifactContractError,
    CorpusSourceLockV1,
    ExactSourceLock,
    parse_exact_source_lock,
    parse_strict_json,
    parse_strict_json_lines,
)
from ..document import BlockKind, DocumentBlock, DocumentBundleRef
from ..ingestion.models import DisclosureRecord, InstrumentSnapshot, MarketBar
from ..pit import (
    AvailabilityStamp,
    DisclosureMarketObservation,
    DocumentMarketExample,
    ExecutionPathLabel,
)
from .contracts import (
    MODEL_READY_EXAMPLE_SCHEMA_VERSION,
    DatasetBuildResult,
    DatasetBuildSpecV1,
    DatasetContractError,
    ExclusionReason,
    ExclusionRecordV1,
    ModelReadyExampleV1,
)
from .persistence import (
    DATASET_OUTPUT_MANIFEST_SCHEMA_VERSION,
    DatasetOutputArtifact,
    DatasetOutputContractError,
)
from .serialization import (
    canonical_json_bytes,
    canonical_json_lines,
    dataset_json_value,
)


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_OUTPUT_NAMES = (
    "source-lock.json",
    "build-spec.json",
    "examples.jsonl",
    "exclusions.jsonl",
    "quality-summary.json",
)
_ALL_NAMES = frozenset((*_OUTPUT_NAMES, "build-manifest.json"))


@dataclass(frozen=True, slots=True)
class RestoredDatasetBuild:
    """One fully verified processed build restored to its typed contracts."""

    build_id: str
    manifest_sha256: str
    directory: Path
    source_lock: ExactSourceLock
    result: DatasetBuildResult
    quality_summary: Mapping[str, object]
    artifacts: tuple[DatasetOutputArtifact, ...]
    manifest: DatasetOutputArtifact


class DatasetArtifactReader:
    """Restore one explicitly identified build without scanning for a latest output."""

    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root.expanduser().resolve()

    def read(
        self,
        *,
        expected_build_id: str,
        expected_manifest_sha256: str,
    ) -> RestoredDatasetBuild:
        _sha256(expected_build_id, "expected_build_id")
        _sha256(expected_manifest_sha256, "expected_manifest_sha256")
        directory = self.output_root / f"build-{expected_build_id[:20]}"
        if not directory.is_dir() or directory.is_symlink():
            raise DatasetOutputContractError(
                "Exact dataset build directory is unavailable or not regular"
            )
        names = {item.name for item in directory.iterdir()}
        if names != _ALL_NAMES:
            raise DatasetOutputContractError(
                f"Dataset build directory has a non-canonical file set: {sorted(names)}"
            )

        manifest_path = directory / "build-manifest.json"
        manifest_bytes = _read_regular_file(manifest_path)
        actual_manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        if actual_manifest_sha256 != expected_manifest_sha256:
            raise DatasetOutputContractError(
                "Dataset build manifest differs from its expected SHA-256"
            )
        manifest_value = _parse_json(manifest_bytes, "dataset build manifest")
        manifest_mapping = _mapping(
            manifest_value,
            {
                "schema_version",
                "build_id",
                "source_lock_id",
                "build_spec_id",
                "calendar_fingerprint",
                "outputs",
            },
            "dataset build manifest",
        )
        if canonical_json_bytes(manifest_mapping) != manifest_bytes:
            raise DatasetOutputContractError("Dataset build manifest is not canonical JSON")
        if manifest_mapping["schema_version"] != DATASET_OUTPUT_MANIFEST_SCHEMA_VERSION:
            raise DatasetOutputContractError("Unsupported dataset output manifest schema")
        manifest_build_id = _string(manifest_mapping["build_id"], "build_id")
        if manifest_build_id != expected_build_id:
            raise DatasetOutputContractError("Dataset build ID differs from the expected ID")
        manifest_source_lock_id = _sha256_value(
            manifest_mapping["source_lock_id"], "source_lock_id"
        )
        manifest_spec_id = _sha256_value(
            manifest_mapping["build_spec_id"], "build_spec_id"
        )
        manifest_calendar = _sha256_value(
            manifest_mapping["calendar_fingerprint"], "calendar_fingerprint"
        )

        records = _list(manifest_mapping["outputs"], "outputs")
        if len(records) != len(_OUTPUT_NAMES):
            raise DatasetOutputContractError("Dataset manifest output count differs")
        artifacts: list[DatasetOutputArtifact] = []
        payloads: dict[str, bytes] = {}
        for index, expected_name in enumerate(_OUTPUT_NAMES):
            record_value = records[index]
            expected_fields = {"name", "sha256", "byte_count"}
            if expected_name in {"examples.jsonl", "exclusions.jsonl"}:
                expected_fields.add("row_count")
            record = _mapping(record_value, expected_fields, "dataset output record")
            name = _string(record["name"], "output name")
            if name != expected_name:
                raise DatasetOutputContractError("Dataset manifest output order differs")
            declared_sha256 = _sha256_value(record["sha256"], f"{name} sha256")
            declared_byte_count = _nonnegative_integer(
                record["byte_count"], f"{name} byte_count"
            )
            path = directory / name
            content = _read_regular_file(path)
            if len(content) != declared_byte_count:
                raise DatasetOutputContractError(f"Dataset output byte count differs: {name}")
            if hashlib.sha256(content).hexdigest() != declared_sha256:
                raise DatasetOutputContractError(f"Dataset output SHA-256 differs: {name}")
            row_count = None
            if "row_count" in record:
                row_count = _nonnegative_integer(record["row_count"], f"{name} row_count")
                if len(_parse_json_lines(content, name)) != row_count:
                    raise DatasetOutputContractError(
                        f"Dataset output JSONL row count differs: {name}"
                    )
            artifacts.append(
                DatasetOutputArtifact(
                    name=name,
                    path=path,
                    sha256=declared_sha256,
                    byte_count=declared_byte_count,
                    row_count=row_count,
                )
            )
            payloads[name] = content

        try:
            source_lock = parse_exact_source_lock(payloads["source-lock.json"])
            if source_lock.canonical_bytes() != payloads["source-lock.json"]:
                raise DatasetOutputContractError("Dataset source lock is not canonical")
            if source_lock.lock_id != manifest_source_lock_id:
                raise DatasetOutputContractError("Dataset source lock ID differs from manifest")

            spec_value = _parse_json(payloads["build-spec.json"], "dataset build spec")
            spec_mapping = _mapping(spec_value, None, "dataset build spec")
            build_spec = DatasetBuildSpecV1.from_mapping(spec_mapping)
            if canonical_json_bytes(build_spec.to_mapping()) != payloads["build-spec.json"]:
                raise DatasetOutputContractError("Dataset build spec is not canonical")
            if build_spec.spec_id != manifest_spec_id:
                raise DatasetOutputContractError("Dataset build spec ID differs from manifest")

            example_rows = _parse_json_lines(payloads["examples.jsonl"], "dataset examples")
            examples = tuple(_model_ready_example(row) for row in example_rows)
            exclusion_rows = _parse_json_lines(
                payloads["exclusions.jsonl"], "dataset exclusions"
            )
            exclusions = tuple(_exclusion(row) for row in exclusion_rows)
            result = DatasetBuildResult(
                source_lock_id=manifest_source_lock_id,
                build_spec=build_spec,
                calendar_fingerprint=manifest_calendar,
                examples=examples,
                exclusions=exclusions,
            )
            _validate_restored_examples(result, source_lock)
            if result.build_id != expected_build_id:
                raise DatasetOutputContractError(
                    "Restored dataset contents do not reproduce the build ID"
                )
            expected_examples = canonical_json_lines(
                tuple(dataset_json_value(item) for item in result.examples)
            )
            expected_exclusions = canonical_json_lines(
                tuple(dataset_json_value(item) for item in result.exclusions)
            )
            if expected_examples != payloads["examples.jsonl"]:
                raise DatasetOutputContractError("Dataset examples do not round-trip losslessly")
            if expected_exclusions != payloads["exclusions.jsonl"]:
                raise DatasetOutputContractError(
                    "Dataset exclusions do not round-trip losslessly"
                )

            quality_value = _parse_json(
                payloads["quality-summary.json"], "dataset quality summary"
            )
            quality_summary = _mapping(
                quality_value,
                {
                    "schema_version",
                    "build_id",
                    "source_lock_id",
                    "build_spec_id",
                    "calendar_fingerprint",
                    "disclosure_count",
                    "example_count",
                    "exclusion_count",
                    "exclusion_counts",
                },
                "dataset quality summary",
            )
            expected_quality = _quality_summary(result)
            if dict(quality_summary) != expected_quality:
                raise DatasetOutputContractError("Dataset quality summary differs from contents")
            if canonical_json_bytes(expected_quality) != payloads["quality-summary.json"]:
                raise DatasetOutputContractError("Dataset quality summary is not canonical")
        except DatasetOutputContractError:
            raise
        except (DatasetContractError, ValueError, TypeError) as error:
            raise DatasetOutputContractError(
                "Dataset output cannot be restored to its typed contract"
            ) from error

        manifest_artifact = DatasetOutputArtifact(
            name="build-manifest.json",
            path=manifest_path,
            sha256=actual_manifest_sha256,
            byte_count=len(manifest_bytes),
        )
        return RestoredDatasetBuild(
            build_id=result.build_id,
            manifest_sha256=actual_manifest_sha256,
            directory=directory,
            source_lock=source_lock,
            result=result,
            quality_summary=quality_summary,
            artifacts=tuple(artifacts),
            manifest=manifest_artifact,
        )


def _model_ready_example(row: Mapping[str, object]) -> ModelReadyExampleV1:
    value = _mapping(
        row,
        {
            "schema_version",
            "observation_id",
            "source_lock_id",
            "build_spec_id",
            "calendar_fingerprint",
            "document_blocks",
            "example",
        },
        "model-ready example",
    )
    if value["schema_version"] != MODEL_READY_EXAMPLE_SCHEMA_VERSION:
        raise DatasetOutputContractError("Unsupported model-ready example schema")
    blocks = tuple(
        _document_block(item)
        for item in _list(value["document_blocks"], "document_blocks")
    )
    return ModelReadyExampleV1(
        observation_id=_sha256_value(value["observation_id"], "observation_id"),
        source_lock_id=_sha256_value(value["source_lock_id"], "source_lock_id"),
        build_spec_id=_sha256_value(value["build_spec_id"], "build_spec_id"),
        calendar_fingerprint=_sha256_value(
            value["calendar_fingerprint"], "calendar_fingerprint"
        ),
        document_blocks=blocks,
        example=_document_market_example(value["example"]),
    )


def _exclusion(row: Mapping[str, object]) -> ExclusionRecordV1:
    value = _mapping(
        row,
        {"rcept_no", "receipt_date", "reason", "source_lock_id", "build_spec_id"},
        "dataset exclusion",
    )
    return ExclusionRecordV1(
        rcept_no=_string(value["rcept_no"], "rcept_no"),
        receipt_date=_date(value["receipt_date"], "receipt_date"),
        reason=ExclusionReason(_string(value["reason"], "reason")),
        source_lock_id=_sha256_value(value["source_lock_id"], "source_lock_id"),
        build_spec_id=_sha256_value(value["build_spec_id"], "build_spec_id"),
    )


def _document_market_example(value: object) -> DocumentMarketExample:
    mapping = _mapping(value, {"document", "observation", "label"}, "document-market example")
    return DocumentMarketExample(
        document=_document_ref(mapping["document"]),
        observation=_observation(mapping["observation"]),
        label=_label(mapping["label"]),
    )


def _document_ref(value: object) -> DocumentBundleRef:
    mapping = _mapping(
        value,
        {
            "rcept_no",
            "archive_sha256",
            "normalizer_version",
            "entries_artifact_sha256",
            "blocks_artifact_sha256",
        },
        "document reference",
    )
    rcept_no = _string(mapping["rcept_no"], "rcept_no")
    if len(rcept_no) != 14 or not rcept_no.isdigit():
        raise DatasetOutputContractError("Document reference receipt number is invalid")
    normalizer_version = _string(mapping["normalizer_version"], "normalizer_version")
    if not normalizer_version:
        raise DatasetOutputContractError("Document normalizer version cannot be blank")
    return DocumentBundleRef(
        rcept_no=rcept_no,
        archive_sha256=_sha256_value(mapping["archive_sha256"], "archive_sha256"),
        normalizer_version=normalizer_version,
        entries_artifact_sha256=_sha256_value(
            mapping["entries_artifact_sha256"], "entries_artifact_sha256"
        ),
        blocks_artifact_sha256=_sha256_value(
            mapping["blocks_artifact_sha256"], "blocks_artifact_sha256"
        ),
    )


def _document_block(value: object) -> DocumentBlock:
    mapping = _mapping(
        value,
        {
            "source_entry",
            "entry_index",
            "block_index",
            "kind",
            "text",
            "dom_path",
            "path_namespace",
            "table_id",
            "parent_table_id",
            "row_index",
            "column_index",
            "rowspan",
            "colspan",
            "cell_tag",
        },
        "document block",
    )
    return DocumentBlock(
        source_entry=_string(mapping["source_entry"], "source_entry"),
        entry_index=_integer(mapping["entry_index"], "entry_index"),
        block_index=_integer(mapping["block_index"], "block_index"),
        kind=BlockKind(_string(mapping["kind"], "kind")),
        text=_string(mapping["text"], "text"),
        dom_path=_string(mapping["dom_path"], "dom_path"),
        path_namespace=_string(mapping["path_namespace"], "path_namespace"),
        table_id=_optional_string(mapping["table_id"], "table_id"),
        parent_table_id=_optional_string(
            mapping["parent_table_id"], "parent_table_id"
        ),
        row_index=_optional_integer(mapping["row_index"], "row_index"),
        column_index=_optional_integer(mapping["column_index"], "column_index"),
        rowspan=_optional_integer(mapping["rowspan"], "rowspan"),
        colspan=_optional_integer(mapping["colspan"], "colspan"),
        cell_tag=_optional_string(mapping["cell_tag"], "cell_tag"),
    )


def _observation(value: object) -> DisclosureMarketObservation:
    mapping = _mapping(
        value,
        {
            "disclosure",
            "instrument",
            "instrument_availability",
            "first_execution_at",
            "market_context",
            "market_context_instruments",
            "market_context_availability",
        },
        "market observation",
    )
    return DisclosureMarketObservation(
        disclosure=_disclosure(mapping["disclosure"]),
        instrument=_instrument(mapping["instrument"]),
        instrument_availability=_availability(mapping["instrument_availability"]),
        first_execution_at=_datetime(mapping["first_execution_at"], "first_execution_at"),
        market_context=tuple(
            _market_bar(item) for item in _list(mapping["market_context"], "market_context")
        ),
        market_context_instruments=tuple(
            _instrument(item)
            for item in _list(
                mapping["market_context_instruments"], "market_context_instruments"
            )
        ),
        market_context_availability=tuple(
            _availability(item)
            for item in _list(
                mapping["market_context_availability"], "market_context_availability"
            )
        ),
    )


def _label(value: object) -> ExecutionPathLabel:
    mapping = _mapping(
        value,
        {"entry_at", "entry_open_price", "bars", "instruments", "horizons"},
        "execution path label",
    )
    return ExecutionPathLabel(
        entry_at=_datetime(mapping["entry_at"], "entry_at"),
        entry_open_price=_decimal(mapping["entry_open_price"], "entry_open_price"),
        bars=tuple(_market_bar(item) for item in _list(mapping["bars"], "bars")),
        instruments=tuple(
            _instrument(item) for item in _list(mapping["instruments"], "instruments")
        ),
        horizons=tuple(
            _integer(item, "horizon") for item in _list(mapping["horizons"], "horizons")
        ),
    )


def _disclosure(value: object) -> DisclosureRecord:
    mapping = _mapping(
        value,
        {
            "rcept_no",
            "receipt_date",
            "corp_code",
            "corp_name",
            "stock_code",
            "report_name",
            "corporate_class",
            "filer_name",
            "remarks",
        },
        "disclosure",
    )
    return DisclosureRecord(
        rcept_no=_string(mapping["rcept_no"], "rcept_no"),
        receipt_date=_date(mapping["receipt_date"], "receipt_date"),
        corp_code=_string(mapping["corp_code"], "corp_code"),
        corp_name=_string(mapping["corp_name"], "corp_name"),
        stock_code=_optional_string(mapping["stock_code"], "stock_code"),
        report_name=_string(mapping["report_name"], "report_name"),
        corporate_class=_optional_string(mapping["corporate_class"], "corporate_class"),
        filer_name=_optional_string(mapping["filer_name"], "filer_name"),
        remarks=_optional_string(mapping["remarks"], "remarks"),
    )


def _market_bar(value: object) -> MarketBar:
    mapping = _mapping(
        value,
        {
            "trade_date",
            "market",
            "ticker",
            "name",
            "open_price",
            "high_price",
            "low_price",
            "close_price",
            "volume",
            "turnover_krw",
            "market_cap_krw",
            "listed_shares",
        },
        "market bar",
    )
    return MarketBar(
        trade_date=_date(mapping["trade_date"], "trade_date"),
        market=_string(mapping["market"], "market"),
        ticker=_string(mapping["ticker"], "ticker"),
        name=_string(mapping["name"], "name"),
        open_price=_optional_decimal(mapping["open_price"], "open_price"),
        high_price=_optional_decimal(mapping["high_price"], "high_price"),
        low_price=_optional_decimal(mapping["low_price"], "low_price"),
        close_price=_decimal(mapping["close_price"], "close_price"),
        volume=_optional_integer(mapping["volume"], "volume"),
        turnover_krw=_optional_decimal(mapping["turnover_krw"], "turnover_krw"),
        market_cap_krw=_optional_decimal(mapping["market_cap_krw"], "market_cap_krw"),
        listed_shares=_optional_integer(mapping["listed_shares"], "listed_shares"),
    )


def _instrument(value: object) -> InstrumentSnapshot:
    mapping = _mapping(
        value,
        {
            "as_of_date",
            "market",
            "isin",
            "ticker",
            "name",
            "listing_date",
            "security_group",
            "listed_shares",
        },
        "instrument",
    )
    return InstrumentSnapshot(
        as_of_date=_date(mapping["as_of_date"], "as_of_date"),
        market=_string(mapping["market"], "market"),
        isin=_string(mapping["isin"], "isin"),
        ticker=_string(mapping["ticker"], "ticker"),
        name=_string(mapping["name"], "name"),
        listing_date=_optional_date(mapping["listing_date"], "listing_date"),
        security_group=_optional_string(mapping["security_group"], "security_group"),
        listed_shares=_optional_integer(mapping["listed_shares"], "listed_shares"),
    )


def _availability(value: object) -> AvailabilityStamp:
    mapping = _mapping(
        value,
        {
            "data_date",
            "publication_business_date",
            "available_at",
            "policy_id",
            "calendar_fingerprint",
        },
        "availability stamp",
    )
    return AvailabilityStamp(
        data_date=_date(mapping["data_date"], "data_date"),
        publication_business_date=_date(
            mapping["publication_business_date"], "publication_business_date"
        ),
        available_at=_datetime(mapping["available_at"], "available_at"),
        policy_id=_string(mapping["policy_id"], "policy_id"),
        calendar_fingerprint=_sha256_value(
            mapping["calendar_fingerprint"], "calendar_fingerprint"
        ),
    )


def _validate_restored_examples(
    result: DatasetBuildResult,
    source_lock: ExactSourceLock,
) -> None:
    document_locks = {item.rcept_no: item for item in source_lock.dart_documents}
    if isinstance(source_lock, CorpusSourceLockV1):
        disclosure_start = source_lock.disclosure_start
        disclosure_end = source_lock.disclosure_end
    else:
        disclosure_start = source_lock.pilot_start
        disclosure_end = source_lock.pilot_end
    receipts: set[str] = set()
    observation_ids: set[str] = set()
    for example in result.examples:
        if example.rcept_no in receipts or example.observation_id in observation_ids:
            raise DatasetOutputContractError("Dataset examples repeat a receipt or observation")
        receipts.add(example.rcept_no)
        observation_ids.add(example.observation_id)
        if not disclosure_start <= example.receipt_date <= disclosure_end:
            raise DatasetOutputContractError("Receipt date lies outside source-lock coverage")
        if len(example.example.observation.market_context) != result.build_spec.lookback_sessions:
            raise DatasetOutputContractError("Market context length differs from build spec")
        label = example.example.label
        if label.horizons != result.build_spec.horizons:
            raise DatasetOutputContractError("Label horizons differ from build spec")
        if len(label.bars) != max(label.horizons):
            raise DatasetOutputContractError("Label path length differs from build spec")
        keys = [
            (block.entry_index, block.block_index) for block in example.document_blocks
        ]
        if keys != sorted(set(keys)):
            raise DatasetOutputContractError("Document blocks are duplicated or unordered")
        if tuple(block.block_index for block in example.document_blocks) != tuple(
            range(len(example.document_blocks))
        ):
            raise DatasetOutputContractError("Document block indexes are not contiguous")
        reference = example.example.document
        lock = document_locks.get(example.rcept_no)
        if lock is None:
            raise DatasetOutputContractError("Retained example has no source-lock document")
        if (
            reference.archive_sha256 != lock.raw.artifact_sha256
            or reference.entries_artifact_sha256 != lock.entries.artifact_sha256
            or reference.blocks_artifact_sha256 != lock.blocks.artifact_sha256
        ):
            raise DatasetOutputContractError("Document reference differs from source lock")
    for exclusion in result.exclusions:
        if exclusion.rcept_no in receipts:
            raise DatasetOutputContractError("Receipt is both retained and excluded")
        if not disclosure_start <= exclusion.receipt_date <= disclosure_end:
            raise DatasetOutputContractError(
                "Exclusion date lies outside source-lock coverage"
            )
        receipts.add(exclusion.rcept_no)


def _quality_summary(result: DatasetBuildResult) -> dict[str, object]:
    counts = Counter(item.reason for item in result.exclusions)
    return {
        "schema_version": 1,
        "build_id": result.build_id,
        "source_lock_id": result.source_lock_id,
        "build_spec_id": result.spec_id,
        "calendar_fingerprint": result.calendar_fingerprint,
        "disclosure_count": result.disclosure_count,
        "example_count": len(result.examples),
        "exclusion_count": len(result.exclusions),
        "exclusion_counts": {
            reason.value: counts.get(reason, 0) for reason in ExclusionReason
        },
    }


def _read_regular_file(path: Path) -> bytes:
    if not path.is_file() or path.is_symlink():
        raise DatasetOutputContractError("Dataset output is unavailable or not regular")
    try:
        return path.read_bytes()
    except OSError as error:
        raise DatasetOutputContractError("Dataset output could not be read") from error


def _parse_json(content: bytes, name: str) -> object:
    try:
        return parse_strict_json(content)
    except ArtifactContractError as error:
        raise DatasetOutputContractError(f"{name} violates strict JSON") from error


def _parse_json_lines(content: bytes, name: str) -> tuple[Mapping[str, object], ...]:
    try:
        return parse_strict_json_lines(content)
    except ArtifactContractError as error:
        raise DatasetOutputContractError(f"{name} violates strict JSONL") from error


def _mapping(
    value: object,
    expected: set[str] | None,
    name: str,
) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise DatasetOutputContractError(f"{name} must be a JSON object")
    if expected is not None and set(value) != expected:
        raise DatasetOutputContractError(f"{name} fields differ from its schema")
    return value


def _list(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        raise DatasetOutputContractError(f"{name} must be a JSON array")
    return value


def _string(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise DatasetOutputContractError(f"{name} must be a string")
    return value


def _optional_string(value: object, name: str) -> str | None:
    if value is None:
        return None
    return _string(value, name)


def _integer(value: object, name: str) -> int:
    if type(value) is not int:
        raise DatasetOutputContractError(f"{name} must be an integer")
    return value


def _nonnegative_integer(value: object, name: str) -> int:
    result = _integer(value, name)
    if result < 0:
        raise DatasetOutputContractError(f"{name} cannot be negative")
    return result


def _optional_integer(value: object, name: str) -> int | None:
    if value is None:
        return None
    return _integer(value, name)


def _date(value: object, name: str) -> date:
    text = _string(value, name)
    try:
        result = date.fromisoformat(text)
    except ValueError as error:
        raise DatasetOutputContractError(f"{name} must be an ISO date") from error
    if result.isoformat() != text:
        raise DatasetOutputContractError(f"{name} is not a canonical ISO date")
    return result


def _optional_date(value: object, name: str) -> date | None:
    if value is None:
        return None
    return _date(value, name)


def _datetime(value: object, name: str) -> datetime:
    text = _string(value, name)
    try:
        result = datetime.fromisoformat(text)
    except ValueError as error:
        raise DatasetOutputContractError(f"{name} must be an ISO datetime") from error
    if result.isoformat() != text:
        raise DatasetOutputContractError(f"{name} is not a canonical ISO datetime")
    return result


def _decimal(value: object, name: str) -> Decimal:
    text = _string(value, name)
    try:
        result = Decimal(text)
    except InvalidOperation as error:
        raise DatasetOutputContractError(f"{name} must be an exact decimal") from error
    if not result.is_finite() or str(result) != text:
        raise DatasetOutputContractError(f"{name} must be a canonical finite decimal")
    return result


def _optional_decimal(value: object, name: str) -> Decimal | None:
    if value is None:
        return None
    return _decimal(value, name)


def _sha256(value: str, name: str) -> None:
    if not _SHA256.fullmatch(value):
        raise DatasetOutputContractError(f"{name} must be a lowercase SHA-256")


def _sha256_value(value: object, name: str) -> str:
    text = _string(value, name)
    _sha256(text, name)
    return text
