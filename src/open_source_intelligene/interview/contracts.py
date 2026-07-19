"""Minimal immutable plan for the interview-ready research vertical slice.

This is intentionally narrower than the repository's future ExecutionPlanV1.  It
binds only the corpus sampling, fixed entry-date split, frozen encoder runtime,
one decoder configuration, and one evaluation protocol required by IRVS.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from typing import Mapping, NoReturn, Sequence

from ..corpus.contracts import DartQueryPlan, FscDatePlan
from ..ingestion.models import DisclosureRecord
from ..models.revisions import KOBIGBIRD_REVISION, KOBIGBIRD_WEIGHTS, PATCHTST_REVISION


INTERVIEW_PLAN_SCHEMA_VERSION = 1
INTERVIEW_SELECTION_POLICY_ID = (
    "partitioned-seeded-listed-issuer-and-receipt-sample/v1"
)
INTERVIEW_PARTITIONS = ("train", "validation", "test")
INTERVIEW_CORPORATE_CLASSES = ("Y", "K")
INTERVIEW_FSC_MARKETS = ("KOSPI", "KOSDAQ")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class InterviewPlanError(ValueError):
    """The bounded IRVS plan is incomplete, mutable, or inconsistent."""


@dataclass(frozen=True, slots=True)
class InterviewDateWindow:
    name: str
    start_date: date
    end_date: date

    def __post_init__(self) -> None:
        if self.name not in INTERVIEW_PARTITIONS:
            raise InterviewPlanError("IRVS date window has an unknown partition")
        if self.start_date > self.end_date:
            raise InterviewPlanError("IRVS date-window start cannot follow its end")

    def contains(self, value: date) -> bool:
        return self.start_date <= value <= self.end_date


@dataclass(frozen=True, slots=True)
class InterviewSelectionPlanV1:
    train_issuer_quota: int
    validation_issuer_quota: int
    test_issuer_quota: int
    maximum_documents_per_issuer_partition: int
    require_listed_stock_code: bool = True
    policy_id: str = field(default=INTERVIEW_SELECTION_POLICY_ID, init=False)

    def __post_init__(self) -> None:
        values = (
            self.train_issuer_quota,
            self.validation_issuer_quota,
            self.test_issuer_quota,
            self.maximum_documents_per_issuer_partition,
        )
        if any(type(value) is not int or value <= 0 for value in values):
            raise InterviewPlanError("IRVS issuer/document quotas must be positive")
        if sum(values[:3]) > 20:
            raise InterviewPlanError("IRVS may select at most twenty issuer slots")
        if self.require_listed_stock_code is not True:
            raise InterviewPlanError("IRVS requires listed disclosures for market labels")

    @property
    def maximum_selected_documents(self) -> int:
        return (
            self.train_issuer_quota
            + self.validation_issuer_quota
            + self.test_issuer_quota
        ) * self.maximum_documents_per_issuer_partition

    def issuer_quota(self, partition: str) -> int:
        return {
            "train": self.train_issuer_quota,
            "validation": self.validation_issuer_quota,
            "test": self.test_issuer_quota,
        }[partition]


@dataclass(frozen=True, slots=True)
class InterviewCollectionBudgetV1:
    maximum_dart_index_pages: int
    maximum_disclosures: int
    maximum_document_requests: int
    maximum_fsc_weekdays: int
    maximum_external_requests: int
    maximum_raw_bytes: int

    def __post_init__(self) -> None:
        values = (
            self.maximum_dart_index_pages,
            self.maximum_disclosures,
            self.maximum_document_requests,
            self.maximum_fsc_weekdays,
            self.maximum_external_requests,
            self.maximum_raw_bytes,
        )
        if any(type(value) is not int or value <= 0 for value in values):
            raise InterviewPlanError("Every IRVS collection budget must be positive")
        if self.maximum_external_requests < (
            self.maximum_dart_index_pages + self.maximum_document_requests
        ):
            raise InterviewPlanError(
                "IRVS request budget must cover index and document maxima"
            )


@dataclass(frozen=True, slots=True)
class InterviewEncoderPlanV1:
    kobigbird_chunk_length: int
    kobigbird_max_chunks: int
    kobigbird_chunk_batch_size: int
    patchtst_patch_length: int
    patchtst_stride: int
    patchtst_d_model: int
    patchtst_n_heads: int
    patchtst_n_layers: int
    patchtst_d_ff: int
    patchtst_dropout: Decimal
    patchtst_revin: bool
    patchtst_initialization_seed: int
    patchtst_weight_policy: str
    kobigbird_source_revision: str = field(
        default=KOBIGBIRD_REVISION.source_revision, init=False
    )
    kobigbird_model_id: str = field(default=KOBIGBIRD_WEIGHTS.model_id, init=False)
    kobigbird_weight_revision: str = field(
        default=KOBIGBIRD_WEIGHTS.revision, init=False
    )
    patchtst_source_revision: str = field(
        default=PATCHTST_REVISION.source_revision, init=False
    )

    def __post_init__(self) -> None:
        integers = (
            self.kobigbird_chunk_length,
            self.kobigbird_max_chunks,
            self.kobigbird_chunk_batch_size,
            self.patchtst_patch_length,
            self.patchtst_stride,
            self.patchtst_d_model,
            self.patchtst_n_heads,
            self.patchtst_n_layers,
            self.patchtst_d_ff,
        )
        if any(type(value) is not int or value <= 0 for value in integers):
            raise InterviewPlanError("IRVS encoder dimensions must be positive")
        if self.kobigbird_chunk_length > 4096:
            raise InterviewPlanError("KoBigBird chunk length exceeds its fixed limit")
        if self.patchtst_d_model % self.patchtst_n_heads:
            raise InterviewPlanError("PatchTST d_model must divide evenly by n_heads")
        if not Decimal("0") <= self.patchtst_dropout < Decimal("1"):
            raise InterviewPlanError("PatchTST dropout must be in [0, 1)")
        if self.patchtst_revin is not True:
            raise InterviewPlanError("IRVS fixes mask-aware PatchTST RevIN")
        if self.patchtst_initialization_seed < 0:
            raise InterviewPlanError("PatchTST initialization seed cannot be negative")
        if self.patchtst_weight_policy not in {
            "deterministic-random-frozen/v1",
            "pinned-pretrained-frozen/v1",
        }:
            raise InterviewPlanError("Unknown PatchTST weight policy")


@dataclass(frozen=True, slots=True)
class InterviewModelPlanV1:
    k_max: int
    slot_n_heads: int
    fusion_hidden_size: int
    fusion_n_heads: int
    minimum_scale: Decimal

    def __post_init__(self) -> None:
        integers = (
            self.k_max,
            self.slot_n_heads,
            self.fusion_hidden_size,
            self.fusion_n_heads,
        )
        if any(type(value) is not int or value <= 0 for value in integers):
            raise InterviewPlanError("IRVS model dimensions must be positive")
        if self.fusion_hidden_size % self.fusion_n_heads:
            raise InterviewPlanError("Fusion hidden size must divide evenly by n_heads")
        if self.minimum_scale <= 0:
            raise InterviewPlanError("Gaussian minimum scale must be positive")


@dataclass(frozen=True, slots=True)
class InterviewTrainingPlanV1:
    seed: int
    batch_size: int
    maximum_epochs: int
    learning_rate: Decimal
    weight_decay: Decimal
    gradient_clip_norm: Decimal
    early_stopping_patience: int
    sparsity_coefficient: Decimal
    diversity_coefficient: Decimal
    maximum_minutes: int
    maximum_memory_gib: int

    def __post_init__(self) -> None:
        counts = (
            self.batch_size,
            self.maximum_epochs,
            self.maximum_minutes,
            self.maximum_memory_gib,
        )
        if self.seed < 0 or any(type(value) is not int or value <= 0 for value in counts):
            raise InterviewPlanError("IRVS training counts/seed are invalid")
        if self.early_stopping_patience < 0:
            raise InterviewPlanError("Early-stopping patience cannot be negative")
        if self.learning_rate <= 0 or self.gradient_clip_norm <= 0:
            raise InterviewPlanError("Learning rate and gradient clip must be positive")
        if any(
            value < 0
            for value in (
                self.weight_decay,
                self.sparsity_coefficient,
                self.diversity_coefficient,
            )
        ):
            raise InterviewPlanError("Training regularization cannot be negative")


@dataclass(frozen=True, slots=True)
class InterviewEvaluationPlanV1:
    baselines: tuple[str, ...]
    metrics: tuple[str, ...]
    interval_level: Decimal
    test_evaluations: int

    def __post_init__(self) -> None:
        if self.baselines != ("zero_return", "train_historical_mean"):
            raise InterviewPlanError("IRVS baselines differ from the fixed protocol")
        if self.metrics != (
            "gaussian_nll",
            "crps",
            "mae",
            "direction_accuracy",
            "interval_coverage_80",
        ):
            raise InterviewPlanError("IRVS metrics differ from the fixed protocol")
        if self.interval_level != Decimal("0.8"):
            raise InterviewPlanError("IRVS interval level must be exactly 0.8")
        if self.test_evaluations != 1:
            raise InterviewPlanError("IRVS permits exactly one fixed test evaluation")


@dataclass(frozen=True, slots=True)
class InterviewSlicePlanV1:
    """One result-blind, CPU-bounded interview research plan."""

    receipt_train: InterviewDateWindow
    receipt_validation: InterviewDateWindow
    receipt_test: InterviewDateWindow
    entry_train: InterviewDateWindow
    entry_validation: InterviewDateWindow
    entry_test: InterviewDateWindow
    market_start: date
    market_end: date
    selection: InterviewSelectionPlanV1
    budget: InterviewCollectionBudgetV1
    fsc_reuse_source_lock_id: str
    minimum_train_examples: int
    minimum_validation_examples: int
    minimum_test_examples: int
    encoder: InterviewEncoderPlanV1
    model: InterviewModelPlanV1
    training: InterviewTrainingPlanV1
    evaluation: InterviewEvaluationPlanV1
    seed: int = 1729
    lookback_sessions: int = 60
    horizons: tuple[int, ...] = (1, 3, 5)
    maximum_dart_query_days: int = 92
    corporate_classes: tuple[str, ...] = field(
        default=INTERVIEW_CORPORATE_CLASSES, init=False
    )
    fsc_markets: tuple[str, ...] = field(default=INTERVIEW_FSC_MARKETS, init=False)
    schema_version: int = field(default=INTERVIEW_PLAN_SCHEMA_VERSION, init=False)

    def __post_init__(self) -> None:
        _require_named_windows(
            (self.receipt_train, self.receipt_validation, self.receipt_test)
        )
        _require_named_windows((self.entry_train, self.entry_validation, self.entry_test))
        _require_strictly_ordered(
            (self.receipt_train, self.receipt_validation, self.receipt_test),
            label="receipt",
        )
        _require_strictly_ordered(
            (self.entry_train, self.entry_validation, self.entry_test),
            label="entry",
        )
        if self.market_start >= self.receipt_train.start_date:
            raise InterviewPlanError("Market history must begin before IRVS receipts")
        if self.market_end < self.entry_test.end_date:
            raise InterviewPlanError("Market coverage ends before the IRVS test entry")
        if self.market_start.weekday() >= 5 or self.market_end.weekday() >= 5:
            raise InterviewPlanError("IRVS market endpoints must be weekdays")
        if not _SHA256.fullmatch(self.fsc_reuse_source_lock_id):
            raise InterviewPlanError("IRVS FSC reuse lock must be a SHA-256")
        minimums = (
            self.minimum_train_examples,
            self.minimum_validation_examples,
            self.minimum_test_examples,
            self.lookback_sessions,
        )
        if any(type(value) is not int or value <= 0 for value in minimums):
            raise InterviewPlanError("IRVS minimum counts/lookback must be positive")
        if self.seed < 0 or self.training.seed != self.seed:
            raise InterviewPlanError("IRVS seeds must be nonnegative and identical")
        if tuple(sorted(set(self.horizons))) != self.horizons or any(
            value <= 0 for value in self.horizons
        ):
            raise InterviewPlanError("IRVS horizons must be sorted unique positives")
        if not 1 <= self.maximum_dart_query_days <= 92:
            raise InterviewPlanError("DART query batches must contain 1..92 days")
        if self.encoder.patchtst_patch_length > self.lookback_sessions:
            raise InterviewPlanError("PatchTST patch exceeds the market context")
        if self.budget.maximum_document_requests < (
            self.selection.maximum_selected_documents
        ):
            raise InterviewPlanError("Document budget cannot cover the selected scope")
        if self.budget.maximum_fsc_weekdays < len(self.fsc_dates()):
            raise InterviewPlanError("FSC weekday budget is below the fixed calendar")
        if self.budget.maximum_dart_index_pages < len(self.dart_queries()):
            raise InterviewPlanError("DART page budget cannot cover every first page")

    @property
    def disclosure_start(self) -> date:
        return self.receipt_train.start_date

    @property
    def disclosure_end(self) -> date:
        return self.receipt_test.end_date

    def dart_queries(self) -> tuple[DartQueryPlan, ...]:
        queries: list[DartQueryPlan] = []
        for corporate_class in self.corporate_classes:
            current = self.disclosure_start
            while current <= self.disclosure_end:
                end = min(
                    current + timedelta(days=self.maximum_dart_query_days - 1),
                    self.disclosure_end,
                )
                queries.append(DartQueryPlan(current, end, corporate_class))
                current = end + timedelta(days=1)
        return tuple(
            sorted(
                queries,
                key=lambda item: (item.corporate_class, item.start_date, item.end_date),
            )
        )

    def fsc_dates(self) -> tuple[FscDatePlan, ...]:
        current = self.market_start
        values: list[FscDatePlan] = []
        while current <= self.market_end:
            if current.weekday() < 5:
                values.append(FscDatePlan(current))
            current += timedelta(days=1)
        return tuple(values)

    def receipt_partition(self, value: date) -> str | None:
        for window in (
            self.receipt_train,
            self.receipt_validation,
            self.receipt_test,
        ):
            if window.contains(value):
                return window.name
        return None

    def entry_partition(self, value: date) -> str | None:
        for window in (self.entry_train, self.entry_validation, self.entry_test):
            if window.contains(value):
                return window.name
        return None

    def select_disclosures(
        self, records: Sequence[DisclosureRecord]
    ) -> tuple[DisclosureRecord, ...]:
        """Select only by fixed dates, listing identity, seed, and source IDs.

        No price, return, label, document text, or model result enters this rule.
        """

        selected: list[DisclosureRecord] = []
        seen_receipts: set[str] = set()
        seen_issuers: set[str] = set()
        for partition in INTERVIEW_PARTITIONS:
            eligible = [
                record
                for record in records
                if self.receipt_partition(record.receipt_date) == partition
                and (record.stock_code is not None or not self.selection.require_listed_stock_code)
            ]
            issuers = sorted(
                {
                    record.corp_code
                    for record in eligible
                    if record.corp_code not in seen_issuers
                },
                key=lambda corp_code: (
                    self._sample_key(partition, "issuer", corp_code),
                    corp_code,
                ),
            )[: self.selection.issuer_quota(partition)]
            for corp_code in issuers:
                seen_issuers.add(corp_code)
                issuer_records = sorted(
                    (record for record in eligible if record.corp_code == corp_code),
                    key=lambda record: (
                        self._sample_key(
                            partition, "receipt", corp_code, record.rcept_no
                        ),
                        record.rcept_no,
                    ),
                )[: self.selection.maximum_documents_per_issuer_partition]
                for record in issuer_records:
                    if record.rcept_no in seen_receipts:
                        raise InterviewPlanError("IRVS source repeats a DART receipt")
                    seen_receipts.add(record.rcept_no)
                    selected.append(record)
        for partition in INTERVIEW_PARTITIONS:
            issuer_count = len(
                {
                    item.corp_code
                    for item in selected
                    if self.receipt_partition(item.receipt_date) == partition
                }
            )
            if issuer_count != self.selection.issuer_quota(partition):
                raise InterviewPlanError(
                    f"IRVS {partition} issuer quota cannot be filled from locked index rows"
                )
        return tuple(sorted(selected, key=lambda item: item.rcept_no))

    def _sample_key(self, *parts: str) -> str:
        payload = "\x1f".join(
            (self.selection.policy_id, self.plan_id, str(self.seed), *parts)
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @property
    def plan_id(self) -> str:
        return hashlib.sha256(self.canonical_bytes(include_plan_id=False)).hexdigest()

    def canonical_bytes(self, *, include_plan_id: bool = True) -> bytes:
        return _canonical_json(self.to_mapping(include_plan_id=include_plan_id))

    def to_mapping(self, *, include_plan_id: bool = True) -> dict[str, object]:
        mapping: dict[str, object] = {
            "schema_version": self.schema_version,
            "goal": "dart-fsc-interview-ready-research-vertical-slice",
            "receipt_windows": {
                window.name: _window_mapping(window)
                for window in (
                    self.receipt_train,
                    self.receipt_validation,
                    self.receipt_test,
                )
            },
            "entry_windows": {
                window.name: _window_mapping(window)
                for window in (self.entry_train, self.entry_validation, self.entry_test)
            },
            "market_start": self.market_start.isoformat(),
            "market_end": self.market_end.isoformat(),
            "selection": {
                "policy_id": self.selection.policy_id,
                "train_issuer_quota": self.selection.train_issuer_quota,
                "validation_issuer_quota": self.selection.validation_issuer_quota,
                "test_issuer_quota": self.selection.test_issuer_quota,
                "maximum_documents_per_issuer_partition": (
                    self.selection.maximum_documents_per_issuer_partition
                ),
                "require_listed_stock_code": True,
            },
            "budget": {
                "maximum_dart_index_pages": self.budget.maximum_dart_index_pages,
                "maximum_disclosures": self.budget.maximum_disclosures,
                "maximum_document_requests": self.budget.maximum_document_requests,
                "maximum_fsc_weekdays": self.budget.maximum_fsc_weekdays,
                "maximum_external_requests": self.budget.maximum_external_requests,
                "maximum_raw_bytes": self.budget.maximum_raw_bytes,
            },
            "fsc_reuse_source_lock_id": self.fsc_reuse_source_lock_id,
            "minimum_examples": {
                "train": self.minimum_train_examples,
                "validation": self.minimum_validation_examples,
                "test": self.minimum_test_examples,
            },
            "seed": self.seed,
            "lookback_sessions": self.lookback_sessions,
            "horizons": list(self.horizons),
            "maximum_dart_query_days": self.maximum_dart_query_days,
            "corporate_classes": list(self.corporate_classes),
            "fsc_markets": list(self.fsc_markets),
            "encoder": _encoder_mapping(self.encoder),
            "model": _model_mapping(self.model),
            "training": _training_mapping(self.training),
            "evaluation": {
                "baselines": list(self.evaluation.baselines),
                "metrics": list(self.evaluation.metrics),
                "interval_level": str(self.evaluation.interval_level),
                "test_evaluations": self.evaluation.test_evaluations,
            },
        }
        if include_plan_id:
            mapping["plan_id"] = self.plan_id
        return mapping

    @classmethod
    def from_bytes(cls, content: bytes) -> InterviewSlicePlanV1:
        try:
            value = json.loads(
                content.decode("utf-8"),
                object_pairs_hook=_unique_object,
                parse_float=_reject_float,
                parse_constant=_reject_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise InterviewPlanError("IRVS plan is not strict UTF-8 JSON") from error
        return cls.from_mapping(_mapping(value, "plan"))

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> InterviewSlicePlanV1:
        expected = {
            "schema_version",
            "goal",
            "receipt_windows",
            "entry_windows",
            "market_start",
            "market_end",
            "selection",
            "budget",
            "fsc_reuse_source_lock_id",
            "minimum_examples",
            "seed",
            "lookback_sessions",
            "horizons",
            "maximum_dart_query_days",
            "corporate_classes",
            "fsc_markets",
            "encoder",
            "model",
            "training",
            "evaluation",
            "plan_id",
        }
        if set(value) != expected:
            raise InterviewPlanError("IRVS plan fields do not match schema v1")
        if value["schema_version"] != INTERVIEW_PLAN_SCHEMA_VERSION:
            raise InterviewPlanError("Unsupported IRVS plan schema")
        if value["goal"] != "dart-fsc-interview-ready-research-vertical-slice":
            raise InterviewPlanError("IRVS goal identifier differs")
        if value["corporate_classes"] != list(INTERVIEW_CORPORATE_CLASSES):
            raise InterviewPlanError("IRVS corporate classes differ")
        if value["fsc_markets"] != list(INTERVIEW_FSC_MARKETS):
            raise InterviewPlanError("IRVS FSC markets differ")
        receipt = _windows(value["receipt_windows"])
        entry = _windows(value["entry_windows"])
        selection = _mapping(value["selection"], "selection")
        _require_exact_keys(
            selection,
            {
                "policy_id",
                "train_issuer_quota",
                "validation_issuer_quota",
                "test_issuer_quota",
                "maximum_documents_per_issuer_partition",
                "require_listed_stock_code",
            },
            "selection",
        )
        if selection["policy_id"] != INTERVIEW_SELECTION_POLICY_ID:
            raise InterviewPlanError("IRVS selection policy differs")
        budget = _mapping(value["budget"], "budget")
        _require_exact_keys(
            budget,
            {
                "maximum_dart_index_pages",
                "maximum_disclosures",
                "maximum_document_requests",
                "maximum_fsc_weekdays",
                "maximum_external_requests",
                "maximum_raw_bytes",
            },
            "budget",
        )
        minimums = _mapping(value["minimum_examples"], "minimum_examples")
        _require_exact_keys(minimums, set(INTERVIEW_PARTITIONS), "minimum_examples")
        encoder = _encoder_from_mapping(value["encoder"])
        model = _model_from_mapping(value["model"])
        training = _training_from_mapping(value["training"])
        evaluation = _evaluation_from_mapping(value["evaluation"])
        horizons = _list(value["horizons"], "horizons")
        try:
            market_start = date.fromisoformat(_string(value["market_start"]))
            market_end = date.fromisoformat(_string(value["market_end"]))
        except ValueError as error:
            raise InterviewPlanError("IRVS market dates must be ISO dates") from error
        plan = cls(
            receipt_train=receipt["train"],
            receipt_validation=receipt["validation"],
            receipt_test=receipt["test"],
            entry_train=entry["train"],
            entry_validation=entry["validation"],
            entry_test=entry["test"],
            market_start=market_start,
            market_end=market_end,
            selection=InterviewSelectionPlanV1(
                train_issuer_quota=_integer(selection["train_issuer_quota"]),
                validation_issuer_quota=_integer(
                    selection["validation_issuer_quota"]
                ),
                test_issuer_quota=_integer(selection["test_issuer_quota"]),
                maximum_documents_per_issuer_partition=_integer(
                    selection["maximum_documents_per_issuer_partition"]
                ),
                require_listed_stock_code=_boolean(
                    selection["require_listed_stock_code"]
                ),
            ),
            budget=InterviewCollectionBudgetV1(
                maximum_dart_index_pages=_integer(
                    budget["maximum_dart_index_pages"]
                ),
                maximum_disclosures=_integer(budget["maximum_disclosures"]),
                maximum_document_requests=_integer(
                    budget["maximum_document_requests"]
                ),
                maximum_fsc_weekdays=_integer(budget["maximum_fsc_weekdays"]),
                maximum_external_requests=_integer(
                    budget["maximum_external_requests"]
                ),
                maximum_raw_bytes=_integer(budget["maximum_raw_bytes"]),
            ),
            fsc_reuse_source_lock_id=_string(value["fsc_reuse_source_lock_id"]),
            minimum_train_examples=_integer(minimums["train"]),
            minimum_validation_examples=_integer(minimums["validation"]),
            minimum_test_examples=_integer(minimums["test"]),
            encoder=encoder,
            model=model,
            training=training,
            evaluation=evaluation,
            seed=_integer(value["seed"]),
            lookback_sessions=_integer(value["lookback_sessions"]),
            horizons=tuple(_integer(item) for item in horizons),
            maximum_dart_query_days=_integer(value["maximum_dart_query_days"]),
        )
        if _string(value["plan_id"]) != plan.plan_id:
            raise InterviewPlanError("IRVS plan ID does not match its contents")
        return plan


def _window_mapping(window: InterviewDateWindow) -> dict[str, str]:
    return {
        "start_date": window.start_date.isoformat(),
        "end_date": window.end_date.isoformat(),
    }


def _windows(value: object) -> dict[str, InterviewDateWindow]:
    mapping = _mapping(value, "windows")
    _require_exact_keys(mapping, set(INTERVIEW_PARTITIONS), "windows")
    result: dict[str, InterviewDateWindow] = {}
    for name in INTERVIEW_PARTITIONS:
        window = _mapping(mapping[name], f"{name} window")
        _require_exact_keys(window, {"start_date", "end_date"}, f"{name} window")
        try:
            result[name] = InterviewDateWindow(
                name,
                date.fromisoformat(_string(window["start_date"])),
                date.fromisoformat(_string(window["end_date"])),
            )
        except ValueError as error:
            raise InterviewPlanError("IRVS window dates must be ISO dates") from error
    return result


def _encoder_mapping(value: InterviewEncoderPlanV1) -> dict[str, object]:
    return {
        "kobigbird_source_revision": value.kobigbird_source_revision,
        "kobigbird_model_id": value.kobigbird_model_id,
        "kobigbird_weight_revision": value.kobigbird_weight_revision,
        "kobigbird_chunk_length": value.kobigbird_chunk_length,
        "kobigbird_max_chunks": value.kobigbird_max_chunks,
        "kobigbird_chunk_batch_size": value.kobigbird_chunk_batch_size,
        "patchtst_source_revision": value.patchtst_source_revision,
        "patchtst_patch_length": value.patchtst_patch_length,
        "patchtst_stride": value.patchtst_stride,
        "patchtst_d_model": value.patchtst_d_model,
        "patchtst_n_heads": value.patchtst_n_heads,
        "patchtst_n_layers": value.patchtst_n_layers,
        "patchtst_d_ff": value.patchtst_d_ff,
        "patchtst_dropout": str(value.patchtst_dropout),
        "patchtst_revin": value.patchtst_revin,
        "patchtst_initialization_seed": value.patchtst_initialization_seed,
        "patchtst_weight_policy": value.patchtst_weight_policy,
    }


def _encoder_from_mapping(value: object) -> InterviewEncoderPlanV1:
    mapping = _mapping(value, "encoder")
    expected = set(_encoder_mapping(
        InterviewEncoderPlanV1(
            kobigbird_chunk_length=1,
            kobigbird_max_chunks=1,
            kobigbird_chunk_batch_size=1,
            patchtst_patch_length=1,
            patchtst_stride=1,
            patchtst_d_model=1,
            patchtst_n_heads=1,
            patchtst_n_layers=1,
            patchtst_d_ff=1,
            patchtst_dropout=Decimal("0"),
            patchtst_revin=True,
            patchtst_initialization_seed=0,
            patchtst_weight_policy="deterministic-random-frozen/v1",
        )
    ))
    _require_exact_keys(mapping, expected, "encoder")
    fixed = {
        "kobigbird_source_revision": KOBIGBIRD_REVISION.source_revision,
        "kobigbird_model_id": KOBIGBIRD_WEIGHTS.model_id,
        "kobigbird_weight_revision": KOBIGBIRD_WEIGHTS.revision,
        "patchtst_source_revision": PATCHTST_REVISION.source_revision,
    }
    if any(mapping[key] != expected_value for key, expected_value in fixed.items()):
        raise InterviewPlanError("IRVS encoder revision differs from the pinned runtime")
    return InterviewEncoderPlanV1(
        kobigbird_chunk_length=_integer(mapping["kobigbird_chunk_length"]),
        kobigbird_max_chunks=_integer(mapping["kobigbird_max_chunks"]),
        kobigbird_chunk_batch_size=_integer(mapping["kobigbird_chunk_batch_size"]),
        patchtst_patch_length=_integer(mapping["patchtst_patch_length"]),
        patchtst_stride=_integer(mapping["patchtst_stride"]),
        patchtst_d_model=_integer(mapping["patchtst_d_model"]),
        patchtst_n_heads=_integer(mapping["patchtst_n_heads"]),
        patchtst_n_layers=_integer(mapping["patchtst_n_layers"]),
        patchtst_d_ff=_integer(mapping["patchtst_d_ff"]),
        patchtst_dropout=_decimal(mapping["patchtst_dropout"]),
        patchtst_revin=_boolean(mapping["patchtst_revin"]),
        patchtst_initialization_seed=_integer(
            mapping["patchtst_initialization_seed"]
        ),
        patchtst_weight_policy=_string(mapping["patchtst_weight_policy"]),
    )


def _model_mapping(value: InterviewModelPlanV1) -> dict[str, object]:
    return {
        "k_max": value.k_max,
        "slot_n_heads": value.slot_n_heads,
        "fusion_hidden_size": value.fusion_hidden_size,
        "fusion_n_heads": value.fusion_n_heads,
        "minimum_scale": str(value.minimum_scale),
    }


def _model_from_mapping(value: object) -> InterviewModelPlanV1:
    mapping = _mapping(value, "model")
    _require_exact_keys(
        mapping,
        {"k_max", "slot_n_heads", "fusion_hidden_size", "fusion_n_heads", "minimum_scale"},
        "model",
    )
    return InterviewModelPlanV1(
        k_max=_integer(mapping["k_max"]),
        slot_n_heads=_integer(mapping["slot_n_heads"]),
        fusion_hidden_size=_integer(mapping["fusion_hidden_size"]),
        fusion_n_heads=_integer(mapping["fusion_n_heads"]),
        minimum_scale=_decimal(mapping["minimum_scale"]),
    )


def _training_mapping(value: InterviewTrainingPlanV1) -> dict[str, object]:
    return {
        "seed": value.seed,
        "device": "cpu",
        "batch_size": value.batch_size,
        "maximum_epochs": value.maximum_epochs,
        "learning_rate": str(value.learning_rate),
        "weight_decay": str(value.weight_decay),
        "gradient_clip_norm": str(value.gradient_clip_norm),
        "early_stopping_patience": value.early_stopping_patience,
        "sparsity_coefficient": str(value.sparsity_coefficient),
        "diversity_coefficient": str(value.diversity_coefficient),
        "maximum_minutes": value.maximum_minutes,
        "maximum_memory_gib": value.maximum_memory_gib,
    }


def _training_from_mapping(value: object) -> InterviewTrainingPlanV1:
    mapping = _mapping(value, "training")
    expected = {
        "seed",
        "device",
        "batch_size",
        "maximum_epochs",
        "learning_rate",
        "weight_decay",
        "gradient_clip_norm",
        "early_stopping_patience",
        "sparsity_coefficient",
        "diversity_coefficient",
        "maximum_minutes",
        "maximum_memory_gib",
    }
    _require_exact_keys(mapping, expected, "training")
    if mapping["device"] != "cpu":
        raise InterviewPlanError("IRVS training device must be CPU")
    return InterviewTrainingPlanV1(
        seed=_integer(mapping["seed"]),
        batch_size=_integer(mapping["batch_size"]),
        maximum_epochs=_integer(mapping["maximum_epochs"]),
        learning_rate=_decimal(mapping["learning_rate"]),
        weight_decay=_decimal(mapping["weight_decay"]),
        gradient_clip_norm=_decimal(mapping["gradient_clip_norm"]),
        early_stopping_patience=_integer(mapping["early_stopping_patience"]),
        sparsity_coefficient=_decimal(mapping["sparsity_coefficient"]),
        diversity_coefficient=_decimal(mapping["diversity_coefficient"]),
        maximum_minutes=_integer(mapping["maximum_minutes"]),
        maximum_memory_gib=_integer(mapping["maximum_memory_gib"]),
    )


def _evaluation_from_mapping(value: object) -> InterviewEvaluationPlanV1:
    mapping = _mapping(value, "evaluation")
    _require_exact_keys(
        mapping,
        {"baselines", "metrics", "interval_level", "test_evaluations"},
        "evaluation",
    )
    return InterviewEvaluationPlanV1(
        baselines=tuple(_string(item) for item in _list(mapping["baselines"], "baselines")),
        metrics=tuple(_string(item) for item in _list(mapping["metrics"], "metrics")),
        interval_level=_decimal(mapping["interval_level"]),
        test_evaluations=_integer(mapping["test_evaluations"]),
    )


def _require_named_windows(windows: tuple[InterviewDateWindow, ...]) -> None:
    if tuple(window.name for window in windows) != INTERVIEW_PARTITIONS:
        raise InterviewPlanError("IRVS windows must be train/validation/test")


def _require_strictly_ordered(
    windows: tuple[InterviewDateWindow, ...], *, label: str
) -> None:
    if any(left.end_date >= right.start_date for left, right in zip(windows, windows[1:])):
        raise InterviewPlanError(f"IRVS {label} windows overlap or reverse")


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise InterviewPlanError(f"IRVS {name} must be a JSON object")
    return value


def _list(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        raise InterviewPlanError(f"IRVS {name} must be a JSON array")
    return value


def _string(value: object) -> str:
    if not isinstance(value, str):
        raise InterviewPlanError("Expected an IRVS JSON string")
    return value


def _integer(value: object) -> int:
    if type(value) is not int:
        raise InterviewPlanError("Expected an IRVS JSON integer")
    return value


def _boolean(value: object) -> bool:
    if type(value) is not bool:
        raise InterviewPlanError("Expected an IRVS JSON boolean")
    return value


def _decimal(value: object) -> Decimal:
    text = _string(value)
    try:
        result = Decimal(text)
    except InvalidOperation as error:
        raise InterviewPlanError("Expected an exact decimal string") from error
    if not result.is_finite() or not math.isfinite(float(result)):
        raise InterviewPlanError("IRVS decimal must be finite")
    return result


def _require_exact_keys(
    value: Mapping[str, object], expected: set[str], name: str
) -> None:
    if set(value) != expected:
        raise InterviewPlanError(f"IRVS {name} fields do not match schema v1")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise InterviewPlanError(f"Duplicate IRVS JSON key: {key}")
        result[key] = value
    return result


def _reject_float(value: str) -> NoReturn:
    raise InterviewPlanError(f"Floating-point JSON values are forbidden: {value}")


def _reject_constant(value: str) -> NoReturn:
    raise InterviewPlanError(f"Non-finite JSON values are forbidden: {value}")


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        + "\n"
    ).encode("utf-8")
