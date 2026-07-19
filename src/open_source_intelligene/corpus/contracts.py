"""Result-independent corpus preregistration and deterministic batch planning."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import StrEnum
from typing import Mapping, NoReturn, Protocol, Sequence

from ..ingestion.models import DisclosureRecord


CORPUS_PLAN_SCHEMA_VERSION = 1
CORPUS_CORPORATE_CLASSES = ("Y", "K")
CORPUS_FSC_MARKETS = ("KOSPI", "KOSDAQ")
DOCUMENT_SELECTION_POLICY_ID = "all-listed-disclosures-no-performance-filter/v1"


class CorpusPlanningError(ValueError):
    """A corpus scope or budget is incomplete, outcome-dependent, or inconsistent."""


class CorpusCollectionBudget(Protocol):
    maximum_dart_index_pages: int
    maximum_disclosures: int
    maximum_document_requests: int
    maximum_fsc_weekdays: int
    maximum_external_requests: int
    maximum_raw_bytes: int


class CorpusCollectionPlan(Protocol):
    """Narrow interface shared by the full corpus and bounded IRVS plans."""

    plan_id: str
    disclosure_start: date
    disclosure_end: date
    market_start: date
    market_end: date
    budget: CorpusCollectionBudget

    def dart_queries(self) -> tuple[DartQueryPlan, ...]: ...

    def fsc_dates(self) -> tuple[FscDatePlan, ...]: ...

    def select_disclosures(
        self, records: Sequence[DisclosureRecord]
    ) -> tuple[DisclosureRecord, ...]: ...


class CorpusSplitName(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    SEALED_TEST = "sealed_test"


@dataclass(frozen=True, slots=True)
class CorpusSplitPeriod:
    name: CorpusSplitName
    start_date: date
    end_date: date

    def __post_init__(self) -> None:
        if self.start_date > self.end_date:
            raise CorpusPlanningError("Corpus split start cannot follow its end")


@dataclass(frozen=True, slots=True)
class CollectionBudgetV1:
    """Hard abort limits; they never select a high-performing subset."""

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
            raise CorpusPlanningError("Every corpus collection budget must be positive")
        if self.maximum_document_requests < self.maximum_disclosures:
            raise CorpusPlanningError(
                "Document request budget must cover every admitted disclosure"
            )


@dataclass(frozen=True, slots=True)
class DartQueryPlan:
    start_date: date
    end_date: date
    corporate_class: str

    @property
    def query_id(self) -> str:
        return hashlib.sha256(
            _canonical_json(
                {
                    "start_date": self.start_date.isoformat(),
                    "end_date": self.end_date.isoformat(),
                    "corporate_class": self.corporate_class,
                    "last_reprt_at": "N",
                    "page_count": 100,
                }
            )
        ).hexdigest()


@dataclass(frozen=True, slots=True)
class FscDatePlan:
    observed_on: date

    @property
    def date_id(self) -> str:
        return hashlib.sha256(
            _canonical_json(
                {
                    "observed_on": self.observed_on.isoformat(),
                    "markets": list(CORPUS_FSC_MARKETS),
                }
            )
        ).hexdigest()


@dataclass(frozen=True, slots=True)
class CorpusPlanV1:
    """Chronological universe/split/budget fixed before collection or fitting."""

    train: CorpusSplitPeriod
    validation: CorpusSplitPeriod
    sealed_test: CorpusSplitPeriod
    market_start: date
    market_end: date
    budget: CollectionBudgetV1
    minimum_train_examples: int
    minimum_validation_examples: int
    minimum_test_examples: int
    maximum_dart_query_days: int = 92
    lookback_sessions: int = 60
    horizons: tuple[int, ...] = (1, 3, 5)
    seed: int = 1729
    corporate_classes: tuple[str, ...] = field(
        default=CORPUS_CORPORATE_CLASSES, init=False
    )
    fsc_markets: tuple[str, ...] = field(default=CORPUS_FSC_MARKETS, init=False)
    document_selection_policy_id: str = field(
        default=DOCUMENT_SELECTION_POLICY_ID, init=False
    )
    sealed_test_hidden_during_selection: bool = field(default=True, init=False)
    schema_version: int = field(default=CORPUS_PLAN_SCHEMA_VERSION, init=False)

    def __post_init__(self) -> None:
        if self.train.name is not CorpusSplitName.TRAIN:
            raise CorpusPlanningError("Train period has the wrong split name")
        if self.validation.name is not CorpusSplitName.VALIDATION:
            raise CorpusPlanningError("Validation period has the wrong split name")
        if self.sealed_test.name is not CorpusSplitName.SEALED_TEST:
            raise CorpusPlanningError("Test period must be explicitly sealed")
        if self.train.end_date >= self.validation.start_date:
            raise CorpusPlanningError("Train and validation periods overlap or reverse")
        if self.validation.end_date >= self.sealed_test.start_date:
            raise CorpusPlanningError("Validation and sealed-test periods overlap or reverse")
        if self.market_start >= self.train.start_date or self.market_end <= self.sealed_test.end_date:
            raise CorpusPlanningError(
                "Market coverage must extend before train and beyond sealed test"
            )
        if self.market_start.weekday() >= 5 or self.market_end.weekday() >= 5:
            raise CorpusPlanningError(
                "Market coverage endpoints must be weekdays represented in the FSC plan"
            )
        counts = (
            self.minimum_train_examples,
            self.minimum_validation_examples,
            self.minimum_test_examples,
            self.lookback_sessions,
        )
        if any(type(value) is not int or value <= 0 for value in counts):
            raise CorpusPlanningError("Corpus minimum counts/lookback must be positive")
        if not 1 <= self.maximum_dart_query_days <= 92:
            raise CorpusPlanningError("DART query batches must contain 1..92 days")
        if self.seed < 0:
            raise CorpusPlanningError("Corpus seed cannot be negative")
        if tuple(sorted(set(self.horizons))) != self.horizons or any(
            value <= 0 for value in self.horizons
        ):
            raise CorpusPlanningError("Corpus horizons must be sorted unique positives")
        query_count = len(self.dart_queries())
        fsc_count = len(self.fsc_dates())
        if self.budget.maximum_dart_index_pages < query_count:
            raise CorpusPlanningError(
                "DART page budget cannot cover even the first page of each query"
            )
        if self.budget.maximum_fsc_weekdays < fsc_count:
            raise CorpusPlanningError("FSC weekday budget is below the planned date count")
        request_upper_bound = (
            self.budget.maximum_dart_index_pages
            + self.budget.maximum_document_requests
            + len(CORPUS_FSC_MARKETS) * fsc_count
        )
        if self.budget.maximum_external_requests < request_upper_bound:
            raise CorpusPlanningError(
                "External request budget is below the declared component maxima"
            )

    @property
    def disclosure_start(self) -> date:
        return self.train.start_date

    @property
    def disclosure_end(self) -> date:
        return self.sealed_test.end_date

    def dart_queries(self) -> tuple[DartQueryPlan, ...]:
        queries: list[DartQueryPlan] = []
        for corporate_class in self.corporate_classes:
            current = self.disclosure_start
            while current <= self.disclosure_end:
                end = min(
                    current + timedelta(days=self.maximum_dart_query_days - 1),
                    self.disclosure_end,
                )
                queries.append(
                    DartQueryPlan(
                        start_date=current,
                        end_date=end,
                        corporate_class=corporate_class,
                    )
                )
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
                values.append(FscDatePlan(observed_on=current))
            current += timedelta(days=1)
        return tuple(values)

    def select_disclosures(
        self, records: Sequence[DisclosureRecord]
    ) -> tuple[DisclosureRecord, ...]:
        """The research-MVP contract admits every indexed disclosure."""

        return tuple(sorted(records, key=lambda item: item.rcept_no))

    def to_mapping(self, *, include_plan_id: bool = True) -> dict[str, object]:
        mapping: dict[str, object] = {
            "schema_version": self.schema_version,
            "train": _period_mapping(self.train),
            "validation": _period_mapping(self.validation),
            "sealed_test": _period_mapping(self.sealed_test),
            "market_start": self.market_start.isoformat(),
            "market_end": self.market_end.isoformat(),
            "budget": {
                "maximum_dart_index_pages": self.budget.maximum_dart_index_pages,
                "maximum_disclosures": self.budget.maximum_disclosures,
                "maximum_document_requests": self.budget.maximum_document_requests,
                "maximum_fsc_weekdays": self.budget.maximum_fsc_weekdays,
                "maximum_external_requests": self.budget.maximum_external_requests,
                "maximum_raw_bytes": self.budget.maximum_raw_bytes,
            },
            "minimum_train_examples": self.minimum_train_examples,
            "minimum_validation_examples": self.minimum_validation_examples,
            "minimum_test_examples": self.minimum_test_examples,
            "maximum_dart_query_days": self.maximum_dart_query_days,
            "lookback_sessions": self.lookback_sessions,
            "horizons": list(self.horizons),
            "seed": self.seed,
            "corporate_classes": list(self.corporate_classes),
            "fsc_markets": list(self.fsc_markets),
            "document_selection_policy_id": self.document_selection_policy_id,
            "sealed_test_hidden_during_selection": True,
        }
        if include_plan_id:
            mapping["plan_id"] = self.plan_id
        return mapping

    @property
    def plan_id(self) -> str:
        return hashlib.sha256(self.canonical_bytes(include_plan_id=False)).hexdigest()

    def canonical_bytes(self, *, include_plan_id: bool = True) -> bytes:
        return _canonical_json(self.to_mapping(include_plan_id=include_plan_id))

    @classmethod
    def from_bytes(cls, content: bytes) -> CorpusPlanV1:
        try:
            value = json.loads(
                content.decode("utf-8"),
                object_pairs_hook=_unique_object,
                parse_float=_reject_float,
                parse_constant=_reject_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise CorpusPlanningError("Corpus plan is not strict UTF-8 JSON") from error
        if not isinstance(value, dict):
            raise CorpusPlanningError("Corpus plan must be a JSON object")
        return cls.from_mapping(value)

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> CorpusPlanV1:
        expected = {
            "schema_version",
            "train",
            "validation",
            "sealed_test",
            "market_start",
            "market_end",
            "budget",
            "minimum_train_examples",
            "minimum_validation_examples",
            "minimum_test_examples",
            "maximum_dart_query_days",
            "lookback_sessions",
            "horizons",
            "seed",
            "corporate_classes",
            "fsc_markets",
            "document_selection_policy_id",
            "sealed_test_hidden_during_selection",
            "plan_id",
        }
        if set(value) != expected or value["schema_version"] != CORPUS_PLAN_SCHEMA_VERSION:
            raise CorpusPlanningError("Corpus plan fields do not match schema v1")
        if value["corporate_classes"] != list(CORPUS_CORPORATE_CLASSES):
            raise CorpusPlanningError("Corpus corporate classes differ from the contract")
        if value["fsc_markets"] != list(CORPUS_FSC_MARKETS):
            raise CorpusPlanningError("Corpus FSC markets differ from the contract")
        if value["document_selection_policy_id"] != DOCUMENT_SELECTION_POLICY_ID:
            raise CorpusPlanningError("Corpus document selection policy differs")
        if value["sealed_test_hidden_during_selection"] is not True:
            raise CorpusPlanningError("Corpus sealed test must remain hidden during selection")
        try:
            market_start = date.fromisoformat(_string(value["market_start"]))
            market_end = date.fromisoformat(_string(value["market_end"]))
        except ValueError as error:
            raise CorpusPlanningError("Corpus market dates must be ISO dates") from error
        budget_value = _mapping(value["budget"], "budget")
        budget_expected = {
            "maximum_dart_index_pages",
            "maximum_disclosures",
            "maximum_document_requests",
            "maximum_fsc_weekdays",
            "maximum_external_requests",
            "maximum_raw_bytes",
        }
        if set(budget_value) != budget_expected:
            raise CorpusPlanningError("Corpus budget fields do not match schema v1")
        horizons_value = value["horizons"]
        if not isinstance(horizons_value, list):
            raise CorpusPlanningError("Corpus horizons must be a JSON array")
        plan = cls(
            train=_period_from_mapping(value["train"], CorpusSplitName.TRAIN),
            validation=_period_from_mapping(
                value["validation"], CorpusSplitName.VALIDATION
            ),
            sealed_test=_period_from_mapping(
                value["sealed_test"], CorpusSplitName.SEALED_TEST
            ),
            market_start=market_start,
            market_end=market_end,
            budget=CollectionBudgetV1(
                maximum_dart_index_pages=_integer(
                    budget_value["maximum_dart_index_pages"]
                ),
                maximum_disclosures=_integer(budget_value["maximum_disclosures"]),
                maximum_document_requests=_integer(
                    budget_value["maximum_document_requests"]
                ),
                maximum_fsc_weekdays=_integer(
                    budget_value["maximum_fsc_weekdays"]
                ),
                maximum_external_requests=_integer(
                    budget_value["maximum_external_requests"]
                ),
                maximum_raw_bytes=_integer(budget_value["maximum_raw_bytes"]),
            ),
            minimum_train_examples=_integer(value["minimum_train_examples"]),
            minimum_validation_examples=_integer(
                value["minimum_validation_examples"]
            ),
            minimum_test_examples=_integer(value["minimum_test_examples"]),
            maximum_dart_query_days=_integer(value["maximum_dart_query_days"]),
            lookback_sessions=_integer(value["lookback_sessions"]),
            horizons=tuple(_integer(item) for item in horizons_value),
            seed=_integer(value["seed"]),
        )
        if _string(value["plan_id"]) != plan.plan_id:
            raise CorpusPlanningError("Corpus plan ID does not match its contents")
        return plan


def _period_mapping(period: CorpusSplitPeriod) -> dict[str, str]:
    return {
        "name": period.name.value,
        "start_date": period.start_date.isoformat(),
        "end_date": period.end_date.isoformat(),
    }


def _period_from_mapping(
    value: object, expected_name: CorpusSplitName
) -> CorpusSplitPeriod:
    mapping = _mapping(value, f"{expected_name.value} period")
    if set(mapping) != {"name", "start_date", "end_date"}:
        raise CorpusPlanningError("Corpus split fields do not match schema v1")
    if mapping["name"] != expected_name.value:
        raise CorpusPlanningError("Corpus split name differs from its position")
    try:
        start_date = date.fromisoformat(_string(mapping["start_date"]))
        end_date = date.fromisoformat(_string(mapping["end_date"]))
    except ValueError as error:
        raise CorpusPlanningError("Corpus split dates must be ISO dates") from error
    return CorpusSplitPeriod(expected_name, start_date, end_date)


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise CorpusPlanningError(f"Corpus {name} must be a JSON object")
    return value


def _string(value: object) -> str:
    if not isinstance(value, str):
        raise CorpusPlanningError("Expected a corpus JSON string")
    return value


def _integer(value: object) -> int:
    if type(value) is not int:
        raise CorpusPlanningError("Expected a corpus JSON integer")
    return value


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise CorpusPlanningError(f"Duplicate corpus JSON key: {key}")
        result[key] = value
    return result


def _reject_float(value: str) -> NoReturn:
    raise CorpusPlanningError(f"Floating-point values are forbidden: {value}")


def _reject_constant(value: str) -> NoReturn:
    raise CorpusPlanningError(f"Non-finite values are forbidden: {value}")


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
    ).encode("utf-8")
