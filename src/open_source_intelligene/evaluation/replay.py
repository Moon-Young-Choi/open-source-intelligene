"""Deterministic constrained long-only replay over already executable labels."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .splits import EvaluationContractError


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class ReplayPolicy:
    """Transparent baseline constraints, fixed before sealed-test replay."""

    gross_capital: float
    maximum_names: int
    maximum_position_fraction: float
    maximum_turnover_participation: float
    entry_fee_bps: float
    exit_fee_bps: float
    slippage_bps_each_way: float
    square_root_impact_coefficient: float

    def __post_init__(self) -> None:
        if self.gross_capital <= 0 or self.maximum_names <= 0:
            raise EvaluationContractError("Replay capital and name count must be positive")
        if not 0 < self.maximum_position_fraction <= 1:
            raise EvaluationContractError("Maximum position fraction must lie in (0, 1]")
        if not 0 < self.maximum_turnover_participation <= 1:
            raise EvaluationContractError("Participation limit must lie in (0, 1]")
        costs = (
            self.entry_fee_bps,
            self.exit_fee_bps,
            self.slippage_bps_each_way,
            self.square_root_impact_coefficient,
        )
        if any(value < 0 or not math.isfinite(value) for value in costs):
            raise EvaluationContractError("Replay costs must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class ReplayForecast:
    observation_id: str
    entry_session_index: int
    exit_session_index: int
    expected_return: float
    actual_return: float
    entry_turnover_krw: float
    tradable: bool

    def __post_init__(self) -> None:
        if not _SHA256.fullmatch(self.observation_id):
            raise EvaluationContractError("Replay observation ID must be SHA-256")
        if self.entry_session_index < 0 or self.exit_session_index <= self.entry_session_index:
            raise EvaluationContractError("Replay entry/exit order is invalid")
        values = (self.expected_return, self.actual_return, self.entry_turnover_krw)
        if any(not math.isfinite(value) for value in values):
            raise EvaluationContractError("Replay values must be finite")
        if self.entry_turnover_krw <= 0:
            raise EvaluationContractError("Replay turnover must be positive")


@dataclass(frozen=True, slots=True)
class ReplayTrade:
    observation_id: str
    entry_session_index: int
    exit_session_index: int
    position_krw: float
    gross_pnl_krw: float
    cost_krw: float
    net_pnl_krw: float
    participation: float


@dataclass(frozen=True, slots=True)
class ReplaySummary:
    trades: tuple[ReplayTrade, ...]
    excluded_untradable: int
    excluded_nonpositive_score: int
    excluded_rank_capacity: int
    gross_pnl_krw: float
    total_cost_krw: float
    net_pnl_krw: float
    deployed_capital_krw: float


def run_long_only_replay(
    forecasts: tuple[ReplayForecast, ...],
    policy: ReplayPolicy,
) -> ReplaySummary:
    """Select positive scores per entry session and apply explicit costs/capacity."""

    if not forecasts:
        raise EvaluationContractError("Replay requires forecasts")
    if len({forecast.observation_id for forecast in forecasts}) != len(forecasts):
        raise EvaluationContractError("Replay forecast observations must be unique")
    grouped: dict[int, list[ReplayForecast]] = {}
    excluded_untradable = 0
    excluded_nonpositive = 0
    for forecast in forecasts:
        if not forecast.tradable:
            excluded_untradable += 1
        elif forecast.expected_return <= 0:
            excluded_nonpositive += 1
        else:
            grouped.setdefault(forecast.entry_session_index, []).append(forecast)

    trades: list[ReplayTrade] = []
    excluded_rank = 0
    target_position = min(
        policy.gross_capital / policy.maximum_names,
        policy.gross_capital * policy.maximum_position_fraction,
    )
    for entry_session, candidates in sorted(grouped.items()):
        ranked = sorted(
            candidates,
            key=lambda item: (-item.expected_return, item.observation_id),
        )
        selected = ranked[: policy.maximum_names]
        excluded_rank += len(ranked) - len(selected)
        for forecast in selected:
            capacity = forecast.entry_turnover_krw * policy.maximum_turnover_participation
            position = min(target_position, capacity)
            participation = position / forecast.entry_turnover_krw
            linear_rate = (
                policy.entry_fee_bps
                + policy.exit_fee_bps
                + 2 * policy.slippage_bps_each_way
            ) / 10_000
            impact_rate = 2 * policy.square_root_impact_coefficient * math.sqrt(participation)
            cost = position * (linear_rate + impact_rate)
            gross_pnl = position * forecast.actual_return
            trades.append(
                ReplayTrade(
                    observation_id=forecast.observation_id,
                    entry_session_index=entry_session,
                    exit_session_index=forecast.exit_session_index,
                    position_krw=position,
                    gross_pnl_krw=gross_pnl,
                    cost_krw=cost,
                    net_pnl_krw=gross_pnl - cost,
                    participation=participation,
                )
            )
    return ReplaySummary(
        trades=tuple(trades),
        excluded_untradable=excluded_untradable,
        excluded_nonpositive_score=excluded_nonpositive,
        excluded_rank_capacity=excluded_rank,
        gross_pnl_krw=sum(trade.gross_pnl_krw for trade in trades),
        total_cost_krw=sum(trade.cost_krw for trade in trades),
        net_pnl_krw=sum(trade.net_pnl_krw for trade in trades),
        deployed_capital_krw=sum(trade.position_krw for trade in trades),
    )
