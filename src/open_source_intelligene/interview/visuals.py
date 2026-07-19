"""Deterministic dependency-free SVGs for the bounded IRVS-5 result."""

from __future__ import annotations

import html
import math
from dataclasses import dataclass
from pathlib import Path

from .evaluation import (
    IRVS5_HORIZONS,
    ForecastMethod,
    ForecastPartition,
    InterviewEvaluationError,
    JointForecastObservation,
    PartitionEvaluation,
    TrainBaselineFit,
    _INTERVAL_RADIUS,
)


_METHOD_LABELS = {
    ForecastMethod.MODEL: "Model",
    ForecastMethod.ZERO_RETURN: "Zero return",
    ForecastMethod.TRAIN_HISTORICAL_MEAN: "Train historical mean",
}
_METHOD_COLORS = {
    ForecastMethod.MODEL: "#2463eb",
    ForecastMethod.ZERO_RETURN: "#6b7280",
    ForecastMethod.TRAIN_HISTORICAL_MEAN: "#d97706",
}
_METRIC_FIELDS = {
    "marginal_gaussian_nll",
    "gaussian_crps",
    "mae",
    "direction_accuracy",
    "interval_coverage_80",
}


def _number(value: float) -> str:
    if not math.isfinite(value):
        raise InterviewEvaluationError("SVG coordinates must be finite")
    if abs(value) < 0.0000005:
        value = 0.0
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text or "0"


def _svg_document(width: int, height: int, body: list[str]) -> bytes:
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        *body,
        "</svg>",
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


@dataclass(frozen=True, slots=True)
class LossCurvePoint:
    epoch: int
    train_loss: float
    validation_loss: float

    def __post_init__(self) -> None:
        if type(self.epoch) is not int or self.epoch < 0:
            raise InterviewEvaluationError("Loss epoch must be a nonnegative integer")
        if not math.isfinite(self.train_loss) or not math.isfinite(self.validation_loss):
            raise InterviewEvaluationError("Loss values must be finite")


def loss_curve_svg(points: tuple[LossCurvePoint, ...]) -> bytes:
    if not points:
        raise InterviewEvaluationError("Loss curve requires at least one epoch")
    ordered = tuple(sorted(points, key=lambda item: item.epoch))
    if len({item.epoch for item in ordered}) != len(ordered):
        raise InterviewEvaluationError("Loss curve repeats an epoch")
    width, height = 720, 360
    left, right, top, bottom = 70.0, 30.0, 45.0, 55.0
    plot_width = width - left - right
    plot_height = height - top - bottom
    values = [value for item in ordered for value in (item.train_loss, item.validation_loss)]
    minimum, maximum = min(values), max(values)
    if minimum == maximum:
        minimum -= 0.5
        maximum += 0.5
    padding = (maximum - minimum) * 0.08
    minimum -= padding
    maximum += padding
    first_epoch, last_epoch = ordered[0].epoch, ordered[-1].epoch

    def x(epoch: int) -> float:
        if first_epoch == last_epoch:
            return left + plot_width / 2.0
        return left + (epoch - first_epoch) * plot_width / (last_epoch - first_epoch)

    def y(value: float) -> float:
        return top + (maximum - value) * plot_height / (maximum - minimum)

    train_points = " ".join(
        f"{_number(x(item.epoch))},{_number(y(item.train_loss))}" for item in ordered
    )
    validation_points = " ".join(
        f"{_number(x(item.epoch))},{_number(y(item.validation_loss))}" for item in ordered
    )
    body = [
        '<title>IRVS-5 loss curve</title>',
        '<text x="360" y="25" text-anchor="middle" font-family="sans-serif" '
        'font-size="16">Loss by epoch</text>',
        f'<line x1="{_number(left)}" y1="{_number(top)}" x2="{_number(left)}" '
        f'y2="{_number(top + plot_height)}" stroke="#111827"/>',
        f'<line x1="{_number(left)}" y1="{_number(top + plot_height)}" '
        f'x2="{_number(left + plot_width)}" y2="{_number(top + plot_height)}" '
        'stroke="#111827"/>',
        f'<polyline points="{train_points}" fill="none" stroke="#2463eb" '
        'stroke-width="2"/>',
        f'<polyline points="{validation_points}" fill="none" stroke="#d97706" '
        'stroke-width="2"/>',
        '<line x1="505" y1="25" x2="525" y2="25" stroke="#2463eb" stroke-width="2"/>',
        '<text x="530" y="29" font-family="sans-serif" font-size="12">Train</text>',
        '<line x1="590" y1="25" x2="610" y2="25" stroke="#d97706" stroke-width="2"/>',
        '<text x="615" y="29" font-family="sans-serif" font-size="12">Validation</text>',
        '<text x="360" y="345" text-anchor="middle" font-family="sans-serif" '
        'font-size="12">Epoch</text>',
    ]
    for item in ordered:
        body.append(
            f'<circle cx="{_number(x(item.epoch))}" cy="{_number(y(item.train_loss))}" '
            'r="2.5" fill="#2463eb"/>'
        )
        body.append(
            f'<circle cx="{_number(x(item.epoch))}" '
            f'cy="{_number(y(item.validation_loss))}" r="2.5" fill="#d97706"/>'
        )
    return _svg_document(width, height, body)


def metric_comparison_svg(
    result: PartitionEvaluation,
    *,
    metric: str,
) -> bytes:
    if metric not in _METRIC_FIELDS:
        raise InterviewEvaluationError("Unknown IRVS-5 chart metric")
    if result.partition not in {ForecastPartition.VALIDATION, ForecastPartition.TEST}:
        raise InterviewEvaluationError("Metric chart requires validation or test results")
    width, height = 820, 420
    left, right, top, bottom = 75.0, 25.0, 55.0, 70.0
    plot_width = width - left - right
    plot_height = height - top - bottom
    rows = [
        (method.method, item.horizon, float(getattr(item, metric)))
        for method in result.methods
        for item in method.metrics
    ]
    values = [value for _, _, value in rows]
    minimum, maximum = min(0.0, min(values)), max(0.0, max(values))
    if minimum == maximum:
        maximum = minimum + 1.0
    padding = (maximum - minimum) * 0.08
    minimum -= padding
    maximum += padding

    def y(value: float) -> float:
        return top + (maximum - value) * plot_height / (maximum - minimum)

    zero_y = y(0.0)
    group_width = plot_width / len(IRVS5_HORIZONS)
    bar_width = group_width * 0.2
    title = metric.replace("_", " ")
    body = [
        f"<title>{html.escape(result.partition.value)} {html.escape(title)}</title>",
        f'<text x="410" y="28" text-anchor="middle" font-family="sans-serif" '
        f'font-size="16">{html.escape(result.partition.value.title())}: '
        f'{html.escape(title)}</text>',
        f'<line x1="{_number(left)}" y1="{_number(top)}" x2="{_number(left)}" '
        f'y2="{_number(top + plot_height)}" stroke="#111827"/>',
        f'<line x1="{_number(left)}" y1="{_number(zero_y)}" '
        f'x2="{_number(left + plot_width)}" y2="{_number(zero_y)}" stroke="#111827"/>',
    ]
    for horizon_index, horizon in enumerate(IRVS5_HORIZONS):
        center = left + (horizon_index + 0.5) * group_width
        body.append(
            f'<text x="{_number(center)}" y="{height - 42}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="12">Horizon {horizon}</text>'
        )
        for method_index, method in enumerate(ForecastMethod):
            metric_row = result.method(method).metrics[horizon_index]
            value = float(getattr(metric_row, metric))
            bar_x = center + (method_index - 1.0) * bar_width - bar_width * 0.4
            value_y = y(value)
            bar_y = min(value_y, zero_y)
            bar_height = max(abs(zero_y - value_y), 0.5)
            body.append(
                f'<rect x="{_number(bar_x)}" y="{_number(bar_y)}" '
                f'width="{_number(bar_width * 0.8)}" height="{_number(bar_height)}" '
                f'fill="{_METHOD_COLORS[method]}"/>'
            )
    legend_x = 120
    for index, method in enumerate(ForecastMethod):
        x_value = legend_x + index * 225
        body.extend(
            [
                f'<rect x="{x_value}" y="390" width="12" height="12" '
                f'fill="{_METHOD_COLORS[method]}"/>',
                f'<text x="{x_value + 18}" y="401" font-family="sans-serif" '
                f'font-size="12">{html.escape(_METHOD_LABELS[method])}</text>',
            ]
        )
    return _svg_document(width, height, body)


def representative_forecast_intervals_svg(
    observation: JointForecastObservation,
    baselines: TrainBaselineFit,
) -> bytes:
    if observation.partition is ForecastPartition.TRAIN:
        raise InterviewEvaluationError("Representative forecast must be validation or test")
    width, height = 820, 430
    left, right, top, bottom = 155.0, 35.0, 45.0, 35.0
    plot_width = width - left - right
    methods = tuple(ForecastMethod)
    rows: list[tuple[int, ForecastMethod, float, float, float]] = []
    model_scales = observation.model_marginal_scales
    for index, horizon in enumerate(IRVS5_HORIZONS):
        for method in methods:
            if method is ForecastMethod.MODEL:
                mean, scale = observation.model_mean[index], model_scales[index]
            else:
                baseline = baselines.for_method(method)
                mean, scale = baseline.means[index], baseline.scales[index]
            rows.append((horizon, method, mean, scale, observation.actual[index]))
    x_values = [
        value
        for _, _, mean, scale, actual in rows
        for value in (mean - _INTERVAL_RADIUS * scale, mean + _INTERVAL_RADIUS * scale, actual)
    ]
    minimum, maximum = min(x_values), max(x_values)
    if minimum == maximum:
        minimum -= 0.01
        maximum += 0.01
    padding = (maximum - minimum) * 0.08
    minimum -= padding
    maximum += padding

    def x(value: float) -> float:
        return left + (value - minimum) * plot_width / (maximum - minimum)

    body = [
        '<title>Representative IRVS-5 forecast intervals</title>',
        '<text x="410" y="25" text-anchor="middle" font-family="sans-serif" '
        'font-size="16">Representative forecast: 80% intervals</text>',
        f'<line x1="{_number(left)}" y1="{height - bottom}" '
        f'x2="{_number(left + plot_width)}" y2="{height - bottom}" stroke="#111827"/>',
    ]
    row_index = 0
    for horizon_index, horizon in enumerate(IRVS5_HORIZONS):
        group_top = top + horizon_index * 112
        body.append(
            f'<text x="15" y="{_number(group_top + 47)}" font-family="sans-serif" '
            f'font-size="12">Horizon {horizon}</text>'
        )
        actual = observation.actual[horizon_index]
        body.append(
            f'<line x1="{_number(x(actual))}" y1="{_number(group_top)}" '
            f'x2="{_number(x(actual))}" y2="{_number(group_top + 78)}" '
            'stroke="#111827" stroke-dasharray="3 3"/>'
        )
        for method_index, method in enumerate(methods):
            _, _, mean, scale, _ = rows[row_index]
            row_index += 1
            y_value = group_top + 16 + method_index * 25
            lower = mean - _INTERVAL_RADIUS * scale
            upper = mean + _INTERVAL_RADIUS * scale
            body.extend(
                [
                    f'<text x="145" y="{_number(y_value + 4)}" text-anchor="end" '
                    f'font-family="sans-serif" font-size="11">'
                    f'{html.escape(_METHOD_LABELS[method])}</text>',
                    f'<line x1="{_number(x(lower))}" y1="{_number(y_value)}" '
                    f'x2="{_number(x(upper))}" y2="{_number(y_value)}" '
                    f'stroke="{_METHOD_COLORS[method]}" stroke-width="3"/>',
                    f'<circle cx="{_number(x(mean))}" cy="{_number(y_value)}" r="3" '
                    f'fill="{_METHOD_COLORS[method]}"/>',
                ]
            )
    body.append(
        '<text x="410" y="422" text-anchor="middle" font-family="sans-serif" '
        'font-size="12">Return</text>'
    )
    return _svg_document(width, height, body)


@dataclass(frozen=True, slots=True)
class PersistedSvg:
    path: Path
    sha256: str
    byte_count: int


class InterviewSvgWriter:
    """Write fixed-name SVGs without timestamps, IDs, or provider-derived text."""

    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root.expanduser().resolve()

    @staticmethod
    def _put_exact(path: Path, content: bytes) -> PersistedSvg:
        import hashlib

        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if not path.is_file() or path.is_symlink() or path.read_bytes() != content:
                raise InterviewEvaluationError(f"Existing SVG differs: {path.name}")
        else:
            with path.open("xb") as output:
                output.write(content)
        return PersistedSvg(path, hashlib.sha256(content).hexdigest(), len(content))

    def write_loss_curve(self, points: tuple[LossCurvePoint, ...]) -> PersistedSvg:
        return self._put_exact(self.output_root / "loss-curve.svg", loss_curve_svg(points))

    def write_metric_chart(
        self,
        result: PartitionEvaluation,
        *,
        metric: str,
    ) -> PersistedSvg:
        if metric not in _METRIC_FIELDS:
            raise InterviewEvaluationError("Unknown IRVS-5 chart metric")
        name = f"{result.partition.value}-{metric}.svg"
        return self._put_exact(
            self.output_root / name,
            metric_comparison_svg(result, metric=metric),
        )

    def write_representative_intervals(
        self,
        observation: JointForecastObservation,
        baselines: TrainBaselineFit,
    ) -> PersistedSvg:
        return self._put_exact(
            self.output_root / "representative-forecast-intervals.svg",
            representative_forecast_intervals_svg(observation, baselines),
        )
