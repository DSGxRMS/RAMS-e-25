"""Generate a final Markdown report and metric figures."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from fsmatch.viz.report_figures import save_figure


def _metric_summary(arm: Mapping[str, Any], metric: str) -> Mapping[str, Any] | None:
    metrics = arm.get("metrics", {})
    if not isinstance(metrics, Mapping):
        return None
    value = metrics.get(metric)
    return value if isinstance(value, Mapping) else None


def _confidence_interval(summary: Mapping[str, Any] | None) -> tuple[float, float] | None:
    if summary is None:
        return None
    interval = summary.get("ci", summary.get("confidence_interval"))
    if not isinstance(interval, Sequence) or isinstance(interval, (str, bytes)) or len(interval) != 2:
        return None
    lower, upper = float(interval[0]), float(interval[1])
    if not np.isfinite(lower) or not np.isfinite(upper) or lower > upper:
        raise ValueError("confidence intervals must be finite ordered pairs")
    return lower, upper


def _failed_items(
    values: Mapping[str, Any] | Sequence[Any] | None,
    label: str,
) -> list[str]:
    if values is None:
        return []
    failed = []

    def visit(name: str, result: Any) -> None:
        if isinstance(result, Mapping):
            indicators = {"passed", "ok", "success", "status"}
            if indicators.intersection(result):
                passed = result.get("passed", result.get("ok", result.get("success")))
                status = str(result.get("status", "")).lower()
                if passed is False or status in {"failed", "fail", "error"}:
                    detail = result.get(
                        "message",
                        result.get("reason", result.get("description", "")),
                    )
                    failed.append(
                        f"{label} `{name}` failed"
                        + (f": {detail}" if detail else "")
                    )
                return
            for child_name, child in result.items():
                if child_name not in {
                    "summary",
                    "passed",
                    "complete",
                    "report_path",
                    "context",
                }:
                    visit(f"{name}.{child_name}" if name else str(child_name), child)
        elif result is False and name not in {"passed", "complete"}:
            failed.append(f"{label} `{name}` failed")

    if isinstance(values, Mapping):
        for name, result in values.items():
            if name not in {"summary", "passed", "complete", "report_path", "context"}:
                visit(str(name), result)
    else:
        for index, result in enumerate(values):
            visit(str(index), result)
    return failed


def generate_report(
    results: Mapping[str, Any],
    output_dir: str | Path = "reports",
    *,
    baseline: str = "cone_only",
    comparison_metric: str = "top1",
    gates: Mapping[str, Any] | Sequence[Any] | None = None,
    checks: Mapping[str, Any] | Sequence[Any] | None = None,
) -> Path:
    """Write ``final_report.md`` and figures from measured ablation results."""

    arms = results.get("arms")
    if not isinstance(arms, Sequence) or isinstance(arms, (str, bytes)):
        raise ValueError("results must contain an arms sequence")
    if not all(isinstance(arm, Mapping) for arm in arms):
        raise ValueError("each arm result must be a mapping")
    if gates is None:
        gates = results.get("gates")
    if checks is None:
        checks = results.get("checks")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    arm_by_name = {str(arm.get("name", "")): arm for arm in arms}
    baseline_arm = arm_by_name.get(baseline)
    baseline_ci = (
        _confidence_interval(_metric_summary(baseline_arm, comparison_metric))
        if baseline_arm is not None
        else None
    )

    overlapping = []
    unassessable = []
    if baseline_ci is not None:
        for arm in arms:
            name = str(arm.get("name", "unnamed"))
            if name == baseline:
                continue
            interval = _confidence_interval(_metric_summary(arm, comparison_metric))
            if interval is None:
                unassessable.append(name)
            elif max(interval[0], baseline_ci[0]) <= min(interval[1], baseline_ci[1]):
                overlapping.append(name)
    else:
        unassessable = [
            str(arm.get("name", "unnamed"))
            for arm in arms
            if str(arm.get("name", "unnamed")) != baseline
        ]

    failed = _failed_items(gates, "Gate") + _failed_items(checks, "Check")
    lines = [
        "# Final evaluation report",
        "",
        f"Baseline: `{baseline}`. Confidence-interval comparison metric: `{comparison_metric}`.",
        "",
        "## Results",
        "",
        "| Arm | " + comparison_metric + " mean | 95% CI |",
        "| --- | ---: | ---: |",
    ]
    for arm in arms:
        name = str(arm.get("name", "unnamed"))
        summary = _metric_summary(arm, comparison_metric)
        if summary is None or summary.get("mean") is None:
            lines.append(f"| {name} | unavailable | unavailable |")
            continue
        interval = _confidence_interval(summary)
        ci_text = (
            f"[{interval[0]:.4g}, {interval[1]:.4g}]"
            if interval is not None
            else "unavailable"
        )
        lines.append(f"| {name} | {float(summary['mean']):.4g} | {ci_text} |")

    figure_reference = None
    available = [
        (str(arm.get("name", "unnamed")), _metric_summary(arm, comparison_metric))
        for arm in arms
    ]
    available = [
        (name, summary)
        for name, summary in available
        if summary is not None and summary.get("mean") is not None
    ]
    if available:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels = [name for name, _ in available]
        means = [float(summary["mean"]) for _, summary in available]
        errors = []
        has_intervals = True
        for _, summary in available:
            interval = _confidence_interval(summary)
            if interval is None:
                has_intervals = False
                break
            mean = float(summary["mean"])
            errors.append([max(0.0, mean - interval[0]), max(0.0, interval[1] - mean)])
        figure, axis = plt.subplots(figsize=(max(6, len(labels) * 1.2), 4))
        axis.bar(
            labels,
            means,
            yerr=np.asarray(errors).T if has_intervals else None,
            capsize=3,
        )
        axis.set_ylabel(comparison_metric)
        axis.set_title("Ablation comparison")
        axis.tick_params(axis="x", labelrotation=25)
        figure.tight_layout()
        figure_path = save_figure(figure, output / "ablation_comparison.png")
        plt.close(figure)
        figure_reference = figure_path.name

    lines.extend(["", "## Negative or inconclusive results", ""])
    if overlapping:
        lines.append(
            "Arms whose confidence intervals overlap the simpler baseline "
            f"`{baseline}` for `{comparison_metric}`: "
            + ", ".join(f"`{name}`" for name in overlapping)
            + "."
        )
    elif baseline_ci is None:
        lines.append(
            f"Cannot determine confidence-interval overlap: baseline `{baseline}` "
            f"or its `{comparison_metric}` interval is unavailable."
        )
    elif not overlapping:
        lines.append(
            f"No non-baseline arm has an available `{comparison_metric}` confidence "
            f"interval overlapping `{baseline}`."
        )
    if unassessable:
        lines.append(
            "Arms without an assessable confidence interval: "
            + ", ".join(f"`{name}`" for name in unassessable)
            + "."
        )

    if failed:
        lines.extend(["", "Failed gates or checks:"])
        lines.extend(f"- {item}" for item in failed)
    else:
        lines.extend(["", "No failed gates or checks were provided or identified."])

    if figure_reference is not None:
        lines.extend(["", "## Figures", "", f"![Ablation comparison]({figure_reference})"])

    report_path = output / "final_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


__all__ = ["generate_report"]