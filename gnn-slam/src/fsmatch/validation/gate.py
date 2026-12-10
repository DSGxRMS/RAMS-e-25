"""Representation gate: fixed, predeclared thresholds and pass/fail report."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import pandas as pd
except ImportError as exc:  # pragma: no cover
    raise ImportError("pandas is required for the representation gate") from exc


GATE_REPORT_PATH = "reports/gate_representation.md"

DEFAULT_THRESHOLDS = {
    "identical_max_distance": 0.05,
    "min_monotonicity": 0.70,
    "min_separability_ratio": 1.50,
    "max_seed_variance": 0.05,
    "min_aux_gain": 0.00,
}


@dataclass
class GateReport:
    """Pass/fail table and process exit status for the representation gate."""

    table: pd.DataFrame
    thresholds: dict[str, float]
    report_path: str | Path = GATE_REPORT_PATH

    @property
    def passed(self) -> bool:
        if "passed" not in self.table:
            return False
        return bool(self.table["passed"].all())

    @property
    def all_passed(self) -> bool:
        return self.passed

    @property
    def exit_code(self) -> int:
        return 0 if self.passed else 1

    @property
    def rows(self) -> pd.DataFrame:
        return self.table

    def to_markdown(self) -> str:
        header = "# Representation Gate\n\n"
        threshold_lines = ["## Thresholds\n"]
        for name in sorted(self.thresholds):
            threshold_lines.append(f"- `{name}`: {float(self.thresholds[name]):.6g}")
        columns = list(self.table.columns)
        table_lines = [
            "| " + " | ".join(str(column) for column in columns) + " |",
            "| " + " | ".join("---" for _ in columns) + " |",
        ]
        for _, row in self.table.iterrows():
            rendered = []
            for column in columns:
                value = row[column]
                if isinstance(value, (float, np.floating)):
                    rendered.append(f"{float(value):.6g}")
                elif isinstance(value, (bool, np.bool_)):
                    rendered.append("PASS" if bool(value) else "FAIL")
                else:
                    rendered.append(str(value).replace("|", "\\|"))
            table_lines.append("| " + " | ".join(rendered) + " |")
        table = "\n".join(table_lines)
        summary = "\n## Result\n\n"
        summary += "**PASS**\n" if self.passed else "**FAIL**\n"
        return header + "\n".join(threshold_lines) + "\n\n## Pass/Fail Table\n\n" + table + summary

    def write(self, path: str | Path | None = None) -> Path:
        output = Path(path or self.report_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(self.to_markdown() + "\n", encoding="utf-8")
        return output

    def __bool__(self) -> bool:
        return self.passed


def _threshold_values(thresholds: Any) -> dict[str, float]:
    if thresholds is None:
        values = dict(DEFAULT_THRESHOLDS)
    elif isinstance(thresholds, Mapping):
        values = dict(thresholds)
    else:
        values = {}
        for name in DEFAULT_THRESHOLDS:
            value = getattr(thresholds, name, None)
            if value is not None:
                values[name] = value

    aliases = {
        "max_identical_distance": "identical_max_distance",
        "identical_distance": "identical_max_distance",
        "monotonicity": "min_monotonicity",
        "separability_ratio": "min_separability_ratio",
        "seed_variance": "max_seed_variance",
        "seed_consistency": "max_seed_variance",
        "aux_gain": "min_aux_gain",
    }
    for alias, canonical in aliases.items():
        if canonical not in values and alias in values:
            values[canonical] = values[alias]

    result = dict(DEFAULT_THRESHOLDS)
    result.update(values)
    for name, value in result.items():
        try:
            result[name] = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"threshold {name} must be numeric") from exc
        if not np.isfinite(result[name]):
            raise ValueError(f"threshold {name} must be finite")
    return result


def _as_dataframe(results: Any) -> pd.DataFrame:
    if isinstance(results, pd.DataFrame):
        return results.copy()
    if isinstance(results, Mapping):
        return pd.DataFrame([results]) if not any(
            isinstance(value, (list, tuple, np.ndarray, pd.Series))
            for value in results.values()
        ) else pd.DataFrame(results)
    if hasattr(results, "to_dict"):
        return pd.DataFrame(results.to_dict())
    raise TypeError("results must be a DataFrame or mapping")


def _metric(frame: pd.DataFrame, names: Sequence[str], default: float = 0.0) -> float:
    for name in names:
        if name in frame:
            series = pd.to_numeric(frame[name], errors="coerce").dropna()
            if len(series):
                return float(series.mean())
    if len(frame) == 1:
        row = frame.iloc[0].to_dict()
        for name in names:
            if name in row:
                value = row[name]
                if isinstance(value, Mapping):
                    for key in (
                        name,
                        name.replace("metric_", ""),
                        "value",
                        "mean",
                    ):
                        if key in value:
                            return float(value[key])
                try:
                    return float(value)
                except (TypeError, ValueError):
                    pass
    return default


def _nested_metric(results: Mapping[str, Any], names: Sequence[str]) -> float:
    for name in names:
        if name in results:
            value = results[name]
            if isinstance(value, Mapping):
                for key in ("value", "mean", "score"):
                    if key in value:
                        return float(value[key])
            return float(value)
    return 0.0


def evaluate_gate(
    results: Any,
    thresholds: Any,
    *,
    report_path: str | Path = GATE_REPORT_PATH,
) -> GateReport:
    """Evaluate the five predeclared representation-gate questions."""

    threshold_values = _threshold_values(thresholds)

    if isinstance(results, Mapping) and "table" in results:
        frame = _as_dataframe(results["table"])
    else:
        frame = _as_dataframe(results)

    mapping = results if isinstance(results, Mapping) else {}

    identical = _metric(
        frame,
        ("identical_distance", "identical_max_distance", "descriptor_identical_distance"),
        default=_nested_metric(mapping, ("identical_distance",)),
    )
    longitudinal = _metric(
        frame,
        (
            "monotonicity_longitudinal",
            "monotonicity",
            "monotonicity_score",
            "descriptor_monotonicity",
        ),
        default=_nested_metric(mapping, ("monotonicity", "monotonicity_score")),
    )
    lateral = _metric(
        frame,
        ("monotonicity_lateral",),
        default=longitudinal,
    )
    yaw = _metric(
        frame,
        ("monotonicity_yaw",),
        default=longitudinal,
    )
    combined = _metric(
        frame,
        ("monotonicity_combined",),
        default=longitudinal,
    )
    sweep_monotonicity = float(
        np.mean([longitudinal, lateral, yaw, combined])
    )

    separability = _metric(
        frame,
        ("separability_ratio", "separability"),
        default=_nested_metric(mapping, ("separability_ratio", "separability")),
    )
    seed_variance = _metric(
        frame,
        ("seed_variance", "seed_consistency", "seed_consistency_variance"),
        default=_nested_metric(mapping, ("seed_variance", "seed_consistency")),
    )
    aux_gain_value = _metric(
        frame,
        ("aux_gain", "monotonicity_gain", "separability_gain"),
        default=_nested_metric(mapping, ("aux_gain",)),
    )

    gate_rows = [
        {
            "question": "1. Are identical scenes stable?",
            "metric": "identical graph distance",
            "value": identical,
            "threshold": f"<= {threshold_values['identical_max_distance']:.6g}",
            "passed": identical <= threshold_values["identical_max_distance"],
        },
        {
            "question": "2. Do longitudinal/lateral/yaw/combined sweeps remain monotonic?",
            "metric": "mean sweep monotonicity",
            "value": sweep_monotonicity,
            "threshold": f">= {threshold_values['min_monotonicity']:.6g}",
            "passed": sweep_monotonicity >= threshold_values["min_monotonicity"],
        },
        {
            "question": "3. Is the smallest meaningful pose error separable from noise?",
            "metric": "separability ratio",
            "value": separability,
            "threshold": f">= {threshold_values['min_separability_ratio']:.6g}",
            "passed": separability >= threshold_values["min_separability_ratio"],
        },
        {
            "question": "4. Is performance consistent across sampling seeds?",
            "metric": "seed variance",
            "value": seed_variance,
            "threshold": f"<= {threshold_values['max_seed_variance']:.6g}",
            "passed": seed_variance <= threshold_values["max_seed_variance"],
        },
        {
            "question": "5. Do AUX nodes and primary paths improve the representation?",
            "metric": "AUX gain",
            "value": aux_gain_value,
            "threshold": f">= {threshold_values['min_aux_gain']:.6g}",
            "passed": aux_gain_value >= threshold_values["min_aux_gain"],
        },
    ]
    table = pd.DataFrame(gate_rows)
    report = GateReport(table=table, thresholds=threshold_values, report_path=report_path)
    report.write(report_path)
    return report


def write_gate_report(report: GateReport, path: str | Path = GATE_REPORT_PATH) -> Path:
    return report.write(path)


def gate_exit_code(report: GateReport) -> int:
    return report.exit_code


__all__ = [
    "GateReport",
    "DEFAULT_THRESHOLDS",
    "GATE_REPORT_PATH",
    "evaluate_gate",
    "write_gate_report",
    "gate_exit_code",
]