"""Feature variance, redundancy, and pose/sensor sensitivity auditing."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


def _normalise_matrix(feature_matrix: Any, names: Sequence[str]) -> NDArray[np.float64]:
    matrix = np.asarray(feature_matrix, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("feature_matrix must be two-dimensional")
    if matrix.shape[1] != len(names):
        raise ValueError("feature_matrix column count must match names")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("feature_matrix must not contain NaN or infinity")
    return matrix


def _spearman_sensitivity(values: NDArray[np.float64], labels: NDArray[np.float64]) -> float:
    if len(values) < 2:
        return 0.0

    def rank(data: NDArray[np.float64]) -> NDArray[np.float64]:
        order = np.argsort(data, kind="stable")
        ranks = np.empty(len(data), dtype=np.float64)
        ranks[order] = np.arange(1, len(data) + 1, dtype=np.float64)
        return ranks

    ranked_values = rank(values)
    ranked_labels = rank(labels)
    value_std = float(np.std(ranked_values))
    label_std = float(np.std(ranked_labels))
    if value_std <= 1e-12 or label_std <= 1e-12:
        return 0.0
    correlation = float(
        np.corrcoef(ranked_values, ranked_labels)[0, 1]
    )
    return abs(correlation) if np.isfinite(correlation) else 0.0


def feature_audit(
    feature_matrix: Any,
    names: Sequence[str],
    pose_labels: Any,
    sensor_labels: Any = None,
    compute_cost: Mapping[str, float] | Sequence[float] | Any = None,
    *,
    epsilon: float = 1e-12,
    sensor_noise_labels: Any = None,
) -> dict[str, Any]:
    """Audit feature stability, redundancy, sensitivity, and computation cost."""

    if sensor_noise_labels is not None and sensor_labels is None:
        sensor_labels = sensor_noise_labels

    matrix = _normalise_matrix(feature_matrix, names)
    name_list = [str(name) for name in names]
    if len(set(name_list)) != len(name_list):
        raise ValueError("Feature names must be unique")

    pose = np.asarray(pose_labels, dtype=np.float64).reshape(-1)
    if len(pose) != len(matrix):
        raise ValueError("pose_labels must contain one label per feature row")
    if not np.all(np.isfinite(pose)):
        raise ValueError("pose_labels must be finite")

    if sensor_labels is None:
        sensor = np.zeros(len(matrix), dtype=np.float64)
    else:
        sensor = np.asarray(sensor_labels, dtype=np.float64).reshape(-1)
        if len(sensor) != len(matrix):
            raise ValueError("sensor labels must contain one label per feature row")
        if not np.all(np.isfinite(sensor)):
            raise ValueError("sensor labels must be finite")

    if compute_cost is None:
        costs = np.ones(len(name_list), dtype=np.float64)
    elif isinstance(compute_cost, Mapping):
        costs = np.asarray(
            [float(compute_cost.get(name, 1.0)) for name in name_list],
            dtype=np.float64,
        )
    else:
        costs = np.asarray(compute_cost, dtype=np.float64).reshape(-1)
        if len(costs) == 1:
            costs = np.full(len(name_list), float(costs[0]))
        elif len(costs) != len(name_list):
            raise ValueError("compute_cost must contain one value per feature")
    if np.any(costs < 0) or not np.all(np.isfinite(costs)):
        raise ValueError("compute_cost values must be finite and non-negative")

    variance = np.var(matrix, axis=0)
    constant = variance <= epsilon

    with np.errstate(divide="ignore", invalid="ignore"):
        correlation = np.corrcoef(matrix, rowvar=False)
    if correlation.shape == ():
        correlation = np.asarray([[1.0]], dtype=np.float64)
    correlation = np.nan_to_num(
        correlation,
        copy=False,
        nan=0.0,
        posinf=1.0,
        neginf=-1.0,
    )
    np.fill_diagonal(correlation, 1.0)

    clusters: list[list[str]] = []
    ungrouped = set(range(len(name_list)))
    while ungrouped:
        start = min(ungrouped)
        cluster = {
            index
            for index in ungrouped
            if abs(float(correlation[start, index])) >= 1.0 - epsilon
        }
        if len(cluster) > 1:
            clusters.append(sorted(name_list[index] for index in cluster))
        ungrouped -= cluster

    centered = matrix - np.mean(matrix, axis=0)
    covariance = centered.T @ centered
    eigenvalues = np.linalg.eigvalsh(covariance)
    eigenvalues = np.maximum(eigenvalues, epsilon)
    condition_number = float(eigenvalues[-1] / eigenvalues[0])

    pose_sensitivity: list[float] = []
    sensor_sensitivity: list[float] = []
    for column in range(matrix.shape[1]):
        pose_value = _spearman_sensitivity(matrix[:, column], pose)
        pose_sensitivity.append(pose_value)
        sensor_value = _spearman_sensitivity(matrix[:, column], sensor)
        sensor_sensitivity.append(sensor_value)

    audit = {
        "variance": {name: float(value) for name, value in zip(name_list, variance)},
        "constant": {name: bool(value) for name, value in zip(name_list, constant)},
        "correlation": {
            name_list[row]: {
                name_list[column]: float(correlation[row, column])
                for column in range(len(name_list))
            }
            for row in range(len(name_list))
        },
        "correlation_clusters": clusters,
        "condition_number": condition_number,
        "pose_sensitivity": {
            name: float(value)
            for name, value in zip(name_list, pose_sensitivity)
        },
        "sensor_sensitivity": {
            name: float(value)
            for name, value in zip(name_list, sensor_sensitivity)
        },
        "compute_cost": {
            name: float(value)
            for name, value in zip(name_list, costs)
        },
        "names": name_list,
    }
    return audit


def select_features(
    audit: Mapping[str, Any],
    cfg: Any = None,
) -> list[str]:
    """Select a frozen feature list from an audit."""

    names = list(audit.get("names", []))
    if not names:
        return []

    if isinstance(cfg, Mapping):
        selection = cfg.get("selection", cfg)
        if not isinstance(selection, Mapping):
            selection = {}
    else:
        selection = getattr(cfg, "selection", None)
        if selection is None:
            selection = cfg
        if not isinstance(selection, Mapping):
            selection = {
                key: getattr(selection, key)
                for key in (
                    "correlation_threshold",
                    "noise_to_pose_ratio",
                    "variance_epsilon",
                )
                if hasattr(selection, key)
            }

    correlation_threshold = float(
        selection.get(
            "correlation_threshold",
            selection.get("correlation_threshold", 0.95),
        )
        if isinstance(selection, Mapping)
        else 0.95
    )
    noise_to_pose_ratio = float(
        selection.get(
            "noise_to_pose_ratio",
            selection.get("noise_pose_ratio", 1.0),
        )
        if isinstance(selection, Mapping)
        else 1.0
    )

    constant = audit.get("constant", {})
    variance = audit.get("variance", {})
    pose_sensitivity = audit.get("pose_sensitivity", {})
    sensor_sensitivity = audit.get("sensor_sensitivity", {})
    compute_cost = audit.get("compute_cost", {})

    selected = [
        name
        for name in names
        if not bool(constant.get(name, False))
        and float(variance.get(name, 0.0)) > 0.0
    ]

    correlation = audit.get("correlation", {})
    kept: list[str] = []
    for name in selected:
        duplicate = False
        for other in kept:
            rho = abs(float(correlation.get(name, {}).get(other, 0.0)))
            if rho > correlation_threshold:
                if float(compute_cost.get(name, 1e9)) < float(compute_cost.get(other, 1e9)):
                    kept.remove(other)
                    kept.append(name)
                duplicate = True
                break
        if not duplicate:
            kept.append(name)

    selected = [
        name
        for name in kept
        if float(sensor_sensitivity.get(name, 0.0))
        <= noise_to_pose_ratio * float(pose_sensitivity.get(name, 0.0))
    ]
    return selected


def write_feature_selection(
    path: str | Path,
    selected_names: Sequence[str],
) -> Path:
    """Freeze selected feature names into a YAML-compatible JSON file."""

    output = Path(path)
    if output.suffix.lower() != ".yaml":
        output = output.with_suffix(".yaml")
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = ["selected_features:"]
    lines.extend(f"  - {name}" for name in selected_names)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def write_audit_report(
    path: str | Path,
    audit: Mapping[str, Any],
) -> Path:
    """Write a JSON audit report."""

    output = Path(path)
    if output.suffix.lower() != ".json":
        output = output.with_suffix(".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(audit, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output


freeze_selected_features = write_feature_selection


__all__ = [
    "feature_audit",
    "select_features",
    "write_feature_selection",
    "freeze_selected_features",
    "write_audit_report",
]