"""Model-free graph sensitivity and representation-quality metrics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fsmatch.features.node_features import compute_node_features
from fsmatch.features.path_features import compute_path_features
from fsmatch.graph.types import ConstellationGraph, NodeKind


EPSILON = 1e-12


def _graph_data(graph: Any) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], Any]:
    positions = getattr(graph, "positions", None)
    if positions is None:
        positions = getattr(graph, "pos", None)
    if positions is None:
        positions = getattr(graph, "xy", None)
    if positions is None:
        raise ValueError("graph must contain positions, pos, or xy")
    position_array = np.asarray(positions, dtype=np.float64)
    if position_array.size == 0:
        position_array = np.empty((0, 2), dtype=np.float64)
    else:
        position_array = position_array.reshape(-1, 2)
    if not np.all(np.isfinite(position_array)):
        raise ValueError("graph positions must be finite")

    count = len(position_array)
    kinds = getattr(graph, "kind", None)
    cone_types = getattr(graph, "cone_type", None)

    if kinds is None:
        kinds = np.full(count, NodeKind.CONE, dtype=np.int64)
        if count and np.allclose(position_array[0], np.zeros(2)):
            kinds[0] = NodeKind.VEHICLE
    else:
        kinds = np.asarray(kinds, dtype=np.int64).reshape(-1)

    if cone_types is None:
        features = getattr(graph, "x", None)
        if features is not None:
            features = np.asarray(features, dtype=np.float64)
            if features.ndim == 2 and features.shape[1] >= 6:
                cone_types = np.argmax(features[:, 2:6], axis=1)
    if cone_types is None:
        cone_types = np.asarray(
            getattr(graph, "ids", np.full(count, -1, dtype=np.int64)),
            dtype=np.int64,
        ).reshape(-1)
    cone_types = np.asarray(cone_types, dtype=np.int64).reshape(-1)
    if len(kinds) != count:
        kinds = np.full(count, NodeKind.CONE, dtype=np.int64)
    if len(cone_types) != count:
        cone_types = np.full(count, -1, dtype=np.int64)
    return position_array, kinds, cone_types, graph


def _histogram_distance(graph_a: Any, graph_b: Any, bins: int = 16) -> float:
    if bins < 2:
        raise ValueError("bins must be at least 2")
    positions_a, kinds_a, classes_a, graph_a = _graph_data(graph_a)
    positions_b, kinds_b, classes_b, graph_b = _graph_data(graph_b)

    if isinstance(graph_a, ConstellationGraph):
        features_a, _, _ = compute_node_features(graph_a)
    else:
        features_a = np.asarray(getattr(graph_a, "x", positions_a), dtype=np.float64)
    if isinstance(graph_b, ConstellationGraph):
        features_b, _, _ = compute_node_features(graph_b)
    else:
        features_b = np.asarray(getattr(graph_b, "x", positions_b), dtype=np.float64)
    features_a = np.asarray(features_a, dtype=np.float64)
    features_b = np.asarray(features_b, dtype=np.float64)
    if features_a.ndim == 1:
        features_a = features_a[:, None]
    if features_b.ndim == 1:
        features_b = features_b[:, None]
    if features_a.shape[1] != features_b.shape[1]:
        width = min(features_a.shape[1], features_b.shape[1])
        features_a = features_a[:, :width]
        features_b = features_b[:, :width]

    combined = np.vstack((features_a, features_b))
    distances: list[float] = []
    for column in range(combined.shape[1]):
        column_a = features_a[:, column]
        column_b = features_b[:, column]
        minimum = float(np.min(combined[:, column]))
        maximum = float(np.max(combined[:, column]))
        if maximum - minimum <= EPSILON:
            continue
        edges = np.linspace(minimum, maximum, bins + 1)
        hist_a = np.histogram(column_a, bins=edges)[0].astype(np.float64)
        hist_b = np.histogram(column_b, bins=edges)[0].astype(np.float64)
        hist_a /= max(hist_a.sum(), EPSILON)
        hist_b /= max(hist_b.sum(), EPSILON)
        distances.append(float(np.sum(np.abs(hist_a - hist_b)) / 2.0))
    if not distances:
        return 0.0
    return float(np.mean(distances))


def _chamfer_distance(
    graph_a: Any,
    graph_b: Any,
    *,
    colour_constraints: bool = True,
) -> float:
    positions_a, kinds_a, classes_a, _ = _graph_data(graph_a)
    positions_b, kinds_b, classes_b, _ = _graph_data(graph_b)
    if len(positions_a) == 0 and len(positions_b) == 0:
        return 0.0
    if len(positions_a) == 0 or len(positions_b) == 0:
        return float("inf")

    labels_a = kinds_a.astype(np.int64) * 10 + np.where(kinds_a == NodeKind.CONE, classes_a, 0)
    labels_b = kinds_b.astype(np.int64) * 10 + np.where(kinds_b == NodeKind.CONE, classes_b, 0)
    labels_a = labels_a if colour_constraints else np.zeros(len(positions_a), dtype=np.int64)
    labels_b = labels_b if colour_constraints else np.zeros(len(positions_b), dtype=np.int64)

    directed: list[float] = []
    for source_positions, source_labels, target_positions, target_labels in (
        (positions_a, labels_a, positions_b, labels_b),
        (positions_b, labels_b, positions_a, labels_a),
    ):
        for point, label in zip(source_positions, source_labels):
            candidates = target_positions[target_labels == label]
            if len(candidates) == 0:
                candidates = target_positions
                penalty = 10.0
            else:
                penalty = 1.0
            differences = candidates - point
            directed.append(
                float(np.min(np.linalg.norm(differences, axis=1)) * penalty)
            )

    return float(np.mean(directed))


def _wl_distance(graph_a: Any, graph_b: Any, iterations: int = 3) -> float:
    if iterations < 0:
        raise ValueError("iterations must be non-negative")

    def histogram(graph: Any) -> dict[str, int]:
        positions, kinds, classes, source = _graph_data(graph)
        edge_index = getattr(source, "edge_index", np.empty((2, 0), dtype=np.int64))
        edge_index = np.asarray(edge_index, dtype=np.int64)
        if edge_index.size == 0:
            edge_index = np.empty((2, 0), dtype=np.int64)
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            edge_index = np.empty((2, 0), dtype=np.int64)

        neighbours: list[list[int]] = [[] for _ in range(len(positions))]
        for source_id, target_id in edge_index.T:
            source_id, target_id = int(source_id), int(target_id)
            if 0 <= source_id < len(positions) and 0 <= target_id < len(positions):
                neighbours[source_id].append(target_id)

        labels = []
        for index, kind in enumerate(kinds):
            if kind == NodeKind.CONE:
                label = f"cone:{int(classes[index])}"
            elif kind == NodeKind.AUX:
                label = "aux"
            elif kind == NodeKind.VEHICLE:
                label = "vehicle"
            else:
                label = "unknown"
            labels.append(label)

        counts: dict[str, int] = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        for _ in range(iterations):
            updated = []
            for index, label in enumerate(labels):
                neighbour_labels = sorted(labels[neighbour] for neighbour in set(neighbours[index]))
                updated.append(f"{label}|{'/'.join(neighbour_labels)}")
            labels = updated
            counts = {}
            for label in labels:
                counts[label] = counts.get(label, 0) + 1
        return counts

    histogram_a = histogram(graph_a)
    histogram_b = histogram(graph_b)
    keys = set(histogram_a) | set(histogram_b)
    vector_a = np.asarray([histogram_a.get(key, 0) for key in sorted(keys)], dtype=np.float64)
    vector_b = np.asarray([histogram_b.get(key, 0) for key in sorted(keys)], dtype=np.float64)
    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)
    if norm_a <= EPSILON and norm_b <= EPSILON:
        return 0.0
    similarity = float(np.dot(vector_a, vector_b) / (max(norm_a, EPSILON) * max(norm_b, EPSILON)))
    return float(1.0 - similarity)


def _path_distance(graph_a: Any, graph_b: Any) -> float:
    def path_vector(graph: Any) -> NDArray[np.float64]:
        if not isinstance(graph, ConstellationGraph):
            positions = getattr(graph, "positions", getattr(graph, "pos", getattr(graph, "xy", None)))
            kinds = getattr(graph, "kind", None)
            classes = getattr(graph, "cone_type", None)
            if kinds is None or classes is None:
                return np.empty(0, dtype=np.float64)
            graph = ConstellationGraph(
                positions=np.asarray(positions, dtype=np.float64),
                kind=np.asarray(kinds, dtype=np.int64),
                cone_type=np.asarray(classes, dtype=np.int64),
                edge_index=getattr(graph, "edge_index", np.empty((2, 0), dtype=np.int64)),
                primary_paths=getattr(graph, "primary_paths", []),
            )
        vectors = []
        for path in graph.primary_paths:
            values, _, _ = compute_path_features(path, graph)
            vectors.append(values[0])
        if not vectors:
            return np.empty(0, dtype=np.float64)
        return np.mean(np.asarray(vectors, dtype=np.float64), axis=0)

    vector_a = path_vector(graph_a)
    vector_b = path_vector(graph_b)
    if len(vector_a) == 0 and len(vector_b) == 0:
        return 0.0
    if len(vector_a) == 0 or len(vector_b) == 0:
        return 1.0
    difference = vector_a - vector_b
    scale = np.maximum(np.abs(vector_a) + np.abs(vector_b), EPSILON)
    return float(np.mean(np.abs(difference) / scale))


def descriptor_distance(
    graph_a: Any,
    graph_b: Any,
    method: str = "combined",
    *,
    bins: int = 16,
    iterations: int = 3,
    mode: str | None = None,
) -> float:
    """Model-free distance; combined is a mean of histogram, Chamfer, WL, and path."""

    if mode is not None:
        method = mode
    method = str(method).lower()
    if method in {"hist", "histogram", "features"}:
        return _histogram_distance(graph_a, graph_b, bins=bins)
    if method in {"set", "chamfer", "position"}:
        return _chamfer_distance(graph_a, graph_b)
    if method in {"wl", "weisfeiler_lehman", "kernel"}:
        return _wl_distance(graph_a, graph_b, iterations=iterations)
    if method in {"path", "paths", "path_features"}:
        return _path_distance(graph_a, graph_b)
    if method not in {"combined", "all"}:
        raise ValueError("method must be combined, histogram, chamfer, wl, or path")

    values = (
        _histogram_distance(graph_a, graph_b, bins=bins),
        _chamfer_distance(graph_a, graph_b),
        _wl_distance(graph_a, graph_b, iterations=iterations),
        _path_distance(graph_a, graph_b),
    )
    finite = [value for value in values if np.isfinite(value)]
    return float(np.mean(finite)) if finite else float("inf")


def _rank(values: NDArray[np.float64]) -> NDArray[np.float64]:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(1, len(values) + 1, dtype=np.float64)
    return ranks


def monotonicity_score(pose_errors: Any, distances: Any) -> float:
    """Spearman correlation between pose-error scalar and graph distance."""

    pose_array = np.asarray(pose_errors, dtype=np.float64).reshape(-1)
    distance_array = np.asarray(distances, dtype=np.float64).reshape(-1)
    if len(pose_array) != len(distance_array):
        raise ValueError("pose_errors and distances must have the same length")
    if len(pose_array) < 2:
        return 0.0
    if not np.all(np.isfinite(pose_array)) or not np.all(np.isfinite(distance_array)):
        raise ValueError("pose_errors and distances must contain finite values")

    pose_ranks = _rank(pose_array)
    distance_ranks = _rank(distance_array)
    pose_std = float(np.std(pose_ranks))
    distance_std = float(np.std(distance_ranks))
    if pose_std <= EPSILON or distance_std <= EPSILON:
        return 0.0
    correlation = float(
        np.corrcoef(pose_ranks, distance_ranks)[0, 1]
    )
    return float(correlation) if np.isfinite(correlation) else 0.0


def separability_ratio(
    small_error_distances: Any,
    noise_distances: Any,
    smallest_meaningful_error: float | None = None,
) -> float:
    """Distance at the smallest meaningful pose error divided by noise distance."""

    del smallest_meaningful_error
    signal = np.asarray(small_error_distances, dtype=np.float64).reshape(-1)
    noise = np.asarray(noise_distances, dtype=np.float64).reshape(-1)
    if len(signal) == 0:
        raise ValueError("small_error_distances must not be empty")
    if len(noise) == 0:
        raise ValueError("noise_distances must not be empty")
    if not np.all(np.isfinite(signal)) or not np.all(np.isfinite(noise)):
        raise ValueError("distances must contain finite values")

    signal_value = float(np.median(signal))
    noise_value = float(np.median(noise))
    if noise_value <= EPSILON:
        if signal_value <= EPSILON:
            return 1.0
        return float("inf")
    return float(signal_value / noise_value)


def seed_consistency(seed_scores: Any) -> float:
    """Variance of a metric across seeds, or variance of per-seed metric values."""

    if isinstance(seed_scores, Mapping):
        values = []
        for value in seed_scores.values():
            if isinstance(value, Mapping):
                for nested in value.values():
                    values.append(float(nested))
            else:
                values.append(float(value))
        array = np.asarray(values, dtype=np.float64)
    else:
        array = np.asarray(seed_scores, dtype=np.float64)
        if array.ndim == 0:
            array = array.reshape(1)
        elif array.ndim == 2:
            array = np.nanvar(array, axis=1)
        else:
            array = array.reshape(-1)
    if not np.all(np.isfinite(array)):
        raise ValueError("seed_scores must contain finite values")
    return float(np.var(array, ddof=0)) if len(array) else 0.0


def aux_gain(
    monotonicity_with_aux: float | Mapping[str, float],
    separability_with_aux: float | Mapping[str, float] | None = None,
    monotonicity_without_aux: float | None = None,
    separability_without_aux: float | None = None,
) -> dict[str, float]:
    """Change in monotonicity and separability after AUX/paths are added."""

    if isinstance(monotonicity_with_aux, Mapping):
        with_values = monotonicity_with_aux
        if separability_with_aux is not None:
            raise TypeError("provide either mapping metrics or scalar metrics")
        monotonicity_full = float(
            with_values.get("monotonicity", with_values.get("monotonicity_with_aux", 0.0))
        )
        separability_full = float(
            with_values.get("separability", with_values.get("separability_with_aux", 0.0))
        )
        without = separability_with_aux
        if not isinstance(without, Mapping):
            raise TypeError("a baseline mapping is required")
        monotonicity_base = float(
            without.get("monotonicity", without.get("monotonicity_without_aux", 0.0))
        )
        separability_base = float(
            without.get("separability", without.get("separability_without_aux", 0.0))
        )
    else:
        if separability_with_aux is None:
            raise ValueError("separability_with_aux is required")
        if monotonicity_without_aux is None or separability_without_aux is None:
            raise ValueError("baseline monotonicity and separability are required")
        monotonicity_full = float(monotonicity_with_aux)
        separability_full = float(separability_with_aux)
        monotonicity_base = float(monotonicity_without_aux)
        separability_base = float(separability_without_aux)

    values = np.asarray(
        [
            monotonicity_full,
            separability_full,
            monotonicity_base,
            separability_base,
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(values)):
        raise ValueError("aux_gain metrics must be finite")
    return {
        "monotonicity_gain": float(monotonicity_full - monotonicity_base),
        "separability_gain": float(separability_full - separability_base),
        "monotonicity_ratio": float(
            monotonicity_full / monotonicity_base
            if abs(monotonicity_base) > EPSILON
            else (1.0 if abs(monotonicity_full) <= EPSILON else float("inf"))
        ),
        "separability_ratio": float(
            separability_full / separability_base
            if abs(separability_base) > EPSILON
            else (1.0 if abs(separability_full) <= EPSILON else float("inf"))
        ),
    }


__all__ = [
    "descriptor_distance",
    "monotonicity_score",
    "separability_ratio",
    "seed_consistency",
    "aux_gain",
]
