"""Primary-path feature extraction and primary edge attachment."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fsmatch.graph.primary_paths import (
    deviation_profile,
    direct_distance,
    length,
    resample,
)
from fsmatch.graph.types import ConstellationGraph, PrimaryPath
from fsmatch.sampling.density import local_density_estimate


EPSILON = 1e-12


def _cfg_value(cfg: Any, name: str, default: Any) -> Any:
    if isinstance(cfg, Mapping):
        features = cfg.get("features", cfg)
        if isinstance(features, Mapping) and name in features:
            return features[name]
        if name in cfg:
            return cfg[name]
        return default
    value = getattr(cfg, name, None)
    if value is None:
        features = getattr(cfg, "features", None)
        value = getattr(features, name, None) if features is not None else None
    return default if value is None else value


def compute_path_features(
    path: PrimaryPath,
    graph: ConstellationGraph,
    cfg: Any = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[str]]:
    """Compute one row of geometry and density features for a primary path."""

    names = [
        "total_length",
        "direct_distance",
        "tortuosity",
        "intermediate_count",
        "segment_length_mean",
        "segment_length_variance",
        "angular_variation_sum",
        "angular_variation_std",
        "deviation_mean",
        "deviation_max",
        "deviation_skewness",
        "mean_sampling_density",
    ]
    X = np.zeros((1, len(names)), dtype=np.float64)
    mask = np.zeros((1, len(names)), dtype=np.float64)

    positions = np.asarray(graph.positions, dtype=np.float64).reshape(-1, 2)
    node_ids = path.node_ids
    if len(node_ids) < 2:
        raise ValueError("PrimaryPath must contain at least two nodes")
    if np.any(np.asarray(node_ids) < 0) or np.any(np.asarray(node_ids) >= len(positions)):
        raise ValueError("PrimaryPath contains an out-of-range node id")

    epsilon = float(_cfg_value(cfg, "epsilon", EPSILON))
    density_radius = float(_cfg_value(cfg, "density_radius", 3.0))
    sample_spacing = float(_cfg_value(cfg, "path_sample_spacing", 1.0))
    skew_minimum = int(_cfg_value(cfg, "skew_min_intermediates", 3))
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    if density_radius <= 0:
        raise ValueError("density_radius must be positive")
    if sample_spacing <= 0:
        raise ValueError("path_sample_spacing must be positive")
    if skew_minimum < 1:
        raise ValueError("skew_min_intermediates must be at least 1")

    total = length(path, graph)
    direct = direct_distance(path, graph)
    tortuosity = total / max(direct, epsilon)

    polyline = positions[node_ids]
    segments = np.diff(polyline, axis=0)
    segment_lengths = np.linalg.norm(segments, axis=1)
    segment_mean = float(np.mean(segment_lengths)) if len(segment_lengths) else 0.0
    segment_variance = float(np.var(segment_lengths)) if len(segment_lengths) else 0.0

    headings = np.arctan2(segments[:, 1], segments[:, 0])
    if len(headings) >= 2:
        turning = np.diff(headings)
        turning = (turning + np.pi) % (2.0 * np.pi) - np.pi
        angular_sum = float(np.sum(np.abs(turning)))
        angular_std = float(np.std(turning))
    else:
        angular_sum = 0.0
        angular_std = 0.0

    deviations = deviation_profile(path, graph)
    deviation_mean = float(np.mean(deviations)) if len(deviations) else 0.0
    deviation_max = float(np.max(deviations)) if len(deviations) else 0.0

    intermediate_count = len(path.intermediate_node_ids)
    deviation_skewness = 0.0
    skew_valid = intermediate_count >= skew_minimum
    if skew_valid:
        centred = deviations - np.mean(deviations)
        standard_deviation = float(np.std(deviations))
        if standard_deviation > epsilon:
            deviation_skewness = float(
                np.mean((centred / standard_deviation) ** 3)
            )

    if len(path.node_ids) == 2:
        sampled = polyline
    else:
        sampled = resample(
            path,
            graph,
            spacing=sample_spacing,
        )
    sampling_density = local_density_estimate(
        sampled,
        density_radius,
    )
    mean_sampling_density = (
        float(np.mean(sampling_density))
        if len(sampling_density)
        else 0.0
    )

    values = np.asarray(
        [
            total,
            direct,
            tortuosity,
            float(intermediate_count),
            segment_mean,
            segment_variance,
            angular_sum,
            angular_std,
            deviation_mean,
            deviation_max,
            deviation_skewness,
            mean_sampling_density,
        ],
        dtype=np.float64,
    )
    X[0] = values
    mask[0, 0:11] = 1.0
    mask[0, 10] = 1.0 if skew_valid else 0.0
    if not skew_valid:
        X[0, 10] = 0.0

    X = np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    mask = np.nan_to_num(mask, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return X, mask, names


def attach_primary_edges(
    graph: ConstellationGraph,
    paths: list[PrimaryPath] | None = None,
) -> ConstellationGraph:
    """Add primary endpoint edges without removing auxiliary graph edges."""

    selected_paths = graph.primary_paths if paths is None else paths
    if not isinstance(selected_paths, list):
        raise TypeError("paths must be a list")

    existing_edge_index = np.asarray(graph.edge_index, dtype=np.int64)
    if existing_edge_index.size == 0:
        existing_edge_index = np.empty((2, 0), dtype=np.int64)
    if existing_edge_index.ndim != 2 or existing_edge_index.shape[0] != 2:
        raise ValueError("graph.edge_index must have shape (2, E)")

    existing_pairs = {
        tuple(sorted((int(source), int(target))))
        for source, target in existing_edge_index.T
    }
    existing_types = np.asarray(
        graph.edge_type if graph.edge_type is not None else [],
    ).reshape(-1)
    if len(existing_types) != existing_edge_index.shape[1]:
        existing_types = np.full(
            existing_edge_index.shape[1],
            "knn",
            dtype="<U8",
        )

    directed_edges = list(existing_edge_index.T.tolist())
    edge_types = existing_types.tolist()
    edge_attributes = np.asarray(
        graph.edge_attributes,
        dtype=np.float64,
    )
    if edge_attributes.size == 0:
        edge_attributes = np.empty((len(directed_edges), 0), dtype=np.float64)
    elif edge_attributes.ndim == 1:
        edge_attributes = edge_attributes.reshape(len(directed_edges), -1)
    if edge_attributes.shape[0] != len(directed_edges):
        raise ValueError("edge_attributes rows do not align with edge_index")

    for path in selected_paths:
        if not isinstance(path, PrimaryPath):
            raise TypeError("paths must contain PrimaryPath objects")
        graph.validate_primary_paths()
        source = int(path.endpoint_node_ids[0])
        target = int(path.endpoint_node_ids[1])
        pair = tuple(sorted((source, target)))
        edge_type = "both" if pair in existing_pairs else "path"

        for left, right in ((source, target), (target, source)):
            if [left, right] not in directed_edges:
                directed_edges.append([left, right])
                edge_types.append(edge_type)
                edge_attributes = np.vstack(
                    (
                        edge_attributes,
                        np.zeros(
                            (1, edge_attributes.shape[1]),
                            dtype=np.float64,
                        ),
                    )
                )

        graph.primary_edge_attributes[f"{source}-{target}"] = {
            "total_length": float(length(path, graph)),
            "direct_distance": float(direct_distance(path, graph)),
        }

    graph.edge_index = np.asarray(directed_edges, dtype=np.int64).T
    graph.edge_type = np.asarray(edge_types, dtype="<U8")
    graph.edge_attributes = edge_attributes
    graph.primary_paths = list(selected_paths)
    graph.validate_primary_paths()
    return graph


__all__ = ["compute_path_features", "attach_primary_edges"]