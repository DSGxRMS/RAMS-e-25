"""Directed edge feature extraction for constellation graphs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fsmatch.graph.types import ConstellationGraph, NodeKind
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


def _infer_edge_types(graph: ConstellationGraph) -> np.ndarray:
    edge_index = np.asarray(graph.edge_index, dtype=np.int64)
    edge_count = edge_index.shape[1]
    if edge_count == 0:
        return np.empty((0,), dtype="<U4")

    supplied = getattr(graph, "edge_type", None)
    if supplied is not None:
        supplied = np.asarray(supplied).reshape(-1)
        if len(supplied) == edge_count:
            return supplied.astype("<U4")

    inferred = np.full(edge_count, "knn", dtype="<U4")
    path_pairs = set()
    for path in getattr(graph, "primary_paths", []):
        node_ids = path.node_ids
        for source, target in zip(node_ids[:-1], node_ids[1:]):
            path_pairs.add(tuple(sorted((int(source), int(target)))))
    for edge_id, (source, target) in enumerate(edge_index.T):
        pair = tuple(sorted((int(source), int(target))))
        if pair in path_pairs:
            inferred[edge_id] = "path"
    return inferred


def compute_edge_features(
    graph: ConstellationGraph,
    cfg: Any = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[str]]:
    """Compute directed edge geometry, density, and edge-type features."""

    positions = np.asarray(graph.positions, dtype=np.float64).reshape(-1, 2)
    kinds = np.asarray(graph.kind, dtype=np.int64).reshape(-1)
    edge_index = np.asarray(graph.edge_index, dtype=np.int64)
    edge_count = edge_index.shape[1] if edge_index.ndim == 2 else 0
    epsilon = float(_cfg_value(cfg, "epsilon", EPSILON))
    density_radius = float(_cfg_value(cfg, "density_radius", 3.0))
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    if density_radius <= 0:
        raise ValueError("density_radius must be positive")

    names = [
        "dx",
        "dy",
        "length",
        "orientation_sin",
        "orientation_cos",
        "density_delta",
        "relative_bearing",
        "edge_type_knn",
        "edge_type_path",
        "edge_type_both",
    ]
    X = np.zeros((edge_count, len(names)), dtype=np.float64)
    mask = np.zeros((edge_count, len(names)), dtype=np.float64)
    if edge_count == 0:
        return X, mask, names
    if edge_index.shape[0] != 2:
        raise ValueError("graph.edge_index must have shape (2, E)")

    edge_types = _infer_edge_types(graph)
    densities = local_density_estimate(positions, density_radius)

    for edge_id, (source, target) in enumerate(edge_index.T):
        source = int(source)
        target = int(target)
        if source < 0 or target < 0 or source >= len(positions) or target >= len(positions):
            raise ValueError("edge_index contains an out-of-range node id")

        delta = positions[target] - positions[source]
        length = float(np.linalg.norm(delta))
        if length > epsilon:
            orientation = np.arctan2(delta[1], delta[0])
            sin_orientation = np.sin(orientation)
            cos_orientation = np.cos(orientation)
        else:
            orientation = 0.0
            sin_orientation = 0.0
            cos_orientation = 1.0

        source_range = float(np.linalg.norm(positions[source]))
        if kinds[source] == NodeKind.VEHICLE or source_range <= epsilon:
            source_bearing = 0.0
        else:
            source_bearing = float(
                np.arctan2(positions[source, 1], positions[source, 0])
            )
        relative_bearing = (orientation - source_bearing + np.pi) % (
            2 * np.pi
        ) - np.pi

        X[edge_id, 0:2] = delta
        X[edge_id, 2] = length
        X[edge_id, 3] = sin_orientation
        X[edge_id, 4] = cos_orientation
        X[edge_id, 5] = densities[target] - densities[source]
        X[edge_id, 6] = relative_bearing
        mask[edge_id, 0:7] = 1.0

        edge_type = str(edge_types[edge_id]).lower()
        if edge_type == "knn":
            X[edge_id, 7] = 1.0
        elif edge_type == "path":
            X[edge_id, 8] = 1.0
        elif edge_type == "both":
            X[edge_id, 9] = 1.0
        else:
            X[edge_id, 7] = 1.0
        mask[edge_id, 7:10] = 1.0

    X = np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    mask = np.nan_to_num(mask, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return X, mask, names


__all__ = ["compute_edge_features"]