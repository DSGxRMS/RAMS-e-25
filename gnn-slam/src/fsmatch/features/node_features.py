"""Node feature extraction for constellation graphs."""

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


def compute_node_features(
    graph: ConstellationGraph,
    cfg: Any = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[str]]:
    """Compute node features, availability masks, and stable feature names."""

    positions = np.asarray(graph.positions, dtype=np.float64).reshape(-1, 2)
    kinds = np.asarray(graph.kind, dtype=np.int64).reshape(-1)
    cone_types = np.asarray(graph.cone_type, dtype=np.int64).reshape(-1)
    edge_index = np.asarray(graph.edge_index, dtype=np.int64)
    node_count = len(positions)

    if edge_index.size == 0:
        edge_index = np.empty((2, 0), dtype=np.int64)
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("graph.edge_index must have shape (2, E)")

    radius = float(_cfg_value(cfg, "density_radius", 3.0))
    if radius <= 0:
        raise ValueError("density_radius must be positive")
    minimum_neighbours = int(_cfg_value(cfg, "minimum_neighbours", 2))
    covariance_minimum_neighbours = int(
        _cfg_value(cfg, "covariance_minimum_neighbours", 3)
    )
    epsilon = float(_cfg_value(cfg, "epsilon", EPSILON))
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")

    names = [
        "x",
        "y",
        "range",
        "sin_bearing",
        "cos_bearing",
        "kind_vehicle",
        "kind_cone",
        "kind_aux",
        "colour_blue",
        "colour_yellow",
        "colour_small_orange",
        "colour_large_orange",
        "local_density",
        "degree",
        "neighbour_distance_mean",
        "neighbour_distance_std",
        "neighbour_distance_min",
        "covariance_lambda1",
        "covariance_lambda2",
        "anisotropy",
    ]
    X = np.zeros((node_count, len(names)), dtype=np.float64)
    mask = np.zeros((node_count, len(names)), dtype=np.float64)

    if node_count == 0:
        return X, mask, names

    ranges = np.linalg.norm(positions, axis=1)
    safe_ranges = np.maximum(ranges, epsilon)
    sin_bearing = np.divide(
        positions[:, 1],
        safe_ranges,
        out=np.zeros(node_count, dtype=np.float64),
        where=safe_ranges > 0,
    )
    cos_bearing = np.divide(
        positions[:, 0],
        safe_ranges,
        out=np.zeros(node_count, dtype=np.float64),
        where=safe_ranges > 0,
    )

    X[:, 0] = positions[:, 0]
    X[:, 1] = positions[:, 1]
    X[:, 2] = ranges
    mask[:, 0:3] = 1.0

    vehicle_mask = kinds == NodeKind.VEHICLE
    cone_mask = kinds == NodeKind.CONE
    aux_mask = kinds == NodeKind.AUX

    X[:, 3] = sin_bearing
    X[:, 4] = cos_bearing
    bearing_valid = ranges > epsilon
    # Vehicle bearing is conventionally zero with a valid feature mask.
    X[vehicle_mask, 3:5] = 0.0
    mask[vehicle_mask, 3:5] = 1.0
    mask[cone_mask | aux_mask, 3:5] = np.where(
        bearing_valid[cone_mask | aux_mask, None],
        1.0,
        0.0,
    )

    X[:, 5] = vehicle_mask
    X[:, 6] = cone_mask
    X[:, 7] = aux_mask
    mask[:, 5:8] = 1.0

    colour_names = (
        (cone_types == 0),
        (cone_types == 1),
        (cone_types == 2),
        (cone_types == 3),
    )
    for offset, colour_mask in enumerate(colour_names, start=8):
        valid_colour = cone_mask & colour_mask
        X[:, offset] = valid_colour
        mask[:, offset] = valid_colour

    density = local_density_estimate(positions, radius)
    X[:, 12] = density
    density_valid = density >= 0
    mask[:, 12] = density_valid

    neighbours: list[list[int]] = [[] for _ in range(node_count)]
    if edge_index.shape[1]:
        for source, target in edge_index.T:
            source = int(source)
            target = int(target)
            if 0 <= source < node_count and 0 <= target < node_count:
                neighbours[source].append(target)

    degrees = np.asarray([len(set(items) - {index}) for index, items in enumerate(neighbours)])
    X[:, 13] = degrees
    mask[:, 13] = degrees >= 1

    neighbour_mean = np.zeros(node_count, dtype=np.float64)
    neighbour_std = np.zeros(node_count, dtype=np.float64)
    neighbour_min = np.zeros(node_count, dtype=np.float64)
    covariance_lambda1 = np.zeros(node_count, dtype=np.float64)
    covariance_lambda2 = np.zeros(node_count, dtype=np.float64)
    anisotropy = np.zeros(node_count, dtype=np.float64)

    for node_index, neighbour_ids in enumerate(neighbours):
        neighbour_ids = sorted(set(neighbour_ids) - {node_index})
        if len(neighbour_ids) >= minimum_neighbours:
            neighbour_positions = positions[neighbour_ids]
            distances = np.linalg.norm(neighbour_positions - positions[node_index], axis=1)
            neighbour_mean[node_index] = np.mean(distances)
            neighbour_std[node_index] = np.std(distances)
            neighbour_min[node_index] = np.min(distances)
            mask[node_index, 14:17] = 1.0

        if len(neighbour_ids) >= covariance_minimum_neighbours:
            offsets = positions[neighbour_ids] - positions[node_index]
            covariance = np.cov(offsets, rowvar=False)
            covariance = np.asarray(covariance, dtype=np.float64).reshape(2, 2)
            eigenvalues = np.linalg.eigvalsh(covariance)
            eigenvalues = np.maximum(eigenvalues, 0.0)
            lambda1 = float(max(eigenvalues[-1], epsilon))
            lambda2 = float(max(eigenvalues[0], epsilon))
            covariance_lambda1[node_index] = lambda1
            covariance_lambda2[node_index] = lambda2
            anisotropy[node_index] = (
                lambda1 - lambda2
            ) / (lambda1 + lambda2 + epsilon)
            mask[node_index, 17:20] = 1.0

    X[:, 14] = neighbour_mean
    X[:, 15] = neighbour_std
    X[:, 16] = neighbour_min
    X[:, 17] = covariance_lambda1
    X[:, 18] = covariance_lambda2
    X[:, 19] = anisotropy
    X = np.nan_to_num(
        X,
        copy=False,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    mask = np.nan_to_num(
        mask,
        copy=False,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    return X, mask, names


__all__ = ["compute_node_features"]