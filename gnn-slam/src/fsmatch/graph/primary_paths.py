"""Geometry-only utilities for primary graph paths."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from fsmatch.graph.types import PrimaryPath


def _resolve_positions(path: PrimaryPath, positions: Any) -> tuple[NDArray[np.float64], list[int]]:
    if hasattr(positions, "positions"):
        positions = positions.positions
    point_array = np.asarray(positions, dtype=np.float64)
    if point_array.size == 0:
        point_array = np.empty((0, 2), dtype=np.float64)
    else:
        point_array = point_array.reshape(-1, 2)
    if not np.all(np.isfinite(point_array)):
        raise ValueError("positions must contain finite coordinates")

    node_ids = path.node_ids
    if len(node_ids) < 2:
        raise ValueError("PrimaryPath must contain at least two nodes")
    if np.any(np.asarray(node_ids) < 0) or np.any(
        np.asarray(node_ids) >= len(point_array)
    ):
        raise ValueError("PrimaryPath contains an out-of-range node id")
    return point_array, node_ids


def length(path: PrimaryPath, positions: ArrayLike | Any) -> float:
    """Return the sum of Euclidean segment lengths along a path."""

    point_array, node_ids = _resolve_positions(path, positions)
    polyline = point_array[node_ids]
    if len(polyline) < 2:
        return 0.0
    segments = np.diff(polyline, axis=0)
    return float(np.sum(np.linalg.norm(segments, axis=1)))


def direct_distance(path: PrimaryPath, positions: ArrayLike | Any) -> float:
    """Return direct Euclidean distance between path endpoints."""

    point_array, node_ids = _resolve_positions(path, positions)
    start = point_array[node_ids[0]]
    end = point_array[node_ids[-1]]
    return float(np.linalg.norm(end - start))


def deviation_profile(
    path: PrimaryPath,
    positions: ArrayLike | Any,
) -> NDArray[np.float64]:
    """Return perpendicular distance of each intermediate node from endpoint line."""

    point_array, node_ids = _resolve_positions(path, positions)
    if len(node_ids) == 2:
        return np.empty((0,), dtype=np.float64)

    start = point_array[node_ids[0]]
    end = point_array[node_ids[-1]]
    direct = end - start
    direct_length = float(np.linalg.norm(direct))
    if direct_length == 0:
        return np.asarray(
            [np.linalg.norm(point_array[node_id] - start) for node_id in node_ids[1:-1]],
            dtype=np.float64,
        )

    profile: list[float] = []
    for node_id in node_ids[1:-1]:
        point = point_array[node_id]
        offset = point - start
        projection = np.dot(offset, direct) / (direct_length * direct_length)
        closest = start + np.clip(projection, 0.0, 1.0) * direct
        profile.append(float(np.linalg.norm(point - closest)))
    return np.asarray(profile, dtype=np.float64)


def resample(
    path: PrimaryPath,
    positions: ArrayLike | Any,
    spacing: float,
    *,
    num_samples: int | None = None,
) -> NDArray[np.float64]:
    """Resample a path polyline uniformly by spacing or sample count."""

    if spacing < 0:
        raise ValueError("spacing must be non-negative")
    if num_samples is not None and num_samples < 2:
        raise ValueError("num_samples must be at least 2")

    point_array, node_ids = _resolve_positions(path, positions)
    polyline = point_array[node_ids]
    if len(polyline) < 2:
        return polyline.copy()

    cumulative = np.concatenate(
        (
            [0.0],
            np.cumsum(np.linalg.norm(np.diff(polyline, axis=0), axis=1)),
        )
    )
    total_length = float(cumulative[-1])
    if total_length == 0:
        if num_samples is not None:
            return np.repeat(polyline[:1], num_samples, axis=0)
        if spacing == 0:
            return polyline.copy()
        return np.repeat(polyline[:1], 1, axis=0)

    if num_samples is not None:
        targets = np.linspace(0.0, total_length, num_samples)
    else:
        if spacing == 0:
            return polyline.copy()
        targets = np.arange(0.0, total_length + spacing * 0.5, spacing)
        targets = targets[targets <= total_length]
        if len(targets) == 0 or targets[-1] < total_length:
            targets = np.append(targets, total_length)

    return np.column_stack(
        (
            np.interp(targets, cumulative, polyline[:, 0]),
            np.interp(targets, cumulative, polyline[:, 1]),
        )
    )


__all__ = ["length", "direct_distance", "deviation_profile", "resample"]