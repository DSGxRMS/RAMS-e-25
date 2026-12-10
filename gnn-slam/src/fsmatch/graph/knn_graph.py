"""Deterministic symmetric capped k-nearest-neighbour graph construction."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree


def build_knn_graph(
    points: ArrayLike,
    k: int,
    max_radius: float,
) -> NDArray[np.int64]:
    """Build a symmetric k-NN edge index with an Euclidean radius cap."""

    point_array = np.asarray(points, dtype=np.float64)
    if point_array.size == 0:
        return np.empty((2, 0), dtype=np.int64)
    point_array = point_array.reshape(-1, 2)
    if not np.all(np.isfinite(point_array)):
        raise ValueError("points must contain finite coordinates")
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer")
    if k < 0:
        raise ValueError("k must be non-negative")
    if max_radius < 0:
        raise ValueError("max_radius must be non-negative")

    count = len(point_array)
    if count == 0 or k == 0:
        return np.empty((2, 0), dtype=np.int64)

    tree = cKDTree(point_array)
    query_count = min(count, k + 1)
    distances, indices = tree.query(
        point_array,
        k=query_count,
        distance_upper_bound=max_radius,
    )

    undirected_edges: set[tuple[int, int]] = set()
    for source in range(count):
        if query_count == 1:
            source_distances = np.asarray([distances[source]], dtype=np.float64)
            source_indices = np.asarray([indices[source]], dtype=np.int64)
        else:
            source_distances = np.asarray(distances[source], dtype=np.float64).reshape(-1)
            source_indices = np.asarray(indices[source], dtype=np.int64).reshape(-1)

        valid = (
            (source_indices >= 0)
            & (source_indices < count)
            & (source_indices != source)
            & np.isfinite(source_distances)
            & (source_distances <= max_radius)
        )
        candidates = sorted(
            (
                (float(distance), int(neighbor))
                for distance, neighbor in zip(
                    source_distances[valid],
                    source_indices[valid],
                )
            ),
            key=lambda item: (item[0], item[1]),
        )
        for _, neighbor in candidates[:k]:
            left, right = sorted((source, neighbor))
            undirected_edges.add((left, right))

    directed_edges: set[tuple[int, int]] = set()
    for left, right in undirected_edges:
        directed_edges.add((left, right))
        directed_edges.add((right, left))

    if not directed_edges:
        return np.empty((2, 0), dtype=np.int64)

    ordered = sorted(directed_edges)
    return np.asarray(ordered, dtype=np.int64).T


__all__ = ["build_knn_graph"]
