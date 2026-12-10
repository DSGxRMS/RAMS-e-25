"""Primary-node constrained geodesic zigzag connectivity."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from fsmatch.graph.types import NodeKind, PrimaryPath


LOGGER = logging.getLogger(__name__)


def _cfg_value(cfg: Any, name: str, default: float | int) -> float | int:
    if isinstance(cfg, Mapping):
        if name in cfg:
            return cfg[name]
        graph = cfg.get("graph", cfg)
        if isinstance(graph, Mapping) and name in graph:
            return graph[name]
        return default
    value = getattr(cfg, name, None)
    if value is None:
        graph = getattr(cfg, "graph", None)
        value = getattr(graph, name, None) if graph is not None else None
    return default if value is None else value


def _normalise_base_edges(base_edges: Any, node_count: int) -> NDArray[np.int64]:
    if hasattr(base_edges, "edge_index"):
        base_edges = base_edges.edge_index
    edge_array = np.asarray(base_edges, dtype=np.int64)
    if edge_array.size == 0:
        return np.empty((2, 0), dtype=np.int64)
    if edge_array.ndim == 1:
        edge_array = edge_array.reshape(2, -1) if edge_array.size % 2 == 0 else edge_array
    if edge_array.ndim != 2 or edge_array.shape[0] != 2:
        raise ValueError("base_edges must have shape (2, E)")
    if np.any(edge_array < 0) or np.any(edge_array >= node_count):
        raise ValueError("base_edges contains an out-of-range node id")

    ordered: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for source, target in edge_array.T:
        source = int(source)
        target = int(target)
        if source == target:
            continue
        left, right = sorted((source, target))
        if (left, right) not in seen:
            seen.add((left, right))
            ordered.append((left, right))
    if not ordered:
        return np.empty((2, 0), dtype=np.int64)
    return np.asarray(ordered, dtype=np.int64).T


def _edge_cost(
    source: int,
    target: int,
    positions: NDArray[np.float64],
    density: NDArray[np.float64],
    alpha: float,
    deviation_weight: float,
    direct_source: int | None = None,
    direct_target: int | None = None,
) -> float:
    delta = positions[target] - positions[source]
    length = float(np.linalg.norm(delta))
    rho = float(max(density[source], density[target], 1e-12))
    midpoint = (positions[source] + positions[target]) / 2.0

    if direct_source is not None and direct_target is not None:
        direct_start = positions[direct_source]
        direct_end = positions[direct_target]
        direct = direct_end - direct_start
        direct_length = float(np.linalg.norm(direct))
        if direct_length > 0:
            along = np.dot(midpoint - direct_start, direct) / (
                direct_length * direct_length
            )
            foot = direct_start + np.clip(along, 0.0, 1.0) * direct
            deviation = float(np.linalg.norm(midpoint - foot))
            deviation_ratio = deviation / direct_length
        else:
            deviation_ratio = 0.0
    else:
        deviation_ratio = 0.0

    return length * (1.0 + alpha / rho) * (1.0 + deviation_weight * deviation_ratio)


def build_primary_paths(
    points: ArrayLike,
    kinds: ArrayLike,
    base_edges: Any,
    cfg: Any = None,
) -> tuple[list[PrimaryPath], NDArray[np.int64]]:
    """Build constrained primary-to-primary paths and their edge union."""

    positions = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    kind_values = np.asarray(kinds).reshape(-1)
    if len(positions) != len(kind_values):
        raise ValueError("points and kinds must have the same length")
    if not np.all(np.isfinite(positions)):
        raise ValueError("points must contain finite coordinates")

    node_count = len(positions)
    edge_array = _normalise_base_edges(base_edges, node_count)

    alpha = float(_cfg_value(cfg, "alpha", 1.0))
    deviation_weight = float(_cfg_value(cfg, "deviation_weight", 0.25))
    k_neighbours = int(
        _cfg_value(
            cfg,
            "k_neighbours",
            _cfg_value(
                cfg,
                "K",
                _cfg_value(cfg, "knn_k", _cfg_value(cfg, "k", 3)),
            ),
        )
    )
    max_hops = int(
        _cfg_value(
            cfg,
            "max_hops",
            _cfg_value(cfg, "max_hop_count", 12),
        )
    )
    density_radius = float(
        _cfg_value(cfg, "density_radius", _cfg_value(cfg, "rho_radius", 3.0))
    )
    if alpha < 0 or deviation_weight < 0:
        raise ValueError("alpha and deviation_weight must be non-negative")
    if k_neighbours < 1:
        raise ValueError("k_neighbours must be at least 1")
    if max_hops < 1:
        raise ValueError("max_hops must be at least 1")
    if density_radius <= 0:
        raise ValueError("density_radius must be positive")

    kind_values = np.asarray(kind_values, dtype=np.int64)
    primary_mask = (kind_values == NodeKind.VEHICLE) | (kind_values == NodeKind.CONE)
    auxiliary_mask = kind_values == NodeKind.AUX
    primary_ids = np.flatnonzero(primary_mask).tolist()
    auxiliary_ids = np.flatnonzero(auxiliary_mask).tolist()

    if not auxiliary_ids:
        auxiliary_ids = []

    from scipy.spatial import cKDTree

    tree = cKDTree(positions)
    neighbour_lists = tree.query_ball_point(positions, density_radius)
    density = np.asarray(
        [
            len(neighbours) / max(np.pi * density_radius * density_radius, 1e-12)
            for neighbours in neighbour_lists
        ],
        dtype=np.float64,
    )

    allowed = set(auxiliary_ids)
    allowed.update(primary_ids)

    undirected_adjacency: dict[int, list[tuple[int, int]]] = {
        node_id: [] for node_id in range(node_count)
    }
    for edge_id, (source, target) in enumerate(edge_array.T):
        source = int(source)
        target = int(target)
        if source not in allowed or target not in allowed:
            continue
        if source in primary_ids and target in primary_ids:
            continue
        if source in primary_ids or target in primary_ids:
            pass
        cost = _edge_cost(
            source,
            target,
            positions,
            density,
            alpha,
            deviation_weight,
        )
        undirected_adjacency[source].append((target, edge_id))
        undirected_adjacency[target].append((source, edge_id))

    paths: list[PrimaryPath] = []
    path_edge_pairs: set[tuple[int, int]] = set()
    fallback_logged: set[tuple[int, int]] = set()

    def find_auxiliary_path(source: int, target: int) -> list[int] | None:
        state_count = node_count * (max_hops + 1)
        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []
        state_edges: dict[int, list[tuple[int, int]]] = {}

        for node in allowed:
            for hop in range(max_hops):
                row_state = node * (max_hops + 1) + hop
                for neighbour, base_edge_id in undirected_adjacency[node]:
                    if neighbour in primary_ids and neighbour != target:
                        continue
                    next_hop = hop + 1
                    col_state = neighbour * (max_hops + 1) + next_hop
                    cost = _edge_cost(
                        node,
                        neighbour,
                        positions,
                        density,
                        alpha,
                        deviation_weight,
                        direct_source=source,
                        direct_target=target,
                    )
                    rows.append(row_state)
                    cols.append(col_state)
                    data.append(cost)
                    state_edges[col_state] = state_edges.get(col_state, []) + [
                        (row_state, base_edge_id)
                    ]

        if not rows:
            return None
        graph_matrix = csr_matrix(
            (data, (rows, cols)),
            shape=(state_count, state_count),
        )
        source_state = source * (max_hops + 1)
        target_states = [
            target * (max_hops + 1) + hop
            for hop in range(1, max_hops + 1)
        ]
        distances = dijkstra(
            graph_matrix,
            directed=True,
            indices=source_state,
        )
        reachable = [state for state in target_states if np.isfinite(distances[state])]
        if not reachable:
            return None
        target_state = min(reachable, key=lambda state: (distances[state], state))

        previous_state = np.asarray(
            dijkstra(
                graph_matrix,
                directed=True,
                indices=source_state,
                return_predecessors=True,
            )[1],
            dtype=np.int64,
        )
        node_states: list[int] = []
        state = target_state
        while state >= 0:
            node_states.append(state)
            if state == source_state:
                break
            predecessor = int(previous_state[state])
            if predecessor < 0:
                return None
            state = predecessor
        if not node_states or node_states[-1] != source_state:
            return None

        state_node_ids = [
            state // (max_hops + 1)
            for state in reversed(node_states)
        ]
        return state_node_ids

    vehicle_ids = [
        node_id
        for node_id in primary_ids
        if kind_values[node_id] == NodeKind.VEHICLE
    ]
    cone_ids = [
        node_id
        for node_id in primary_ids
        if kind_values[node_id] == NodeKind.CONE
    ]

    primary_pairs: set[tuple[int, int]] = set()

    for source in primary_ids:
        candidates = [
            node_id for node_id in primary_ids
            if node_id != source
        ]

        candidates.sort(
            key=lambda target: (
                np.linalg.norm(
                    positions[target] - positions[source]
                ),
                target,
            )
        )

        for target in candidates[:k_neighbours]:
            pair = tuple(sorted((source, target)))

            # Vehicle-to-cone connections are allowed.
            if (
                kind_values[source] == NodeKind.VEHICLE
                and kind_values[target] != NodeKind.CONE
            ):
                continue

            if (
                kind_values[target] == NodeKind.VEHICLE
                and kind_values[source] != NodeKind.CONE
            ):
                continue

            primary_pairs.add(pair)

    for source, target in sorted(primary_pairs):
        node_path = find_auxiliary_path(source, target)

        if node_path is None:
            direct_key = (source, target)

            LOGGER.warning(
                "No constrained primary path between %d and %d; "
                "using direct edge",
                source,
                target,
            )

            node_path = [source, target]

            source_edge_ids: list[int] = []
            for left, right in zip(node_path[:-1], node_path[1:]):
                matches = np.flatnonzero(
                    ((edge_array[0] == left) & (edge_array[1] == right))
                    | ((edge_array[0] == right) & (edge_array[1] == left))
                )
                if len(matches):
                    source_edge_ids.append(int(matches[0]))
                else:
                    source_edge_ids.append(-1)
                    LOGGER.warning(
                        "Fallback/direct segment %d-%d has no base edge id",
                        left,
                        right,
                    )
                left_right = tuple(sorted((left, right)))
                path_edge_pairs.add(left_right)

            if source_edge_ids and all(edge_id >= 0 for edge_id in source_edge_ids):
                path = PrimaryPath(
                    endpoint_node_ids=(source, target),
                    intermediate_node_ids=node_path[1:-1],
                    source_edge_ids=source_edge_ids,
                )
            else:
                path = PrimaryPath(
                    endpoint_node_ids=(source, target),
                    intermediate_node_ids=[],
                    source_edge_ids=[],
                )
            paths.append(path)

    if not paths:
        for source in primary_ids:
            for target in primary_ids:
                if source >= target:
                    continue
                direct_key = tuple(sorted((source, target)))
                LOGGER.warning(
                    "No primary path found for %d-%d; using direct edge",
                    source,
                    target,
                )
                paths.append(
                    PrimaryPath(
                        endpoint_node_ids=(source, target),
                        intermediate_node_ids=[],
                        source_edge_ids=[],
                    )
                )
                path_edge_pairs.add(direct_key)

    edge_union = (
        np.asarray(sorted(path_edge_pairs), dtype=np.int64).T
        if path_edge_pairs
        else np.empty((2, 0), dtype=np.int64)
    )
    return paths, edge_union


__all__ = ["build_primary_paths"]