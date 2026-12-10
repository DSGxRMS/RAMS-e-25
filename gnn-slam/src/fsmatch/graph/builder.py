"""Construction of constellation graphs from observed cone frames."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from fsmatch.data.dataset import SceneGraphs
from fsmatch.data.perception import Frame
from fsmatch.data.scene_sample import SceneSample
from fsmatch.graph.geodesic_graph import build_primary_paths
from fsmatch.graph.knn_graph import build_knn_graph
from fsmatch.graph.types import (
    ConstellationGraph,
    NodeKind,
)
from fsmatch.sampling.density import density_fn
from fsmatch.sampling.shared_field import SharedField


LOGGER = logging.getLogger(__name__)


def _cfg_value(cfg: Any, name: str, default: Any) -> Any:
    if isinstance(cfg, Mapping):
        graph_cfg = cfg.get("graph", cfg)
        if isinstance(graph_cfg, Mapping) and name in graph_cfg:
            return graph_cfg[name]
        if name in cfg:
            return cfg[name]
        return default
    value = getattr(cfg, name, None)
    if value is None:
        graph_cfg = getattr(cfg, "graph", None)
        value = getattr(graph_cfg, name, None) if graph_cfg is not None else None
    return default if value is None else value


class ConstellationBuilder:
    """Build vehicle/cone/AUX constellation graphs."""

    def __init__(
        self,
        cfg: Any,
        field: SharedField,
    ) -> None:
        self.cfg = cfg
        self.field = field
        graph_cfg = getattr(cfg, "graph", cfg)
        self.mode = str(
            _cfg_value(
                graph_cfg,
                "mode",
                _cfg_value(
                    graph_cfg,
                    "type",
                    _cfg_value(cfg, "mode", "geodesic")
                )
            )
        ).lower()
        self.k = int(_cfg_value(graph_cfg, "k", _cfg_value(cfg, "k", 6)))
        self.max_radius = float(
            _cfg_value(
                graph_cfg,
                "radius_m",
                _cfg_value(graph_cfg, "max_radius", 8.0),
            )
        )
        self.aux_enabled = bool(
            _cfg_value(
                graph_cfg,
                "aux_enabled",
                _cfg_value(cfg, "aux_enabled", True),
            )
        )
        self.lambda_bg = float(
            _cfg_value(
                getattr(cfg, "sampling", cfg),
                "lambda_bg",
                0.02,
            )
        )

    def build(self, frame: Frame) -> ConstellationGraph:
        """Build one constellation graph from an observed frame."""

        xy = np.asarray(frame.xy, dtype=np.float64).reshape(-1, 2)
        cone_type = np.asarray(frame.cone_type, dtype=np.int64).reshape(-1)
        if len(xy) != len(cone_type):
            raise ValueError("Frame xy and cone_type lengths must match")

        positions = [np.array([0.0, 0.0], dtype=np.float64)]
        kinds = [NodeKind.VEHICLE]
        cone_types = [-1]
        vehicle_node = 0

        for cone_x_y, cone_class in zip(xy, cone_type):
            positions.append(np.asarray(cone_x_y, dtype=np.float64))
            kinds.append(NodeKind.CONE)
            cone_types.append(int(cone_class))

        aux_positions: np.ndarray
        if self.aux_enabled and self.mode not in ("cone_only", "cone_vehicle"):
            aux_positions, aux_mask = self.field.realise(
                density_fn,
                cones=xy,
                vehicle=np.array([0.0, 0.0], dtype=np.float64),
                lambda_bg=self.lambda_bg,
            )
        else:
            aux_positions = np.empty((0, 2), dtype=np.float64)
            aux_mask = np.empty((0,), dtype=bool)

        for aux in aux_positions:
            positions.append(np.asarray(aux, dtype=np.float64))
            kinds.append(NodeKind.AUX)
            cone_types.append(-1)

        position_array = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
        kind_array = np.asarray(kinds, dtype=np.int64)
        cone_type_array = np.asarray(cone_types, dtype=np.int64)

        cone_only = self.mode == "cone_only"
        cone_vehicle = self.mode == "cone_vehicle"
        if cone_only:
            cone_ids = np.flatnonzero(kind_array == NodeKind.CONE)
            position_array = position_array[cone_ids]
            cone_type_array = cone_type_array[cone_ids]
            kind_array = kind_array[cone_ids]
            cone_ids = np.arange(len(position_array))
            cone_positions = position_array[cone_ids]
            local_knn = build_knn_graph(
                cone_positions,
                k=self.k,
                max_radius=self.max_radius,
            )
            if len(cone_ids) == 1:
                knn_edges = np.empty((2, 0), dtype=np.int64)
            elif len(cone_ids) == 2 and local_knn.size == 0:
                knn_edges = np.asarray(
                    [[cone_ids[0], cone_ids[1]], [cone_ids[1], cone_ids[0]]],
                    dtype=np.int64,
                ).T
            else:
                knn_edges = cone_ids[local_knn]
            kind_array = kind_array.copy()
        else:
            knn_edges = build_knn_graph(
                position_array,
                k=self.k,
                max_radius=self.max_radius,
            )
            kinds_for_primary = kind_array

        # Ensure the base graph is connected before constructing
        # primary paths. This also handles isolated AUX nodes.

        if len(position_array) > 1:
            while True:
                edge_pairs = {
                    tuple(sorted((int(u), int(v))))
                    for u, v in knn_edges.T
                    if u != v
                }

                rows = []
                cols = []

                for u, v in edge_pairs:
                    rows.extend([u, v])
                    cols.extend([v, u])

                adjacency = csr_matrix(
                    (
                        np.ones(len(rows), dtype=np.float64),
                        (rows, cols),
                    ),
                    shape=(len(position_array), len(position_array)),
                )

                component_count, labels = connected_components(
                    adjacency,
                    directed=False,
                )

                if component_count == 1:
                    break

                # Find the shortest edge joining two different components.
                distances = np.linalg.norm(
                    position_array[:, None, :] -
                    position_array[None, :, :],
                    axis=2,
                )

                different_components = labels[:, None] != labels[None, :]
                distances[~different_components] = np.inf

                # Avoid duplicate comparisons.
                distances[np.tril_indices_from(distances)] = np.inf

                u, v = np.unravel_index(
                    np.argmin(distances),
                    distances.shape,
                )

                if not np.isfinite(distances[u, v]):
                    raise RuntimeError(
                        "Unable to connect disconnected graph components"
                    )

                LOGGER.warning(
                    "Adding connectivity edge %d-%d (%.3f m)",
                    u,
                    v,
                    distances[u, v],
                )

                bridge = np.array([[u, v], [v, u]], dtype=np.int64)

                knn_edges = np.concatenate(
                    [knn_edges, bridge],
                    axis=1,
                )


        knn_edge_set = {
            tuple(sorted((int(source), int(target))))
            for source, target in knn_edges.T
        }

        if cone_only or cone_vehicle or self.mode == "knn":
            primary_paths = []
            path_edge_set: set[tuple[int, int]] = set()
        else:
            primary_paths, path_edge_array = build_primary_paths(
                position_array,
                kind_array,
                knn_edges,
                cfg=self.cfg,
            )
            path_edge_set = {
                tuple(sorted((int(source), int(target))))
                for source, target in path_edge_array.T
            }

        edge_types: list[tuple[int, int, str]] = []
        all_edge_pairs = knn_edge_set | path_edge_set

        # --------------------------------------------------
        # Ensure the graph is connected.
        # Join disconnected components using their nearest
        # pair of nodes.
        # --------------------------------------------------
        while True:
            rows = [u for u, v in all_edge_pairs] + [v for u, v in all_edge_pairs]
            cols = [v for u, v in all_edge_pairs] + [u for u, v in all_edge_pairs]

            adjacency = csr_matrix(
                (
                    np.ones(len(rows), dtype=np.float64),
                    (rows, cols),
                ),
                shape=(len(position_array), len(position_array)),
            )

            component_count, labels = connected_components(
                adjacency,
                directed=False,
            )

            if component_count <= 1:
                break

            best_distance = float("inf")
            best_pair = None

            for i in range(len(position_array)):
                for j in range(i + 1, len(position_array)):
                    if labels[i] != labels[j]:
                        distance = np.linalg.norm(
                            position_array[i] - position_array[j]
                        )

                        if distance < best_distance:
                            best_distance = distance
                            best_pair = (i, j)

            if best_pair is None:
                raise RuntimeError("Could not connect graph components")

            # Add the shortest inter-component edge.
            all_edge_pairs.add(best_pair)

            all_edge_pairs.add(best_pair)
            knn_edge_set.add(best_pair)
            
            LOGGER.warning(
                "Added connectivity bridge %s, distance=%.3f m",
                best_pair,
                best_distance,
            )

        for source, target in sorted(all_edge_pairs):
            if (source, target) in knn_edge_set and (source, target) in path_edge_set:
                edge_type = "both"
            elif (source, target) in knn_edge_set:
                edge_type = "knn"
            else:
                edge_type = "path"
            edge_types.append((source, target, edge_type))

        directed_edges: list[tuple[int, int, str]] = []
        for source, target, edge_type in edge_types:
            directed_edges.append((source, target, edge_type))
            directed_edges.append((target, source, edge_type))
        directed_edges.sort(key=lambda edge: (edge[0], edge[1]))

        edge_index = np.asarray(
            [[source for source, _, _ in directed_edges],
             [target for _, target, _ in directed_edges]],
            dtype=np.int64,
        ).reshape(2, -1)
        edge_type_array = np.asarray(
            [edge_type for _, _, edge_type in directed_edges],
            dtype="<U4",
        )

        graph = ConstellationGraph(
            positions=position_array,
            kind=kind_array,
            cone_type=cone_type_array,
            edge_index=edge_index,
            primary_paths=primary_paths,
            edge_type=edge_type_array,
        )

        if len(edge_index.T):
            adjacency = csr_matrix(
                (
                    np.ones(len(edge_index.T), dtype=np.float64),
                    (edge_index[0], edge_index[1]),
                ),
                shape=(len(position_array), len(position_array)),
            )
            component_count, labels = connected_components(
                adjacency,
                directed=False,
            )
            if component_count != 1:
                raise RuntimeError(
                    f"Constellation graph disconnected: {component_count} components"
                )
        elif len(position_array) > 1:
            raise RuntimeError("Constellation graph has no edges")

        graph.validate_primary_paths()
        return graph


def build_scene(
    sample: SceneSample,
    field: SharedField,
    cfg: Any,
) -> SceneGraphs:
    """Construct reference and hypothesis graphs from one shared field."""

    builder = ConstellationBuilder(cfg, field)
    reference = builder.build(sample.reference)
    hypotheses = [builder.build(frame) for frame in sample.hypotheses]
    meta = dict(sample.meta)
    meta["shared_field_hash"] = field.field_hash()
    return SceneGraphs(
        reference=reference,
        hypotheses=hypotheses,
        meta=meta,
    )


__all__ = [
    "ConstellationBuilder",
    "build_scene",
]
