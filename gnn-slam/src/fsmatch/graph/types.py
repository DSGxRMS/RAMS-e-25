"""Core typed data structures for constellation graphs."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np
from numpy.typing import NDArray


class NodeKind(IntEnum):
    """Semantic kind for a constellation graph node."""

    VEHICLE = 0
    CONE = 1
    AUX = 2


@dataclass
class PrimaryPath:
    """One ordered route through the graph."""

    endpoint_node_ids: tuple[int, int]
    intermediate_node_ids: list[int] = field(default_factory=list)
    source_edge_ids: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if len(self.endpoint_node_ids) != 2:
            raise ValueError("endpoint_node_ids must contain exactly two node ids")
        if any(isinstance(node_id, bool) for node_id in self.endpoint_node_ids):
            raise ValueError("Node ids must be integers")
        if any(not isinstance(node_id, int) for node_id in self.endpoint_node_ids):
            raise ValueError("Node ids must be integers")
        self.intermediate_node_ids = [
            int(node_id) for node_id in self.intermediate_node_ids
        ]
        self.source_edge_ids = [
            int(edge_id) for edge_id in self.source_edge_ids
        ]

    @property
    def node_ids(self) -> list[int]:
        """Return the complete ordered node path."""

        return [
            int(self.endpoint_node_ids[0]),
            *self.intermediate_node_ids,
            int(self.endpoint_node_ids[1]),
        ]

    @property
    def edges(self) -> list[int]:
        """Alias for source edge ids."""

        return self.source_edge_ids


@dataclass
class ConstellationGraph:
    """A typed constellation graph with optional primary routes."""

    positions: NDArray[np.float64] | list[list[float]]
    kind: NDArray[np.int64] | list[int]
    cone_type: NDArray[np.int64] | list[int]
    edge_index: NDArray[np.int64] | list[list[int]]
    primary_paths: list[PrimaryPath] = field(default_factory=list)
    edge_type: NDArray[np.str_] | list[str] | None = None
    edge_attributes: NDArray[np.float64] | list[list[float]] | None = None
    primary_edge_attributes: dict[str, dict[str, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        positions = np.asarray(self.positions, dtype=np.float64)
        if positions.size == 0:
            positions = np.empty((0, 2), dtype=np.float64)
        else:
            positions = positions.reshape(-1, 2)
        if not np.all(np.isfinite(positions)):
            raise ValueError("positions must contain finite coordinates")
        self.positions = positions

        kinds = np.asarray(self.kind, dtype=np.int64).reshape(-1)
        valid_kinds = {kind.value for kind in NodeKind}
        if len(kinds) and np.any(~np.isin(kinds, list(valid_kinds))):
            raise ValueError("kind contains a node kind outside the NodeKind enum")
        if len(kinds) != len(positions):
            raise ValueError("kind must contain one value per position")
        self.kind = kinds

        cone_types = np.asarray(self.cone_type, dtype=np.int64).reshape(-1)
        if len(cone_types) != len(positions):
            raise ValueError("cone_type must contain one value per position")
        if len(cone_types) and np.any(cone_types < -1):
            raise ValueError("cone_type values must be -1 or a valid cone class")
        if np.any(cone_types > 3):
            raise ValueError("cone_type values must be between -1 and 3")
        self.cone_type = cone_types

        edge_index = np.asarray(self.edge_index, dtype=np.int64)
        if edge_index.size == 0:
            edge_index = np.empty((2, 0), dtype=np.int64)
        elif edge_index.shape not in ((2,),) and edge_index.ndim == 1:
            edge_index = edge_index.reshape(-1)
            if edge_index.size % 2:
                raise ValueError("edge_index must contain paired directed edges")
            edge_index = edge_index.reshape(2, -1)
        elif edge_index.ndim == 2 and edge_index.shape[0] == 2:
            edge_index = edge_index.copy()
        else:
            edge_index = edge_index.reshape(2, -1)
        if len(edge_index) == 2 and edge_index.shape[1] == 0:
            pass
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape (2, E)")
        if np.any(edge_index < 0) or (
            len(positions) and np.any(edge_index >= len(positions))
        ):
            raise ValueError("edge_index contains an out-of-range node id")
        self.edge_index = edge_index

        if not isinstance(self.primary_paths, list):
            raise TypeError("primary_paths must be a list")
        for path in self.primary_paths:
            if not isinstance(path, PrimaryPath):
                raise TypeError("primary_paths must contain PrimaryPath objects")

        if self.edge_type is None:
            self.edge_type = np.full(
                edge_index.shape[1],
                "knn",
                dtype="<U8",
            )
        else:
            edge_types = np.asarray(self.edge_type).reshape(-1)
            if len(edge_types) != edge_index.shape[1]:
                raise ValueError("edge_type must contain one value per directed edge")

        if self.edge_attributes is None:
            self.edge_attributes = np.empty(
                (edge_index.shape[1], 0),
                dtype=np.float64,
            )
        else:
            edge_attributes = np.asarray(
                self.edge_attributes,
                dtype=np.float64,
            )
            if edge_attributes.size == 0:
                edge_attributes = np.empty((edge_index.shape[1], 0), dtype=np.float64)
            elif edge_attributes.ndim == 1:
                edge_attributes = edge_attributes.reshape(edge_index.shape[1], -1)
            if edge_attributes.shape[0] != edge_index.shape[1]:
                raise ValueError(
                    "edge_attributes must contain one row per directed edge"
                )
            self.edge_attributes = edge_attributes

    def __len__(self) -> int:
        return len(self.positions)

    def validate_primary_paths(self) -> None:
        """Validate primary-path node ids and source edge ids against the graph."""

        edge_count = self.edge_index.shape[1]
        node_count = len(self.positions)
        for path in self.primary_paths:
            for node_id in path.node_ids:
                if node_id < 0 or node_id >= node_count:
                    raise ValueError(
                        f"Primary path contains out-of-range node id {node_id}"
                    )
            for edge_id in path.source_edge_ids:
                if edge_id < 0 or edge_id >= edge_count:
                    raise ValueError(
                        f"Primary path contains out-of-range edge id {edge_id}"
                    )


__all__ = ["NodeKind", "PrimaryPath", "ConstellationGraph"]