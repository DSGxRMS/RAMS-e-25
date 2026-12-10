"""Colour-constrained geometric matching baseline."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

try:
    import torch
    from torch import nn
except (ImportError, OSError, RuntimeError, SyntaxError):
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


_Module = nn.Module if nn is not None else object


def _value(graph: Any, name: str, default: Any = None) -> Any:
    if isinstance(graph, Mapping):
        return graph.get(name, default)
    return getattr(graph, name, default)


def _to_numpy(value: Any, *, dtype: Any = np.float64) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _graph_parts(graph: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    if isinstance(graph, tuple) and len(graph) == 2:
        positions_array = _to_numpy(graph[0]).reshape(-1, 2)
        colours_array = _to_numpy(graph[1], dtype=np.int64).reshape(-1)
        if len(positions_array) != len(colours_array):
            raise ValueError("positions and cone_type must have matching lengths")
        return positions_array, colours_array, None

    positions = _value(graph, "xy")
    if positions is None:
        positions = _value(graph, "pos")
    if positions is None:
        positions = _value(graph, "positions")
    if positions is None:
        raise ValueError("graph must contain xy, pos, or positions")

    colours = _value(graph, "cone_type")
    if colours is None:
        colours = _value(graph, "cone_types")
    if colours is None:
        raise ValueError("graph must contain cone_type")

    positions_array = _to_numpy(positions).reshape(-1, 2)
    colours_array = _to_numpy(colours, dtype=np.int64).reshape(-1)
    if len(positions_array) != len(colours_array):
        raise ValueError("positions and cone_type must have matching lengths")
    if not np.all(np.isfinite(positions_array)):
        raise ValueError("positions must contain only finite coordinates")

    batch = _value(graph, "batch")
    if batch is not None:
        batch_array = _to_numpy(batch, dtype=np.int64).reshape(-1)
        if len(batch_array) != len(positions_array):
            raise ValueError("batch must contain one graph id per node")
        if np.any(batch_array < 0):
            raise ValueError("batch graph ids must be non-negative")
    else:
        batch_array = None

    kind = _value(graph, "kind")
    if kind is not None:
        kind_array = _to_numpy(kind, dtype=np.int64).reshape(-1)
        if len(kind_array) != len(positions_array):
            raise ValueError("kind must contain one value per node")
        # Frames and inference graphs contain cone classes alongside vehicle/AUX
        # nodes marked -1. Ignore those nodes without a valid colour.
        colours_array = np.where(kind_array == 1, colours_array, -1)

    return positions_array, colours_array, batch_array


def _split_graph(graph: Any) -> list[tuple[np.ndarray, np.ndarray]]:
    positions, colours, batch = _graph_parts(graph)
    if batch is None:
        return [(positions, colours)]
    graph_ids = np.unique(batch)
    if len(graph_ids) == 0:
        return [(positions, colours)]
    if not np.array_equal(graph_ids, np.arange(graph_ids[-1] + 1)):
        raise ValueError("batch graph ids must be contiguous and start at zero")
    return [
        (positions[batch == graph_id], colours[batch == graph_id])
        for graph_id in graph_ids
    ]


def _colour_mask(colours: np.ndarray, colour: int) -> np.ndarray:
    return colours == colour


def _nearest_correspondences(
    source: np.ndarray,
    source_colours: np.ndarray,
    target: np.ndarray,
    target_colours: np.ndarray,
    gating_distance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source_indices: list[int] = []
    target_indices: list[int] = []
    distances: list[float] = []
    for colour in sorted(set(source_colours.tolist()) & set(target_colours.tolist())):
        source_ids = np.flatnonzero(_colour_mask(source_colours, colour))
        target_ids = np.flatnonzero(_colour_mask(target_colours, colour))
        if not len(source_ids) or not len(target_ids):
            continue
        local_distances, local_targets = cKDTree(target[target_ids]).query(
            source[source_ids],
            k=1,
            distance_upper_bound=gating_distance,
        )
        valid = np.isfinite(local_distances) & (local_targets < len(target_ids))
        source_indices.extend(source_ids[valid].tolist())
        target_indices.extend(target_ids[local_targets[valid]].tolist())
        distances.extend(local_distances[valid].astype(float).tolist())
    return (
        np.asarray(source_indices, dtype=np.int64),
        np.asarray(target_indices, dtype=np.int64),
        np.asarray(distances, dtype=np.float64),
    )


def _rigid_transform(
    source: np.ndarray,
    target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    source_center = np.mean(source, axis=0)
    target_center = np.mean(target, axis=0)
    source_centered = source - source_center
    target_centered = target - target_center
    covariance = source_centered.T @ target_centered
    left, _, right_transpose = np.linalg.svd(covariance)
    rotation = right_transpose.T @ left.T
    if np.linalg.det(rotation) < 0:
        right_transpose[-1, :] *= -1
        rotation = right_transpose.T @ left.T
    translation = target_center - source_center @ rotation
    return rotation, translation


class ColourICP(_Module):
    """Score hypotheses by colour-matched, gated geometric residuals.

    The returned values are negative residuals, so larger scores indicate a
    better match. By default residuals are computed in the input coordinates.
    Setting ``refine=True`` enables an ICP-style rigid alignment initialized
    from those coordinates.
    """

    def __init__(
        self,
        gating_distance: float = 2.0,
        trim_fraction: float = 0.8,
        *,
        refine: bool = False,
        max_iterations: int = 20,
        tolerance: float = 1e-5,
    ) -> None:
        if nn is not None:
            super().__init__()
        if not np.isfinite(gating_distance) or gating_distance <= 0:
            raise ValueError("gating_distance must be finite and positive")
        if not np.isfinite(trim_fraction) or not 0 < trim_fraction <= 1:
            raise ValueError("trim_fraction must be in (0, 1]")
        if max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and non-negative")
        self.gating_distance = float(gating_distance)
        self.trim_fraction = float(trim_fraction)
        self.refine = bool(refine)
        self.max_iterations = int(max_iterations)
        self.tolerance = float(tolerance)

    def _refine(
        self,
        reference_xy: np.ndarray,
        reference_colours: np.ndarray,
        hypothesis_xy: np.ndarray,
        hypothesis_colours: np.ndarray,
    ) -> np.ndarray:
        aligned = hypothesis_xy.copy()
        for _ in range(self.max_iterations):
            source_ids, target_ids, distances = _nearest_correspondences(
                aligned,
                hypothesis_colours,
                reference_xy,
                reference_colours,
                self.gating_distance,
            )
            if len(source_ids) < 2:
                break
            keep_count = max(2, int(np.ceil(len(distances) * self.trim_fraction)))
            selected = np.argsort(distances, kind="stable")[:keep_count]
            source_ids = source_ids[selected]
            target_ids = target_ids[selected]
            rotation, translation = _rigid_transform(
                aligned[source_ids],
                reference_xy[target_ids],
            )
            updated = aligned @ rotation + translation
            shift = float(np.sqrt(np.mean(np.sum((updated - aligned) ** 2, axis=1))))
            aligned = updated
            if shift <= self.tolerance:
                break
        return aligned

    def score_pair(self, reference: Any, hypothesis: Any) -> float:
        """Return one scalar score for a reference/hypothesis graph pair."""

        reference_xy, reference_colours, _ = _graph_parts(reference)
        hypothesis_xy, hypothesis_colours, _ = _graph_parts(hypothesis)

        valid_reference = (reference_colours >= 0) & (reference_colours <= 3)
        valid_hypothesis = (hypothesis_colours >= 0) & (hypothesis_colours <= 3)
        reference_xy = reference_xy[valid_reference]
        reference_colours = reference_colours[valid_reference]
        hypothesis_xy = hypothesis_xy[valid_hypothesis]
        hypothesis_colours = hypothesis_colours[valid_hypothesis]

        if self.refine and len(reference_xy) and len(hypothesis_xy):
            hypothesis_xy = self._refine(
                reference_xy,
                reference_colours,
                hypothesis_xy,
                hypothesis_colours,
            )

        residuals: list[np.ndarray] = []
        for source_xy, source_colours, target_xy, target_colours in (
            (
                hypothesis_xy,
                hypothesis_colours,
                reference_xy,
                reference_colours,
            ),
            (
                reference_xy,
                reference_colours,
                hypothesis_xy,
                hypothesis_colours,
            ),
        ):
            source_ids, _, distances = _nearest_correspondences(
                source_xy,
                source_colours,
                target_xy,
                target_colours,
                self.gating_distance,
            )
            # Unmatched points remain in the residual distribution at the gate
            # distance rather than vanishing from the score.
            counts_by_colour = {
                colour: int(np.count_nonzero(source_colours == colour))
                for colour in np.unique(source_colours)
            }
            matched_counts = {
                colour: int(np.count_nonzero(source_colours[source_ids] == colour))
                for colour in counts_by_colour
            }
            for colour, count in counts_by_colour.items():
                missing = count - matched_counts[colour]
                if missing > 0:
                    distances = np.concatenate(
                        (
                            distances,
                            np.full(missing, self.gating_distance, dtype=np.float64),
                        )
                    )
            if len(distances):
                residuals.append(distances)

        if not residuals:
            return -self.gating_distance
        values = np.concatenate(residuals)
        values.sort()
        keep_count = max(1, int(np.ceil(len(values) * self.trim_fraction)))
        trimmed = values[:keep_count]
        rms = float(np.sqrt(np.mean(np.square(trimmed))))
        return -rms

    def forward(
        self,
        reference: Any,
        hypotheses: Sequence[Any] | Any,
    ) -> Any:
        """Return scores shaped ``(batch_size, hypothesis_count)``."""

        if isinstance(hypotheses, (list, tuple)):
            hypothesis_graphs = list(hypotheses)
        else:
            hypothesis_graphs = [hypotheses]
        if not hypothesis_graphs:
            raise ValueError("hypotheses must not be empty")

        reference_batch = _split_graph(reference)
        hypothesis_batches = [_split_graph(graph) for graph in hypothesis_graphs]
        batch_size = len(reference_batch)
        if any(len(batch) != batch_size for batch in hypothesis_batches):
            raise ValueError("reference and hypothesis batch sizes must match")

        scores = np.asarray(
            [
                [
                    self.score_pair(
                        reference_batch[batch_index],
                        hypothesis_batches[hypothesis_index][batch_index],
                    )
                    for hypothesis_index in range(len(hypothesis_graphs))
                ]
                for batch_index in range(batch_size)
            ],
            dtype=np.float32,
        )
        if torch is not None:
            return torch.as_tensor(scores, dtype=torch.float32)
        return scores

    __call__ = _Module.__call__ if nn is not None else forward

    def rank(self, reference: Any, hypotheses: Sequence[Any] | Any) -> Any:
        """Return candidate indices ordered from best to worst."""

        scores = self.forward(reference, hypotheses)
        if torch is not None and isinstance(scores, torch.Tensor):
            return torch.argsort(scores, dim=1, descending=True)
        return np.argsort(-np.asarray(scores), axis=1)

    score = forward


ColorICP = ColourICP
ColourConstrainedICP = ColourICP


__all__ = ["ColourICP", "ColorICP", "ColourConstrainedICP"]