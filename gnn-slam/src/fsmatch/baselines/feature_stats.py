"""Hand-crafted constellation descriptors and a gradient-boosted baseline."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
import sklearn
import numpy as np

try:
    import torch
    from torch import nn
except (ImportError, OSError, RuntimeError, SyntaxError):
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


_Module = nn.Module if nn is not None else object
_COLOUR_IDS = (0, 1, 2, 3)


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
        positions = _to_numpy(graph[0]).reshape(-1, 2)
        colours = _to_numpy(graph[1], dtype=np.int64).reshape(-1)
        if len(positions) != len(colours):
            raise ValueError("positions and cone_type must have matching lengths")
        return positions, colours, None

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

    positions = _to_numpy(positions).reshape(-1, 2)
    colours = _to_numpy(colours, dtype=np.int64).reshape(-1)
    if len(positions) != len(colours):
        raise ValueError("positions and cone_type must have matching lengths")
    if not np.all(np.isfinite(positions)):
        raise ValueError("positions must contain only finite coordinates")

    kind = _value(graph, "kind")
    if kind is not None:
        kind_array = _to_numpy(kind, dtype=np.int64).reshape(-1)
        if len(kind_array) != len(positions):
            raise ValueError("kind must contain one value per node")
        colours = np.where(kind_array == 1, colours, -1)

    batch = _value(graph, "batch")
    if batch is not None:
        batch = _to_numpy(batch, dtype=np.int64).reshape(-1)
        if len(batch) != len(positions):
            raise ValueError("batch must contain one graph id per node")
        if np.any(batch < 0):
            raise ValueError("batch graph ids must be non-negative")
    return positions, colours, batch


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


def _is_graph(value: Any) -> bool:
    return any(
        _value(value, name) is not None
        for name in ("xy", "pos", "positions")
    )


class FeatureStatsRanker(_Module):
    """Score graph pairs from histograms/statistics or a fitted regressor.

    Hand-crafted scores are negative descriptor distances. A fitted
    ``GradientBoostingRegressor`` predicts the pose-error target and its
    negative prediction is used as the score, keeping larger-is-better
    semantics consistent with the Siamese ranker.
    """

    def __init__(
        self,
        *,
        range_bins: int = 10,
        bearing_bins: int = 12,
        max_range: float = 20.0,
        learned: bool = False,
        regressor: Any = None,
        n_estimators: int = 100,
        max_depth: int = 2,
        learning_rate: float = 0.05,
        random_state: int = 42,
        pose_error_mode: str = "rms_cone_displacement",
        reference_radius: float = 10.0,
    ) -> None:
        if nn is not None:
            super().__init__()
        if range_bins < 1 or bearing_bins < 1:
            raise ValueError("range_bins and bearing_bins must be positive")
        if not np.isfinite(max_range) or max_range <= 0:
            raise ValueError("max_range must be finite and positive")
        if n_estimators < 1 or max_depth < 1 or learning_rate <= 0:
            raise ValueError("regressor parameters must be positive")

        self.range_bins = int(range_bins)
        self.bearing_bins = int(bearing_bins)
        self.max_range = float(max_range)
        self.learned = bool(learned or regressor is not None)
        self.regressor = regressor
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.random_state = int(random_state)
        self.pose_error_mode = str(pose_error_mode)
        self.reference_radius = float(reference_radius)

    def describe(self, frame: Any) -> np.ndarray:
        """Return normalized range/bearing histograms, counts, and spacing."""

        positions, colours, _ = _graph_parts(frame)
        valid = np.isin(colours, _COLOUR_IDS)
        positions = positions[valid]
        colours = colours[valid]

        descriptor: list[float] = []
        for colour in _COLOUR_IDS:
            colour_positions = positions[colours == colour]
            count = len(colour_positions)
            ranges = np.linalg.norm(colour_positions, axis=1)
            bearings = np.arctan2(
                colour_positions[:, 1],
                colour_positions[:, 0],
            )
            range_histogram = np.histogram(
                ranges,
                bins=self.range_bins,
                range=(0.0, self.max_range),
            )[0].astype(np.float64)
            bearing_histogram = np.histogram(
                bearings,
                bins=self.bearing_bins,
                range=(-np.pi, np.pi),
            )[0].astype(np.float64)
            if count:
                range_histogram /= count
                bearing_histogram /= count

            descriptor.extend(range_histogram.tolist())
            descriptor.extend(bearing_histogram.tolist())
            descriptor.append(float(np.log1p(count)))

            if count > 1:
                delta = colour_positions[:, None, :] - colour_positions[None, :, :]
                distances = np.linalg.norm(delta, axis=-1)
                np.fill_diagonal(distances, np.inf)
                spacing = float(np.mean(np.min(distances, axis=1)))
            else:
                spacing = 0.0
            descriptor.append(spacing / self.max_range)
        total_count = len(positions)
        descriptor.append(float(np.log1p(total_count)))
        return np.asarray(descriptor, dtype=np.float64)

    def pair_features(self, reference: Any, hypothesis: Any) -> np.ndarray:
        """Build symmetric pair features from absolute differences/products."""

        reference_descriptor = self.describe(reference)
        hypothesis_descriptor = self.describe(hypothesis)
        return np.concatenate(
            (
                np.abs(reference_descriptor - hypothesis_descriptor),
                reference_descriptor * hypothesis_descriptor,
            )
        )

    def distance(self, reference: Any, hypothesis: Any) -> float:
        """Return RMS descriptor distance between a graph pair."""

        reference_descriptor = self.describe(reference)
        hypothesis_descriptor = self.describe(hypothesis)
        difference = reference_descriptor - hypothesis_descriptor
        return float(np.sqrt(np.mean(np.square(difference))))

    @staticmethod
    def _pose_error_targets(values: Any, mode: str, reference_radius: float) -> np.ndarray:
        if hasattr(values, "dx") and hasattr(values, "dy") and hasattr(values, "dyaw"):
            values = [values]
        if isinstance(values, Sequence) and values and all(
            hasattr(value, "dx") and hasattr(value, "dy") and hasattr(value, "dyaw")
            for value in values
        ):
            from fsmatch.data.pose_error import pose_error_scalar

            targets = np.asarray(
                [
                    pose_error_scalar(
                        value.dx,
                        value.dy,
                        value.dyaw,
                        mode=mode,
                        reference_radius=reference_radius,
                    )
                    for value in values
                ],
                dtype=np.float64,
            )
        else:
            targets = np.asarray(values, dtype=np.float64).reshape(-1)
        if len(targets) == 0 or not np.all(np.isfinite(targets)):
            raise ValueError("pose_errors must be non-empty and finite")
        if np.any(targets < 0):
            raise ValueError("pose_errors must be non-negative")
        return targets

    def _training_pairs(
        self,
        references: Any,
        hypotheses: Any,
        targets: np.ndarray,
    ) -> tuple[list[Any], list[Any], np.ndarray]:
        if _is_graph(references):
            reference_list = [references]
        else:
            reference_list = list(references)

        if _is_graph(hypotheses):
            hypothesis_list = [hypotheses]
        else:
            hypothesis_list = list(hypotheses)

        pair_references: list[Any] = []
        pair_hypotheses: list[Any] = []
        pair_targets: list[float] = []

        if len(reference_list) == 1 and len(hypothesis_list) > 1 and all(
            _is_graph(item) for item in hypothesis_list
        ):
            if len(targets) != len(hypothesis_list):
                raise ValueError("pose_errors must contain one target per pair")
            pair_references = [reference_list[0]] * len(hypothesis_list)
            pair_hypotheses = hypothesis_list
            pair_targets = targets.tolist()
        elif len(reference_list) == len(hypothesis_list) and all(
            _is_graph(item) for item in hypothesis_list
        ):
            if len(targets) != len(reference_list):
                raise ValueError("pose_errors must contain one target per pair")
            pair_references = reference_list
            pair_hypotheses = hypothesis_list
            pair_targets = targets.tolist()
        else:
            if len(reference_list) != len(hypothesis_list):
                raise ValueError(
                    "references and hypothesis groups must have matching lengths"
                )
            target_index = 0
            for reference, group in zip(reference_list, hypothesis_list):
                group_list = [group] if _is_graph(group) else list(group)
                if not all(_is_graph(item) for item in group_list):
                    raise TypeError("each hypothesis group must contain graph-like frames")
                if target_index + len(group_list) > len(targets):
                    raise ValueError("pose_errors must contain one target per pair")
                pair_references.extend([reference] * len(group_list))
                pair_hypotheses.extend(group_list)
                pair_targets.extend(
                    targets[target_index:target_index + len(group_list)].tolist()
                )
                target_index += len(group_list)
            if target_index != len(targets):
                raise ValueError("pose_errors must contain one target per pair")

        if not pair_references:
            raise ValueError("at least one training pair is required")
        return pair_references, pair_hypotheses, np.asarray(pair_targets)

    def fit(
        self,
        references: Any,
        hypotheses: Any,
        pose_errors: Any,
    ) -> "FeatureStatsRanker":
        """Fit a gradient-boosted regressor on self-supervised pose errors."""

        targets = self._pose_error_targets(
            pose_errors,
            self.pose_error_mode,
            self.reference_radius,
        )
        pair_references, pair_hypotheses, targets = self._training_pairs(
            references,
            hypotheses,
            targets,
        )

        if self.regressor is None:
            try:
                from sklearn.ensemble import GradientBoostingRegressor
            except ImportError as error:
                raise ImportError(
                    "scikit-learn is required for the learned feature-statistics baseline"
                ) from error
            self.regressor = GradientBoostingRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                random_state=self.random_state,
            )

        features = np.vstack(
            [
                self.pair_features(reference, hypothesis)
                for reference, hypothesis in zip(
                    pair_references,
                    pair_hypotheses,
                )
            ]
        )
        self.regressor.fit(features, targets)
        self.learned = True
        return self

    def score_pair(self, reference: Any, hypothesis: Any) -> float:
        """Return one higher-is-better score for a graph pair."""

        if self.learned:
            if self.regressor is None or not hasattr(self.regressor, "predict"):
                raise RuntimeError("learned baseline must be fitted before scoring")
            features = self.pair_features(reference, hypothesis).reshape(1, -1)
            prediction = float(np.asarray(self.regressor.predict(features)).reshape(-1)[0])
            if not np.isfinite(prediction):
                raise ValueError("regressor returned a non-finite pose-error estimate")
            return -prediction
        return -self.distance(reference, hypothesis)

    def forward(self, reference: Any, hypotheses: Sequence[Any] | Any) -> Any:
        """Return scores shaped ``(batch_size, hypothesis_count)``."""

        hypothesis_graphs = (
            list(hypotheses)
            if isinstance(hypotheses, (list, tuple))
            else [hypotheses]
        )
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
        scores = self.forward(reference, hypotheses)
        if torch is not None and isinstance(scores, torch.Tensor):
            return torch.argsort(scores, dim=1, descending=True)
        return np.argsort(-np.asarray(scores), axis=1)

    score = forward


FeatureStats = FeatureStatsRanker
FeatureStatsBaseline = FeatureStatsRanker


__all__ = ["FeatureStatsRanker", "FeatureStats", "FeatureStatsBaseline"]