"""Ranking and selected-pose evaluation metrics."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np


def _scores_array(scores: Any) -> np.ndarray:
    if hasattr(scores, "records"):
        scores = [
            record.score
            for record in scores.records
        ]
    elif isinstance(scores, Mapping):
        if "scores" in scores:
            scores = scores["scores"]
        elif "records" in scores:
            scores = [
                record["score"] if isinstance(record, Mapping) else record.score
                for record in scores["records"]
            ]
    if hasattr(scores, "detach"):
        scores = scores.detach().cpu().numpy()
    array = np.asarray(scores, dtype=np.float64)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2 or array.shape[1] == 0:
        raise ValueError("scores must have shape (scenes, hypotheses)")
    if not np.all(np.isfinite(array)):
        raise ValueError("scores must contain only finite values")
    return array


def _numeric_targets(values: Any, *, name: str) -> np.ndarray:
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError):
        array = np.asarray(values, dtype=object)
        converted = np.empty(array.shape, dtype=np.float64)
        for index, value in np.ndenumerate(array):
            if hasattr(value, "dx") and hasattr(value, "dy") and hasattr(value, "dyaw"):
                from fsmatch.data.pose_error import pose_error_scalar

                converted[index] = pose_error_scalar(
                    value.dx,
                    value.dy,
                    value.dyaw,
                )
            elif isinstance(value, Sequence) and len(value) >= 3:
                from fsmatch.data.pose_error import pose_error_scalar

                converted[index] = pose_error_scalar(*value[:3])
            else:
                raise ValueError(f"{name} must contain numeric values or PoseError objects")
        array = converted
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _error_matrix(
    errors: Any,
    scene_count: int,
    hypothesis_count: int,
    *,
    name: str,
) -> np.ndarray:
    try:
        raw = np.asarray(errors, dtype=np.float64)
    except (TypeError, ValueError):
        raw = np.asarray(errors, dtype=object)
    has_pose_components = (
        raw.ndim >= 3
        and raw.shape[-1] == 3
        and raw.shape[:2] == (scene_count, hypothesis_count)
    ) or (
        raw.ndim == 2
        and raw.shape == (hypothesis_count, 3)
        and scene_count == 1
    ) or (
        raw.ndim == 2
        and raw.shape == (scene_count, 3)
        and hypothesis_count == 1
    )
    if has_pose_components:
        from fsmatch.data.pose_error import pose_error_scalar

        if raw.ndim == 2:
            raw = raw.reshape(scene_count, hypothesis_count, 3)
        array = np.asarray(
            [
                pose_error_scalar(*components)
                for components in raw.reshape(-1, 3)
            ],
            dtype=np.float64,
        ).reshape(raw.shape[:-1])
    else:
        array = _numeric_targets(errors, name=name)
    if array.ndim == 1:
        if scene_count == 1 and len(array) == hypothesis_count:
            array = array.reshape(1, -1)
        elif hypothesis_count == 1 and len(array) == scene_count:
            array = array.reshape(-1, 1)
    if array.shape != (scene_count, hypothesis_count):
        raise ValueError(
            f"{name} must have shape ({scene_count}, {hypothesis_count})"
        )
    return array


def _target_mask(
    targets: Any,
    scene_count: int,
    hypothesis_count: int,
) -> np.ndarray:
    try:
        raw_targets = np.asarray(targets, dtype=np.float64)
    except (TypeError, ValueError):
        raw_targets = np.asarray(targets, dtype=object)
    has_pose_components = (
        raw_targets.ndim >= 3
        and raw_targets.shape[-1] == 3
        and raw_targets.shape[:2] == (scene_count, hypothesis_count)
    ) or (
        raw_targets.ndim == 2
        and raw_targets.shape == (hypothesis_count, 3)
        and scene_count == 1
    ) or (
        raw_targets.ndim == 2
        and raw_targets.shape == (scene_count, 3)
        and hypothesis_count == 1
    )
    if has_pose_components:
        from fsmatch.data.pose_error import pose_error_scalar

        if raw_targets.ndim == 2:
            raw_targets = raw_targets.reshape(scene_count, hypothesis_count, 3)
        target_array = np.asarray(
            [
                pose_error_scalar(*components)
                for components in raw_targets.reshape(-1, 3)
            ],
            dtype=np.float64,
        ).reshape(raw_targets.shape[:-1])
    else:
        target_array = _numeric_targets(targets, name="targets")
    if target_array.shape == (scene_count, hypothesis_count):
        best = np.min(target_array, axis=1, keepdims=True)
        return np.isclose(target_array, best, rtol=1e-9, atol=1e-12)
    if target_array.ndim == 0:
        target_array = target_array.reshape(1)
    if target_array.shape == (scene_count,):
        indices = target_array.astype(np.int64)
        if not np.array_equal(indices, target_array):
            raise ValueError("target indices must be integers")
        if np.any(indices < 0) or np.any(indices >= hypothesis_count):
            raise ValueError("target index is out of range")
        mask = np.zeros((scene_count, hypothesis_count), dtype=bool)
        mask[np.arange(scene_count), indices] = True
        return mask
    raise ValueError(
        "targets must be one oracle index per scene or pose errors per hypothesis"
    )


def _rankdata(values: np.ndarray) -> np.ndarray:
    """Return one-based average ranks, assigning average ranks to ties."""

    values = np.asarray(values, dtype=np.float64).reshape(-1)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = (start + 1 + stop) / 2.0
        start = stop
    return ranks


def _pearson(left: np.ndarray, right: np.ndarray) -> float:
    left_centered = left - np.mean(left)
    right_centered = right - np.mean(right)
    denominator = float(
        np.sqrt(
            np.sum(left_centered**2)
            * np.sum(right_centered**2)
        )
    )
    if denominator <= np.finfo(np.float64).eps:
        return 0.0
    return float(np.sum(left_centered * right_centered) / denominator)


def top_k_accuracy(
    scores: Any,
    targets: Any = None,
    k: int = 1,
    *,
    pose_errors: Any = None,
) -> float:
    """Fraction of scenes with an oracle candidate ranked in the top ``k``."""

    score_array = _scores_array(scores)
    if pose_errors is not None:
        if targets is not None:
            raise ValueError("provide targets or pose_errors, not both")
        targets = pose_errors
    if targets is None:
        raise ValueError("targets or pose_errors are required")
    if isinstance(k, bool) or int(k) != k or k < 1:
        raise ValueError("k must be a positive integer")
    k = min(int(k), score_array.shape[1])
    target_mask = _target_mask(
        targets,
        score_array.shape[0],
        score_array.shape[1],
    )
    order = np.argsort(-score_array, axis=1, kind="stable")[:, :k]
    correct = np.take_along_axis(target_mask, order, axis=1).any(axis=1)
    return float(np.mean(correct))


def mean_rank(
    scores: Any,
    targets: Any = None,
    *,
    pose_errors: Any = None,
) -> float:
    """Mean rank of the oracle-best candidate; tied scores use average rank."""

    score_array = _scores_array(scores)
    if pose_errors is not None:
        if targets is not None:
            raise ValueError("provide targets or pose_errors, not both")
        targets = pose_errors
    if targets is None:
        raise ValueError("targets or pose_errors are required")
    target_mask = _target_mask(
        targets,
        score_array.shape[0],
        score_array.shape[1],
    )
    ranks = np.vstack(
        [_rankdata(-scene_scores) for scene_scores in score_array]
    )
    per_scene_rank = np.asarray(
        [
            float(np.mean(scene_ranks[scene_targets]))
            for scene_ranks, scene_targets in zip(ranks, target_mask)
        ],
        dtype=np.float64,
    )
    return float(np.mean(per_scene_rank))


def spearman_per_scene(scores: Any, pose_errors: Any) -> np.ndarray:
    """Spearman score/error correlation for each scene, averaging tied ranks."""

    score_array = _scores_array(scores)
    error_array = _error_matrix(
        pose_errors,
        score_array.shape[0],
        score_array.shape[1],
        name="pose_errors",
    )
    return np.asarray(
        [
            _pearson(
                _rankdata(scene_scores),
                _rankdata(-scene_errors),
            )
            for scene_scores, scene_errors in zip(score_array, error_array)
        ],
        dtype=np.float64,
    )


def _pose_components(
    errors: Any,
    expected_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    try:
        numeric = np.asarray(errors, dtype=np.float64)
    except (TypeError, ValueError):
        numeric = np.asarray(errors, dtype=object)
    if (
        numeric.ndim == 1
        and expected_shape[0] == 1
        and len(numeric) == expected_shape[1]
    ):
        numeric = numeric.reshape(expected_shape)
    if numeric.shape == expected_shape and numeric.dtype == object:
        translation = np.empty(expected_shape, dtype=np.float64)
        yaw = np.empty(expected_shape, dtype=np.float64)
        for index, value in np.ndenumerate(numeric):
            if hasattr(value, "dx") and hasattr(value, "dy") and hasattr(value, "dyaw"):
                dx, dy, dyaw = value.dx, value.dy, value.dyaw
            elif isinstance(value, Sequence) and len(value) >= 3:
                dx, dy, dyaw = value[:3]
            else:
                raise ValueError(
                    "pose_errors must contain PoseError objects or (dx, dy, dyaw) values"
                )
            translation[index] = np.hypot(float(dx), float(dy))
            yaw[index] = float(dyaw)
    elif numeric.shape == expected_shape:
        translation = np.abs(numeric)
        yaw = numeric
    elif (
        numeric.ndim >= 3
        and numeric.shape[:2] == expected_shape
        and numeric.shape[-1] >= 3
    ):
        translation = np.linalg.norm(numeric[..., :2], axis=-1)
        yaw = numeric[..., 2]
    elif (
        numeric.ndim == 2
        and expected_shape[0] == 1
        and numeric.shape == (expected_shape[1], 3)
    ):
        numeric = numeric.reshape(1, expected_shape[1], 3)
        translation = np.linalg.norm(numeric[..., :2], axis=-1)
        yaw = numeric[..., 2]
    elif (
        numeric.ndim == 2
        and expected_shape[1] == 1
        and numeric.shape == (expected_shape[0], 3)
    ):
        numeric = numeric.reshape(expected_shape[0], 1, 3)
        translation = np.linalg.norm(numeric[..., :2], axis=-1)
        yaw = numeric[..., 2]
    elif numeric.dtype != object:
        raise ValueError(
            "pose_errors must be a scalar error matrix or contain (dx, dy, dyaw) values"
        )
    else:
        raise ValueError("PoseError values must match the score matrix shape")
    if not np.all(np.isfinite(translation)) or not np.all(np.isfinite(yaw)):
        raise ValueError("pose_errors must contain only finite values")
    yaw = np.abs((yaw + np.pi) % (2 * np.pi) - np.pi)
    return translation, yaw


def _selected_error(scores: Any, errors: Any, *, component: str) -> np.ndarray:
    score_array = _scores_array(scores)
    if component == "scalar":
        error_array = _error_matrix(
            errors,
            score_array.shape[0],
            score_array.shape[1],
            name="pose_errors",
        )
    else:
        translation, yaw = _pose_components(
            errors,
            (score_array.shape[0], score_array.shape[1]),
        )
        error_array = _error_matrix(
            translation if component == "translation" else yaw,
            score_array.shape[0],
            score_array.shape[1],
            name=f"{component}_errors",
        )
    selected = np.argmax(score_array, axis=1)
    return error_array[np.arange(len(selected)), selected]


def selected_translation_error(scores: Any, pose_errors: Any) -> float:
    """Mean translation magnitude for each scene's highest-scored hypothesis."""

    return float(np.mean(_selected_error(scores, pose_errors, component="translation")))


def selected_yaw_error(scores: Any, pose_errors: Any) -> float:
    """Mean absolute wrapped yaw error for each selected hypothesis (radians)."""

    return float(np.mean(_selected_error(scores, pose_errors, component="yaw")))


def oracle_gap(scores: Any, pose_errors: Any) -> float:
    """Mean selected pose error minus the oracle-best error per scene."""

    score_array = _scores_array(scores)
    error_array = _error_matrix(
        pose_errors,
        score_array.shape[0],
        score_array.shape[1],
        name="pose_errors",
    )
    selected = np.argmax(score_array, axis=1)
    selected_error = error_array[np.arange(len(selected)), selected]
    return float(np.mean(selected_error - np.min(error_array, axis=1)))


def bootstrap_confidence_interval(
    values: Any,
    *,
    confidence_level: float = 0.95,
    n_bootstrap: int = 2000,
    seed: int = 42,
    statistic: Callable[[np.ndarray], float] = np.mean,
    resample_seeds: bool = True,
) -> tuple[float, float]:
    """Percentile bootstrap interval over scenes and, optionally, seeds.

    A one-dimensional input is resampled over scenes. For a two-dimensional
    ``(scenes, seeds)`` input, both axes are independently resampled when
    ``resample_seeds`` is enabled.
    """

    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 0 or array.shape[0] == 0:
        raise ValueError("values must contain at least one scene")
    if array.ndim > 2:
        raise ValueError("values must have shape (scenes,) or (scenes, seeds)")
    if not np.all(np.isfinite(array)):
        raise ValueError("values must contain only finite values")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")
    if isinstance(n_bootstrap, bool) or n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")

    rng = np.random.default_rng(seed)
    estimates = np.empty(int(n_bootstrap), dtype=np.float64)
    for iteration in range(int(n_bootstrap)):
        scene_indices = rng.integers(0, array.shape[0], size=array.shape[0])
        sample = array[scene_indices]
        if sample.ndim == 2 and resample_seeds:
            seed_indices = rng.integers(0, sample.shape[1], size=sample.shape[1])
            sample = sample[:, seed_indices]
        estimates[iteration] = float(statistic(sample))

    alpha = (1.0 - confidence_level) / 2.0
    lower, upper = np.quantile(estimates, [alpha, 1.0 - alpha])
    return float(lower), float(upper)


bootstrap_ci = bootstrap_confidence_interval


__all__ = [
    "top_k_accuracy",
    "mean_rank",
    "spearman_per_scene",
    "selected_translation_error",
    "selected_yaw_error",
    "oracle_gap",
    "bootstrap_confidence_interval",
    "bootstrap_ci",
]