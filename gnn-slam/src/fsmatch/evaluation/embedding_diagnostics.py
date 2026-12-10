"""Embedding distances, dimensionality, and pooling contribution diagnostics."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def _array(values: Any, *, name: str) -> np.ndarray:
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    result = np.asarray(values, dtype=np.float64)
    if result.ndim < 2:
        raise ValueError(f"{name} must have at least two dimensions")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    return result


def _distance(
    left: np.ndarray,
    right: np.ndarray,
    metric: str,
) -> np.ndarray:
    metric = str(metric).lower()
    if metric in {"euclidean", "l2"}:
        return np.linalg.norm(left - right, axis=-1)
    if metric in {"cosine", "cos"}:
        left_norm = np.linalg.norm(left, axis=-1)
        right_norm = np.linalg.norm(right, axis=-1)
        denominator = left_norm * right_norm
        similarity = np.divide(
            np.sum(left * right, axis=-1),
            denominator,
            out=np.zeros_like(denominator, dtype=np.float64),
            where=denominator > np.finfo(np.float64).eps,
        )
        return 1.0 - np.clip(similarity, -1.0, 1.0)
    raise ValueError("metric must be 'cosine' or 'euclidean'")


def within_scene_distances(
    embeddings: Any,
    hypothesis_embeddings: Any = None,
    *,
    metric: str = "cosine",
) -> np.ndarray:
    """Compute distances within each scene.

    With ``hypothesis_embeddings``, returns paired reference-to-hypothesis
    distances for ``(scenes, dim)`` and ``(scenes, hypotheses, dim)`` inputs.
    Otherwise accepts ``(scenes, samples, dim)`` and returns each scene's
    upper-triangular pairwise distances as ``(scenes, pairs)``. A two-dimensional
    input without hypotheses is treated as one scene.
    """

    values = _array(embeddings, name="embeddings")
    if hypothesis_embeddings is not None:
        hypotheses = _array(
            hypothesis_embeddings,
            name="hypothesis_embeddings",
        )
        if values.ndim != 2 or hypotheses.ndim != 3:
            raise ValueError(
                "paired inputs must have shapes (scenes, dim) and "
                "(scenes, hypotheses, dim)"
            )
        if values.shape[0] != hypotheses.shape[0] or values.shape[1] != hypotheses.shape[2]:
            raise ValueError("reference and hypothesis embedding shapes must align")
        return _distance(values[:, None, :], hypotheses, metric)

    if values.ndim == 2:
        values = values[None, :, :]
    elif values.ndim != 3:
        raise ValueError("embeddings must have shape (scenes, samples, dim)")

    scene_count, sample_count, _ = values.shape
    left_ids, right_ids = np.triu_indices(sample_count, k=1)
    if len(left_ids) == 0:
        return np.empty((scene_count, 0), dtype=np.float64)
    return _distance(
        values[:, left_ids, :],
        values[:, right_ids, :],
        metric,
    )


def between_scene_distances(
    embeddings: Any,
    *,
    metric: str = "cosine",
) -> np.ndarray:
    """Compute pairwise distances between scene embeddings or scene means."""

    values = _array(embeddings, name="embeddings")
    if values.ndim == 3:
        if values.shape[1] == 0:
            raise ValueError("each scene must contain at least one embedding")
        values = values.mean(axis=1)
    elif values.ndim != 2:
        raise ValueError("embeddings must have shape (scenes, dim) or (scenes, samples, dim)")

    left_ids, right_ids = np.triu_indices(len(values), k=1)
    if len(left_ids) == 0:
        return np.empty((0,), dtype=np.float64)
    return _distance(values[left_ids], values[right_ids], metric)


def noise_distances(
    reference_embeddings: Any,
    noise_embeddings: Any,
    *,
    metric: str = "cosine",
) -> np.ndarray:
    """Compute paired distance from each reference to its noise embedding."""

    reference = _array(reference_embeddings, name="reference_embeddings")
    noise = _array(noise_embeddings, name="noise_embeddings")
    if reference.shape != noise.shape:
        raise ValueError("reference_embeddings and noise_embeddings must match")
    if reference.ndim != 2:
        raise ValueError("noise distance inputs must have shape (scenes, dim)")
    return _distance(reference, noise, metric)


def effective_rank(embeddings: Any) -> float:
    """Return exp(entropy) of normalized singular values of centered embeddings."""

    matrix = _array(embeddings, name="embeddings")
    if matrix.ndim != 2:
        raise ValueError("embeddings must have shape (samples, dimensions)")
    if min(matrix.shape) < 1:
        return 0.0
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    singular_values = np.linalg.svd(centered, compute_uv=False)
    total = float(np.sum(singular_values))
    if total <= np.finfo(np.float64).eps:
        return 0.0
    probabilities = singular_values / total
    positive = probabilities > 0
    entropy = -float(np.sum(probabilities[positive] * np.log(probabilities[positive])))
    return float(np.exp(entropy))


def _scalar(value: Any) -> float:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = np.asarray(value, dtype=np.float64)
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError("pooling contributions must be finite and non-empty")
    return float(np.mean(np.abs(array)))


def pooling_group_contribution(
    contributions: Any,
    *,
    groups: tuple[str, ...] = ("vehicle", "cone", "aux", "path"),
) -> dict[str, float]:
    """Return normalized group contribution ratios, including the AUX share.

    ``contributions`` may be a mapping of group norms/ratios or an encoder/model
    exposing ``contribution_ratios`` or ``contribution_norms``.
    """

    if not isinstance(contributions, Mapping):
        ratios = getattr(contributions, "contribution_ratios", None)
        if callable(ratios):
            ratios = ratios()
        if ratios:
            contributions = ratios
        else:
            norms = getattr(contributions, "contribution_norms", None)
            if callable(norms):
                norms = norms()
            contributions = norms
    if not isinstance(contributions, Mapping):
        raise TypeError("contributions must be a mapping or expose pooling contributions")

    values = {
        group: _scalar(contributions.get(group, 0.0))
        for group in groups
    }
    total = sum(values.values())
    if total <= np.finfo(np.float64).eps:
        return {group: 0.0 for group in groups}
    return {
        group: float(value / total)
        for group, value in values.items()
    }


__all__ = [
    "within_scene_distances",
    "between_scene_distances",
    "noise_distances",
    "effective_rank",
    "pooling_group_contribution",
]