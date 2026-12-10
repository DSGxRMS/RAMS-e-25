"""Kernel density utilities for coupled shared-field sampling.

Density values are Poisson point-process rates with units ``m^-2``.
Kernel sigma values are in metres, and point/cone coordinates are metres.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree


def _as_points(value: ArrayLike) -> NDArray[np.float64]:
    points = np.asarray(value, dtype=np.float64)
    if points.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    points = points.reshape(-1, 2)
    if not np.all(np.isfinite(points)):
        raise ValueError("points must contain finite coordinates")
    return points


def _config_value(
    cfg: Any,
    section_name: str,
    key: str,
    default: float,
) -> float:
    section = getattr(cfg, section_name, None)
    if section is not None:
        value = getattr(section, key, None)
        if value is not None:
            return float(value)
    if isinstance(cfg, Mapping):
        section_value = cfg.get(section_name, {})
        if isinstance(section_value, Mapping) and key in section_value:
            return float(section_value[key])
        if key in cfg:
            return float(cfg[key])
    return float(default)


def density_fn(
    points: ArrayLike,
    cones_xy: ArrayLike,
    vehicle_xy: ArrayLike = (0.0, 0.0),
    cfg: Any = None,
) -> NDArray[np.float64]:
    """Return density enhancement in ``m^-2`` at each point.

    The result is ``lambda_bg + sum(A_c * exp(-||p-c||^2/(2 sigma^2)))``.
    Cone colours are optional: type 0 blue, 1 yellow, 2 small orange, and
    3 large orange.  Missing per-colour amplitudes fall back to the cone
    amplitude.
    """

    point_array = _as_points(points)
    cone_array = _as_points(cones_xy)
    vehicle_array = _as_points(vehicle_xy)
    if len(vehicle_array) != 1:
        raise ValueError("vehicle_xy must contain exactly one (x, y) position")

    lambda_bg = _config_value(cfg, "sampling", "lambda_bg", 0.02)
    sigma = _config_value(cfg, "sampling", "sigma_m", 1.5)
    cone_amplitude = _config_value(cfg, "sampling", "cone_amplitude", 0.08)
    vehicle_amplitude = _config_value(cfg, "sampling", "vehicle_amplitude", 0.0)

    if lambda_bg < 0:
        raise ValueError("lambda_bg must be non-negative")
    if sigma <= 0:
        raise ValueError("sigma_m must be positive")
    if cone_amplitude < 0 or vehicle_amplitude < 0:
        raise ValueError("Density amplitudes must be non-negative")

    density = np.full(len(point_array), lambda_bg, dtype=np.float64)
    if len(point_array) == 0:
        return density

    cone_types = None
    if isinstance(cfg, Mapping):
        cone_types = cfg.get("cone_types")
    else:
        cone_types = getattr(cfg, "cone_types", None)

    if len(cone_array):
        differences = point_array[:, None, :] - cone_array[None, :, :]
        squared_distance = np.sum(differences * differences, axis=2)
        kernels = np.exp(-squared_distance / (2.0 * sigma * sigma))

        amplitudes = np.full(len(cone_array), cone_amplitude, dtype=np.float64)
        if isinstance(cone_types, Sequence) and not isinstance(cone_types, (str, bytes)):
            types = np.asarray(cone_types).reshape(-1)
            if len(types) == len(cone_array):
                for cone_type in range(4):
                    key = (
                        f"amplitude_blue"
                        if cone_type == 0
                        else f"amplitude_yellow"
                        if cone_type == 1
                        else f"amplitude_small_orange"
                        if cone_type == 2
                        else f"amplitude_large_orange"
                    )
                    amplitude = _config_value(cfg, "sampling", key, cone_amplitude)
                    amplitudes[types == cone_type] = amplitude

        density += kernels @ amplitudes

    if vehicle_amplitude > 0:
        vehicle_distance = np.sum(
            (point_array - vehicle_array[0]) ** 2,
            axis=1,
        )
        density += vehicle_amplitude * np.exp(
            -vehicle_distance / (2.0 * sigma * sigma)
        )
    return density


def local_density_estimate(
    points: ArrayLike,
    radius: float,
    *,
    weights: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Estimate local count density in ``m^-2`` using cKDTree radius queries.

    When weights are omitted, the result is ``count / (pi radius^2)``.
    Otherwise, the sum of weights in each radius disk is divided by the disk
    area.
    """

    point_array = _as_points(points)
    if radius <= 0:
        raise ValueError("radius must be positive")

    density = np.zeros(len(point_array), dtype=np.float64)
    if len(point_array) == 0:
        return density

    if weights is None:
        weight_array = np.ones(len(point_array), dtype=np.float64)
    else:
        weight_array = np.asarray(weights, dtype=np.float64).reshape(-1)
        if len(weight_array) != len(point_array):
            raise ValueError("weights must have one value per point")
        if not np.all(np.isfinite(weight_array)):
            raise ValueError("weights must be finite")

    tree = cKDTree(point_array)
    neighbour_indices = tree.query_ball_point(point_array, r=radius)
    disk_area = np.pi * radius * radius
    for index, indices in enumerate(neighbour_indices):
        if indices:
            density[index] = float(
                np.sum(weight_array[np.asarray(indices, dtype=np.int64)])
            ) / disk_area
    return density


__all__ = ["density_fn", "local_density_estimate"]