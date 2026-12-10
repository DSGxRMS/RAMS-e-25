"""Physically meaningful pose-error metrics.

This module is used by data generation and evaluation.  Feature and model
modules must not import it, so ground-truth pose error cannot enter learned
representations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PoseError:
    """SE(2) pose error as local-frame translations and yaw."""

    dx: float
    dy: float
    dyaw: float

    def __post_init__(self) -> None:
        values = np.asarray((self.dx, self.dy, self.dyaw), dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError("Pose error components must be finite")


def _reference_ring(radius: float, num_points: int) -> np.ndarray:
    if radius < 0:
        raise ValueError("ring radius must be non-negative")
    if num_points < 1:
        raise ValueError("num_points must be at least 1")
    angles = np.linspace(0.0, 2.0 * np.pi, int(num_points), endpoint=False)
    return np.column_stack((radius * np.cos(angles), radius * np.sin(angles)))


def pose_error_scalar(
    dx: float,
    dy: float,
    dyaw: float,
    mode: str = "rms_cone_displacement",
    **params: Any,
) -> float:
    """Return a scalar pose error in metres for the selected metric."""

    dx = float(dx)
    dy = float(dy)
    dyaw = float(dyaw)
    if not np.all(np.isfinite([dx, dy, dyaw])):
        raise ValueError("Pose error components must be finite")

    mode = mode.lower()
    if mode == "rms_cone_displacement":
        ring_radius = float(
            params.get(
                "ring_radius",
                params.get("reference_radius", params.get("radius", 10.0)),
            )
        )
        num_points = int(params.get("num_points", params.get("n_points", 360)))
        reference_points = _reference_ring(ring_radius, num_points)
        cos_yaw = np.cos(dyaw)
        sin_yaw = np.sin(dyaw)
        displaced = (
            reference_points @ np.array([[cos_yaw, sin_yaw], [-sin_yaw, cos_yaw]])
            + np.array([dx, dy])
        )
        displacement = np.linalg.norm(displaced - reference_points, axis=1)
        return float(np.sqrt(np.mean(displacement**2)))

    if mode == "mahalanobis":
        sigma_t = float(
            params.get(
                "sigma_t",
                params.get("sigma_translation", params.get("sigma_xy", 0.25)),
            )
        )
        sigma_theta = float(
            params.get(
                "sigma_theta",
                params.get("sigma_yaw", params.get("sigma_rotation", 0.01)),
            )
        )
        if sigma_t <= 0 or sigma_theta <= 0:
            raise ValueError("Mahalanobis sigmas must be positive")
        translation = float(np.hypot(dx, dy))
        return float(np.sqrt((translation / sigma_t) ** 2 + (dyaw / sigma_theta) ** 2))

    if mode == "weighted":
        weight_longitudinal = float(
            params.get(
                "weight_longitudinal",
                params.get("w_longitudinal", params.get("w_long", params.get("w_x", 1.0))),
            )
        )
        weight_lateral = float(
            params.get(
                "weight_lateral",
                params.get("w_lateral", params.get("w_lat", params.get("w_y", 1.0))),
            )
        )
        weight_yaw = float(
            params.get(
                "weight_yaw",
                params.get("w_yaw", params.get("w_theta", 1.0)),
            )
        )
        if weight_longitudinal < 0 or weight_lateral < 0 or weight_yaw < 0:
            raise ValueError("Weighted pose-error weights must be non-negative")

        weights = params.get("weights")
        if weights is not None:
            try:
                w_long, w_lat, w_yaw = weights
            except (TypeError, ValueError) as exc:
                raise ValueError("weights must contain longitudinal, lateral, and yaw values") from exc
            weight_longitudinal, weight_lateral, weight_yaw = map(
                float, (w_long, w_lat, w_yaw)
            )
        result = (
            weight_longitudinal * dx**2
            + weight_lateral * dy**2
            + weight_yaw * dyaw**2
        )
        if result < 0:
            raise ValueError("Weighted pose error cannot be negative")
        return float(np.sqrt(result))

    raise ValueError(
        "mode must be 'rms_cone_displacement', 'mahalanobis', or 'weighted'"
    )


def pose_error_tolerance(
    sensor_sigma: float | tuple[float, float] | None = None,
    *legacy_args: float,
    ring_radius: float = 10.0,
    range_sigma: float | None = None,
    bearing_sigma: float | None = None,
    sigma_t: float | None = None,
    sigma_theta: float | None = None,
    **params: Any,
) -> float:
    """Derive the minimal physically meaningful equivalent-hypothesis margin."""

    ring_radius = float(params.pop("reference_radius", params.pop("radius", ring_radius)))

    if legacy_args:
        if range_sigma is None:
            range_sigma = float(legacy_args[0])
        if bearing_sigma is None and len(legacy_args) > 1:
            bearing_sigma = float(legacy_args[1])

    if sensor_sigma is not None:
        if isinstance(sensor_sigma, (tuple, list, np.ndarray)):
            values = np.asarray(sensor_sigma, dtype=np.float64).reshape(-1)
            if len(values) < 1:
                raise ValueError("sensor_sigma must not be empty")
            if range_sigma is None:
                range_sigma = float(values[0])
            if bearing_sigma is None and len(values) > 1:
                bearing_sigma = float(values[1])
        elif range_sigma is None:
            range_sigma = float(sensor_sigma)

    range_sigma = float(
        range_sigma
        if range_sigma is not None
        else params.get("sigma_range", params.get("range_std_m", 0.1))
    )
    bearing_sigma = float(
        bearing_sigma
        if bearing_sigma is not None
        else params.get("sigma_bearing", params.get("bearing_std_rad", 0.01))
    )
    if range_sigma < 0 or bearing_sigma < 0:
        raise ValueError("Sensor noise sigmas must be non-negative")

    sigma_t = float(sigma_t if sigma_t is not None else range_sigma)
    sigma_theta = float(
        sigma_theta
        if sigma_theta is not None
        else params.get("sigma_yaw", params.get("yaw_std_rad", bearing_sigma))
    )
    if sigma_theta < 0:
        raise ValueError("Yaw sigma must be non-negative")

    # A conservative lower bound: range uncertainty plus bearing uncertainty
    # projected onto the configured reference ring.
    translation_effect = sigma_t
    rotation_effect = float(ring_radius) * sigma_theta
    bearing_effect = float(ring_radius) * bearing_sigma
    tolerance = float(np.sqrt(translation_effect**2 + rotation_effect**2 + bearing_effect**2))
    return tolerance


__all__ = ["PoseError", "pose_error_scalar", "pose_error_tolerance"]