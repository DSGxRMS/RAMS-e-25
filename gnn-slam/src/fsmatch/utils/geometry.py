"""Two-dimensional geometry helpers using the vehicle coordinate convention.

The vehicle frame is right-handed: +x is forward, +y is left, and positive yaw
is counter-clockwise.  An SE(2) matrix maps local vehicle-frame points into the
world frame.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def se2_matrix(x: float, y: float, yaw: float) -> NDArray[np.float64]:
    """Create a 3-by-3 homogeneous SE(2) transform."""

    cos_yaw = np.cos(yaw)
    sin_yaw = np.sin(yaw)
    return np.array(
        [
            [cos_yaw, -sin_yaw, float(x)],
            [sin_yaw, cos_yaw, float(y)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def apply_se2(points: ArrayLike, T: ArrayLike) -> NDArray[np.float64]:
    """Apply a 3-by-3 SE(2) transform to an (n, 2) or (2,) point array."""

    points_array = np.asarray(points, dtype=np.float64)
    transform = np.asarray(T, dtype=np.float64)
    if transform.shape != (3, 3):
        raise ValueError("T must have shape (3, 3)")
    if points_array.shape == (2,) or (
        points_array.ndim == 2 and points_array.shape[1] == 2
    ):
        if points_array.shape == (2,):
            homogeneous = np.array([points_array[0], points_array[1], 1.0])
            return (transform @ homogeneous)[:2]

        homogeneous = np.concatenate(
            (
                points_array,
                np.ones((points_array.shape[0], 1), dtype=np.float64),
            ),
            axis=1,
        )
        return (transform @ homogeneous.T).T[:, :2]
    raise ValueError("points must have shape (2,) or (n, 2)")


def invert_se2(T: ArrayLike) -> NDArray[np.float64]:
    """Invert a homogeneous SE(2) transform."""

    transform = np.asarray(T, dtype=np.float64)
    if transform.shape != (3, 3):
        raise ValueError("T must have shape (3, 3)")

    cos_yaw = transform[0, 0]
    sin_yaw = transform[1, 0]
    x = transform[0, 2]
    y = transform[1, 2]
    return np.array(
        [
            [cos_yaw, sin_yaw, -(cos_yaw * x + sin_yaw * y)],
            [-sin_yaw, cos_yaw, -(-sin_yaw * x + cos_yaw * y)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def wrap_angle(a: ArrayLike) -> NDArray[np.float64]:
    """Wrap angles to [-pi, pi)."""

    angles = np.asarray(a, dtype=np.float64)
    return (angles + np.pi) % (2.0 * np.pi) - np.pi


def bearing(points: ArrayLike) -> NDArray[np.float64]:
    """Return atan2(y, x) bearings for points in the vehicle frame."""

    points_array = np.asarray(points, dtype=np.float64)
    if points_array.shape == (2,) or (
        points_array.ndim == 2 and points_array.shape[1] == 2
    ):
        if points_array.shape == (2,):
            result = np.arctan2(points_array[1], points_array[0])
        else:
            result = np.arctan2(points_array[:, 1], points_array[:, 0])
        return np.asarray(result, dtype=np.float64)
    raise ValueError("points must have shape (2,) or (n, 2)")


def polar_to_xy(
    range_or_radius: ArrayLike,
    bearing_angle: ArrayLike,
) -> NDArray[np.float64]:
    """Convert polar ranges and bearings to (x, y) vehicle-frame points."""

    radius = np.asarray(range_or_radius, dtype=np.float64)
    angle = np.asarray(bearing_angle, dtype=np.float64)
    try:
        radius, angle = np.broadcast_arrays(radius, angle)
    except ValueError as exc:
        raise ValueError(
            "range and bearing arrays could not be broadcast to a common shape"
        ) from exc

    x = radius * np.cos(angle)
    y = radius * np.sin(angle)
    if radius.ndim == 0:
        return np.array([x, y], dtype=np.float64)
    return np.stack((x, y), axis=-1)


def fov_mask(
    points: ArrayLike,
    fov: float,
    max_range: float,
) -> NDArray[np.bool_]:
    """Mark points inside a symmetric forward FOV and maximum range."""

    points_array = np.asarray(points, dtype=np.float64)
    if points_array.shape == (2,) or (
        points_array.ndim == 2 and points_array.shape[1] == 2
    ):
        if points_array.shape == (2,):
            points_array = points_array.reshape(1, 2)
            single = True
        else:
            single = False
    else:
        raise ValueError("points must have shape (2,) or (n, 2)")

    if fov < 0:
        raise ValueError("fov must be non-negative")
    if max_range < 0:
        raise ValueError("max_range must be non-negative")

    distances = np.linalg.norm(points_array, axis=1)
    angles = np.abs(wrap_angle(bearing(points_array)))
    mask = (angles <= fov / 2.0) & (distances <= max_range)
    if single:
        return mask[0]
    return mask


__all__ = [
    "se2_matrix",
    "apply_se2",
    "invert_se2",
    "wrap_angle",
    "bearing",
    "polar_to_xy",
    "fov_mask",
]