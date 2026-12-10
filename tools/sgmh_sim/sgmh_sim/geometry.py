"""SE(2) helpers. Convention: x forward, y left (ROS REP-103), yaw CCW from world +x, radians."""
from __future__ import annotations

import numpy as np


def wrap(a):
    """Wrap angle(s) to [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


def rot(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def world_to_body(points_w: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """World points (N,2) -> body frame of `pose` = (x, y, yaw)."""
    p = np.asarray(points_w, float).reshape(-1, 2)
    return (p - pose[:2]) @ rot(pose[2])


def body_to_world(points_b: np.ndarray, pose: np.ndarray) -> np.ndarray:
    p = np.asarray(points_b, float).reshape(-1, 2)
    return p @ rot(pose[2]).T + pose[:2]


def compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a ⊕ b (b expressed in a's frame)."""
    t = a[:2] + rot(a[2]) @ b[:2]
    return np.array([t[0], t[1], wrap(a[2] + b[2])])


def between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a⁻¹ ⊕ b: pose of b expressed in a's frame."""
    t = rot(a[2]).T @ (b[:2] - a[:2])
    return np.array([t[0], t[1], wrap(b[2] - a[2])])
