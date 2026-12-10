"""Formula Student-style track map generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fsmatch.config import TrackConfig


@dataclass
class Track:
    """A generated track in vehicle/world coordinates."""

    centreline: NDArray[np.float64]
    left_cones: NDArray[np.float64]
    right_cones: NDArray[np.float64]
    orange_cones: NDArray[np.float64]
    segment_types: NDArray[np.str_]
    cone_segment_types: NDArray[np.str_] | None = None
    left_colours: NDArray[np.str_] | None = None
    right_colours: NDArray[np.str_] | None = None
    left_labels: NDArray[np.str_] | None = None
    right_labels: NDArray[np.str_] | None = None
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.centreline = np.asarray(self.centreline, dtype=np.float64)
        self.left_cones = np.asarray(self.left_cones, dtype=np.float64)
        self.right_cones = np.asarray(self.right_cones, dtype=np.float64)
        self.orange_cones = np.asarray(self.orange_cones, dtype=np.float64)
        self.segment_types = np.asarray(self.segment_types)
        n_left = len(self.left_cones)
        n_right = len(self.right_cones)
        if self.left_colours is None:
            self.left_colours = np.full(n_left, "blue", dtype="<U6")
        if self.right_colours is None:
            self.right_colours = np.full(n_right, "yellow", dtype="<U6")
        if self.left_labels is None:
            self.left_labels = np.asarray(self.segment_types[:n_left])
        if self.right_labels is None:
            self.right_labels = np.asarray(self.segment_types[:n_right])
        if self.cone_segment_types is None:
            combined = np.concatenate(
                (
                    np.asarray(self.left_labels, dtype=str),
                    np.asarray(self.right_labels, dtype=str),
                )
            )
            self.cone_segment_types = combined
        if self.metadata is None:
            self.metadata = {}

    @property
    def centerline(self) -> NDArray[np.float64]:
        """US-English alias for the centreline."""
        return self.centreline

    @property
    def left_boundary(self) -> NDArray[np.float64]:
        return self.left_cones

    @property
    def right_boundary(self) -> NDArray[np.float64]:
        return self.right_cones

    @property
    def cones(self) -> NDArray[np.float64]:
        return np.vstack((self.left_cones, self.right_cones, self.orange_cones))

    @property
    def cone_colours(self) -> NDArray[np.str_]:
        left = np.full(len(self.left_cones), "blue", dtype="<U6")
        right = np.full(len(self.right_cones), "yellow", dtype="<U6")
        orange = np.full(len(self.orange_cones), "orange", dtype="<U6")
        return np.concatenate((left, right, orange))

    def window(
        self,
        pose: NDArray[np.float64] | list[float] | tuple[float, float] | tuple[float, float, float],
        length: float,
    ) -> "Track":
        """Return a contiguous centreline window centred near a pose."""

        if length <= 0:
            raise ValueError("length must be positive")
        pose_array = np.asarray(pose, dtype=np.float64)
        if pose_array.shape == (3, 3):
            position = pose_array[:2, 2]
        elif pose_array.shape in ((2,), (3,)):
            position = pose_array[:2]
        else:
            raise ValueError("pose must be (x, y), (x, y, yaw), or a 3x3 SE2 matrix")

        distances = np.linalg.norm(self.centreline - position, axis=1)
        centre_index = int(np.argmin(distances))
        cumulative = _cumulative_distances(self.centreline)
        centre_distance = float(cumulative[centre_index])
        start_distance = max(0.0, centre_distance - length / 2.0)
        end_distance = min(float(cumulative[-1]), centre_distance + length / 2.0)
        start_index = int(np.argmin(np.abs(cumulative - start_distance)))
        end_index = int(np.argmin(np.abs(cumulative - end_distance)))
        if end_index <= start_index:
            end_index = min(len(self.centreline) - 1, start_index + 1)
            start_index = max(0, end_index - 1)

        line = self.centreline[start_index : end_index + 1]
        segment_types = self.segment_types[start_index : end_index + 1]

        def cone_window(cones: NDArray[np.float64]) -> NDArray[np.float64]:
            if len(cones) == 0:
                return cones.copy()
            distances_to_line = np.linalg.norm(
                cones[:, None, :] - line[None, :, :],
                axis=2,
            )
            nearest = np.argmin(distances_to_line, axis=1)
            selected = np.where(
                (np.sum(nearest >= 0) > 0)
                & (nearest >= 0)
                & (nearest <= len(line) - 1)
                & (np.min(distances_to_line, axis=1) <= length / 4.0)
            )[0]
            return cones[selected]

        left = cone_window(self.left_cones)
        right = cone_window(self.right_cones)
        orange = cone_window(self.orange_cones)
        window_segment_types = np.full(max(len(left), len(right)), "irregular", dtype="<U10")
        if len(segment_types):
            window_segment_types[:] = np.asarray(segment_types[len(segment_types) // 2], dtype=str)

        return Track(
            centreline=line,
            left_cones=left,
            right_cones=right,
            orange_cones=orange,
            segment_types=window_segment_types,
        )


class TrackGenerator:
    """Generate track maps by composing smooth geometric segments."""

    def __init__(self, cfg: TrackConfig | dict[str, Any] | Any, rng: np.random.Generator) -> None:
        if isinstance(cfg, dict):
            track_cfg = dict(cfg)
        elif hasattr(cfg, "track") and isinstance(getattr(cfg, "track"), TrackConfig):
            track_cfg = getattr(cfg, "track")
        else:
            track_cfg = cfg

        if isinstance(track_cfg, TrackConfig):
            self.track_length = getattr(track_cfg, "track_length", 100)
            self.num_tracks = getattr(track_cfg, "num_tracks", 100)
        elif isinstance(track_cfg, dict):
            self.track_length = float(track_cfg.get("track_length", 100))
            self.num_tracks = int(track_cfg.get("num_tracks", 100))
        else:
            self.track_length = float(getattr(track_cfg, "track_length", 100))
            self.num_tracks = int(getattr(track_cfg, "num_tracks", 100))
        self.rng = rng

    def generate(self) -> Track:
        """Generate and validate a track, resampling up to 100 times."""

        for _ in range(100):
            track = self._attempt_generate()
            if track is not None:
                return track
        raise RuntimeError("Could not generate a valid track after 100 attempts")

    def _attempt_generate(self) -> Track | None:
        track_width = float(self.rng.uniform(3.0, 5.0))
        points = np.array([[0.0, 0.0]], dtype=np.float64)
        heading = 0.0
        labels = np.array(["straight"], dtype="<U10")

        target_length = max(80.0, float(self.track_length))
        while _polyline_length(points) < target_length:
            segment_type = str(self.rng.choice(
                ["straight", "curve", "hairpin", "irregular"]
            ))
            if segment_type == "straight":
                length = float(self.rng.uniform(10.0, 80.0))
                points, heading, segment_labels = _append_straight(
                    points, heading, length, segment_type, rng=self.rng
                )
            elif segment_type == "curve":
                radius = float(self.rng.uniform(5.0, 20.0))
                angle = float(self.rng.uniform(np.pi / 3.0, np.pi))
                direction = 1.0 if self.rng.random() < 0.5 else -1.0
                points, heading, segment_labels = _append_arc(
                    points, heading, radius, direction * angle, segment_type
                )
            elif segment_type == "hairpin":
                radius = float(self.rng.uniform(3.0, 6.0))
                direction = 1.0 if self.rng.random() < 0.5 else -1.0
                points, heading, segment_labels = _append_arc(
                    points, heading, radius, direction * np.pi, "hairpin"
                )
            else:
                length = float(self.rng.uniform(15.0, 40.0))
                points, heading, segment_labels = _append_slalom(
                    points, heading, length
                )

            labels = np.concatenate((labels, segment_labels))
            if len(points) > 2000:
                break

        points = _resample_polyline(points, 0.5)
        labels = _resample_labels(points, labels, 0.5)
        if len(points) < 20:
            return None
        if not _valid_track(points, track_width, minimum_clearance=6.0):
            return None

        tangents = _polyline_tangents(points)
        normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
        left = points + normals * track_width / 2.0
        right = points - normals * track_width / 2.0
        left, left_labels = _place_cones(points, left, labels, 3.0, 5.0, "irregular", self.rng)
        right, right_labels = _place_cones(points, right, labels, 3.0, 5.0, "irregular", self.rng)
        orange = _orange_start_finish_cones(points, tangents, track_width)

        combined_labels = np.concatenate((left_labels, right_labels))
        return Track(
            centreline=points,
            left_cones=left,
            right_cones=right,
            orange_cones=orange,
            segment_types=labels,
            cone_segment_types=combined_labels,
            left_colours=np.full(len(left), "blue", dtype="<U6"),
            right_colours=np.full(len(right), "yellow", dtype="<U6"),
            left_labels=left_labels,
            right_labels=right_labels,
            metadata={
                "track_width_m": track_width,
                "target_length_m": target_length,
                "closed": False,
            },
        )


def _cumulative_distances(points: NDArray[np.float64]) -> NDArray[np.float64]:
    if len(points) == 0:
        return np.array([0.0])
    return np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))


def _polyline_length(points: NDArray[np.float64]) -> float:
    if len(points) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))


def _append_straight(
    points: NDArray[np.float64],
    heading: float,
    length: float,
    label: str,
    rng: np.random.Generator,
) -> tuple[NDArray[np.float64], float, NDArray[np.str_]]:
    samples = np.arange(0.0, length + 0.5, 0.5)
    wobble = rng.normal(0.0, 0.03, len(samples))
    dx = np.cos(heading)
    dy = np.sin(heading)
    normal = np.array([-dy, dx])
    origin = points[-1]
    new = origin + samples[:, None] * np.array([dx, dy]) + wobble[:, None] * normal
    labels = np.full(len(new) - 1, label, dtype="<U10")
    return np.vstack((points, new[1:])), heading, labels


def _append_arc(
    points: NDArray[np.float64],
    heading: float,
    radius: float,
    angle: float,
    label: str,
) -> tuple[NDArray[np.float64], float, NDArray[np.str_]]:
    length = abs(radius * angle)
    count = max(2, int(np.ceil(length / 0.5)))
    fractions = np.linspace(0.0, 1.0, count + 1)[1:]
    origin = points[-1]
    new = np.empty((count, 2), dtype=np.float64)
    for index, fraction in enumerate(fractions):
        delta = angle * fraction
        magnitude = abs(delta)
        along = radius * np.sin(magnitude)
        lateral = np.sign(delta) * radius * (1.0 - np.cos(magnitude))
        cos_h = np.cos(heading)
        sin_h = np.sin(heading)
        new[index] = origin + np.array(
            [
                cos_h * along - sin_h * lateral,
                sin_h * along + cos_h * lateral,
            ]
        )
    return np.vstack((points, new)), heading + angle, np.full(count, label, dtype="<U10")


def _append_slalom(
    points: NDArray[np.float64],
    heading: float,
    length: float,
) -> tuple[NDArray[np.float64], float, NDArray[np.str_]]:
    count = max(2, int(np.ceil(length / 0.5)))
    distance = np.linspace(0.0, length, count + 1)[1:]
    phase = np.arange(1, count + 1)
    lateral = 1.5 * np.sin(2.0 * np.pi * phase / max(4.0, count / 2.0))
    origin = points[-1]
    dx = np.cos(heading)
    dy = np.sin(heading)
    normal = np.array([-dy, dx])
    forward = np.column_stack((dx * distance, dy * distance))
    new = origin + forward + lateral[:, None] * normal
    labels = np.full(count, "irregular", dtype="<U10")
    return np.vstack((points, new)), heading, labels


def _resample_polyline(
    points: NDArray[np.float64],
    spacing: float,
) -> NDArray[np.float64]:
    cumulative = _cumulative_distances(points)
    target = np.arange(0.0, cumulative[-1] + spacing * 0.5, spacing)
    target = target[target <= cumulative[-1]]
    return np.column_stack(
        (
            np.interp(target, cumulative, points[:, 0]),
            np.interp(target, cumulative, points[:, 1]),
        )
    )


def _resample_labels(
    original_resampled_points: NDArray[np.float64],
    labels: NDArray[np.str_],
    spacing: float,
) -> NDArray[np.str_]:
    result = np.full(len(original_resampled_points), "straight", dtype="<U10")
    if len(labels) == 0:
        return result
    result[: min(len(result), len(labels))] = labels[: len(result)]
    return result


def _polyline_tangents(points: NDArray[np.float64]) -> NDArray[np.float64]:
    tangents = np.zeros_like(points)
    tangents[1:-1] = points[2:] - points[:-2]
    tangents[0] = points[1] - points[0]
    tangents[-1] = points[-1] - points[-2]
    lengths = np.linalg.norm(tangents, axis=1)
    lengths[lengths == 0] = 1.0
    return tangents / lengths[:, None]


def _valid_track(
    points: NDArray[np.float64],
    track_width: float,
    minimum_clearance: float,
) -> bool:
    if len(points) < 4:
        return False
    if np.any(~np.isfinite(points)):
        return False
    for i in range(len(points)):
        differences = points - points[i]
        distances = np.linalg.norm(differences, axis=1)
        far_indices = np.arange(len(points))
        far_indices = far_indices[np.abs(far_indices - i) > 20]
        if len(far_indices) and np.min(distances[far_indices]) < minimum_clearance:
            return False

    bounds = np.ptp(points, axis=0)
    if np.any(bounds < 8.0):
        return False
    return True


def _place_cones(
    centreline: NDArray[np.float64],
    boundary: NDArray[np.float64],
    labels: NDArray[np.str_],
    min_spacing: float,
    max_spacing: float,
    irregular_label: str,
    rng: np.random.Generator,
) -> tuple[NDArray[np.float64], NDArray[np.str_]]:
    cumulative = _cumulative_distances(centreline)
    total = float(cumulative[-1])
    distances: list[float] = []
    distance = 2.0
    while distance < total - 2.0:
        distances.append(distance)
        distance += float(rng.uniform(min_spacing, max_spacing))

    indices = np.array(
        [int(np.argmin(np.abs(cumulative - value))) for value in distances],
        dtype=int,
    )
    cones = boundary[indices].copy()
    positions = rng.uniform(-0.12, 0.12, len(cones))
    tangent = _polyline_tangents(centreline)[indices]
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    cones += normal * positions[:, None]

    cone_labels = np.array(labels[indices], dtype=str)
    for index in rng.choice(
        len(cones),
        size=min(len(cones), max(1, len(cones) // 25)),
        replace=False,
    ):
        cones[index] += rng.normal(0.0, 0.35, 2)
        cone_labels[index] = irregular_label

    keep = rng.random(len(cones)) > 0.05
    return cones[keep], cone_labels[keep]


def _orange_start_finish_cones(
    centreline: NDArray[np.float64],
    tangents: NDArray[np.float64],
    track_width: float,
) -> NDArray[np.float64]:
    start = centreline[0]
    start_tangent = tangents[0]
    normal = np.array([-start_tangent[1], start_tangent[0]])
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * track_width / 3.0
    start_cones = start + offsets[:, None] * normal

    end = centreline[-1]
    end_tangent = tangents[-1]
    end_normal = np.array([-end_tangent[1], end_tangent[0]])
    end_offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * track_width / 3.0
    end_cones = end + end_offsets[:, None] * end_normal
    return np.vstack((start_cones, end_cones))
