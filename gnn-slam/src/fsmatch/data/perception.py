"""Perception and sensor nuisance simulation in vehicle coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import numpy as np
from numpy.typing import NDArray

from fsmatch.config import Config, PerceptionConfig, SensorNoiseConfig
from fsmatch.data.track_generator import Track


BLUE = 0
YELLOW = 1
SMALL_ORANGE = 2
LARGE_ORANGE = 3


@dataclass
class Frame:
    """One vehicle-local perception frame."""

    xy: NDArray[np.float64]
    cone_type: NDArray[np.int64]
    ids: NDArray[np.int64]

    def __post_init__(self) -> None:
        self.xy = np.asarray(self.xy, dtype=np.float64).reshape(-1, 2)
        self.cone_type = np.asarray(self.cone_type, dtype=np.int64).reshape(-1)
        self.ids = np.asarray(self.ids, dtype=np.int64).reshape(-1)
        if not (len(self.xy) == len(self.cone_type) == len(self.ids)):
            raise ValueError("xy, cone_type, and ids must have the same length")

    def __len__(self) -> int:
        return len(self.xy)


class PerceptionSimulator:
    """Transform track cones into a noisy vehicle perception frame."""

    def __init__(
        self,
        cfg: Config | PerceptionConfig | SensorNoiseConfig | Mapping[str, Any] | Any,
        rng: np.random.Generator,
    ) -> None:
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        self.rng = rng
        self.sensor = self._extract_sensor_config(cfg)
        self._pose_noise = self._extract_pose_config(cfg)

    @staticmethod
    def _extract_sensor_config(
        cfg: Config | PerceptionConfig | SensorNoiseConfig | Mapping[str, Any] | Any,
    ) -> SensorNoiseConfig:
        if isinstance(cfg, SensorNoiseConfig):
            return cfg
        if isinstance(cfg, PerceptionConfig):
            return cfg.sensor_noise
        if isinstance(cfg, Config):
            return cfg.perception.sensor_noise
        if isinstance(cfg, Mapping):
            perception = cfg.get("perception", cfg)
            if isinstance(perception, Mapping):
                sensor = perception.get("sensor_noise", {})
            else:
                sensor = {}
            if isinstance(sensor, SensorNoiseConfig):
                return sensor
            if isinstance(sensor, Mapping):
                return SensorNoiseConfig(**sensor)
        return getattr(cfg, "sensor_noise", SensorNoiseConfig())

    @staticmethod
    def _extract_pose_config(
        cfg: Config | PerceptionConfig | SensorNoiseConfig | Mapping[str, Any] | Any,
    ) -> Any:
        if isinstance(cfg, Config):
            return cfg.perception.pose_noise
        if isinstance(cfg, PerceptionConfig):
            return cfg.pose_noise
        if isinstance(cfg, Mapping):
            perception = cfg.get("perception", cfg)
            if isinstance(perception, Mapping):
                return perception.get("pose_noise", None)
        return None

    def _child_rng(self, purpose: str) -> np.random.Generator:
        seed_state = self.rng.bit_generator.state
        seed_bytes = repr(seed_state).encode("utf-8")
        from hashlib import sha256

        digest = sha256(seed_bytes + purpose.encode("utf-8")).digest()
        return np.random.default_rng(int.from_bytes(digest[:8], "big"))

    def observe(
        self,
        track: Track,
        pose: NDArray[np.float64] | list[float] | tuple[float, ...],
    ) -> Frame:
        """Return visible cones in the vehicle frame."""

        world_xy: list[NDArray[np.float64]] = []
        cone_types: list[int] = []
        ids: list[int] = []
        next_id = 0

        for points, cone_type in (
            (track.left_cones, BLUE),
            (track.right_cones, YELLOW),
            (track.orange_cones, LARGE_ORANGE),
        ):
            for point in np.asarray(points, dtype=np.float64).reshape(-1, 2):
                world_xy.append(point)
                cone_types.append(int(cone_type))
                ids.append(next_id)
                next_id += 1

        if not world_xy:
            return Frame(
                np.empty((0, 2), dtype=np.float64),
                np.empty((0,), dtype=np.int64),
                np.empty((0,), dtype=np.int64),
            )

        world_xy_array = np.asarray(world_xy, dtype=np.float64)
        local_xy = self._world_to_vehicle(world_xy_array, pose)
        cone_type_array = np.asarray(cone_types, dtype=np.int64)
        ids_array = np.asarray(ids, dtype=np.int64)

        range_m = np.linalg.norm(local_xy, axis=1)
        fov = float(getattr(self.sensor, "fov_rad", 2 * np.pi))
        max_range = float(getattr(self.sensor, "max_range_m", 20.0))
        bearing = np.abs(np.arctan2(local_xy[:, 1], local_xy[:, 0]))
        bearing = np.minimum(bearing, 2 * np.pi - bearing)
        visible = (bearing <= fov / 2.0) & (range_m <= max_range) & (range_m > 0)
        local_xy = local_xy[visible]
        cone_type_array = cone_type_array[visible]
        ids_array = ids_array[visible]

        base = float(getattr(self.sensor, "detection_probability_base", 0.99))
        decay = float(getattr(self.sensor, "detection_probability_decay", 0.005))
        visible_range = np.linalg.norm(local_xy, axis=1)
        probabilities = np.clip(base - decay * visible_range, 0.0, 1.0)
        detection_rng = self._child_rng("perception:detection")
        keep = detection_rng.random(len(local_xy)) < probabilities

        frame = Frame(
            local_xy[keep],
            cone_type_array[keep],
            ids_array[keep],
        )

        if self.sensor.enabled:
            if getattr(self.sensor, "measurement_noise_enabled", False):
                frame = self.add_measurement_noise(frame)
            if getattr(self.sensor, "dropout_enabled", False):
                frame = self.drop_cones(frame, float(self.sensor.dropout_prob))
            if getattr(self.sensor, "false_detections_enabled", False):
                frame = self.add_false_detections(
                    frame,
                    float(self.sensor.false_positive_prob),
                    domain=(max_range, fov),
                )
            if getattr(self.sensor, "class_flip_enabled", False):
                frame = self.flip_classes(frame, self.sensor.confusion_matrix)
        return frame

    @staticmethod
    def _world_to_vehicle(
        points: NDArray[np.float64],
        pose: NDArray[np.float64] | list[float] | tuple[float, ...],
    ) -> NDArray[np.float64]:
        pose_array = np.asarray(pose, dtype=np.float64)
        if pose_array.shape == (3, 3):
            cos_yaw = pose_array[0, 0]
            sin_yaw = pose_array[1, 0]
            x = pose_array[0, 2]
            y = pose_array[1, 2]
        elif pose_array.shape in ((2,), (3,)):
            x = float(pose_array[0])
            y = float(pose_array[1])
            yaw = float(pose_array[2]) if pose_array.shape == (3,) else 0.0
            cos_yaw = np.cos(yaw)
            sin_yaw = np.sin(yaw)
        else:
            raise ValueError("pose must be (x, y), (x, y, yaw), or a 3x3 SE2 matrix")

        translated = points - np.array([x, y], dtype=np.float64)
        return np.column_stack(
            (
                cos_yaw * translated[:, 0] + sin_yaw * translated[:, 1],
                -sin_yaw * translated[:, 0] + cos_yaw * translated[:, 1],
            )
        )

    def add_measurement_noise(self, frame: Frame) -> Frame:
        """Add range/bearing noise with range-dependent range sigma."""

        if len(frame) == 0:
            return Frame(frame.xy.copy(), frame.cone_type.copy(), frame.ids.copy())

        rng = self._child_rng("sensor:measurement_noise")
        ranges = np.linalg.norm(frame.xy, axis=1)
        bearings = np.arctan2(frame.xy[:, 1], frame.xy[:, 0])
        range_sigma = float(getattr(self.sensor, "range_std_m", 0.0))
        base_sigma = float(getattr(self.sensor, "bearing_std_rad", 0.0))
        noisy_range_sigma = range_sigma * (1.0 + ranges / 20.0)
        noisy_ranges = ranges + rng.normal(0.0, noisy_range_sigma)
        noisy_bearings = bearings + rng.normal(0.0, base_sigma, len(frame))
        noisy_xy = np.column_stack(
            (
                np.maximum(noisy_ranges, 0.0) * np.cos(noisy_bearings),
                np.maximum(noisy_ranges, 0.0) * np.sin(noisy_bearings),
            )
        )
        return Frame(noisy_xy, frame.cone_type.copy(), frame.ids.copy())

    def drop_cones(self, frame: Frame, p: float) -> Frame:
        if p < 0.0 or p > 1.0:
            raise ValueError("p must be in [0, 1]")
        rng = self._child_rng("sensor:drop_cones")
        keep = rng.random(len(frame)) >= p
        return Frame(
            frame.xy[keep].copy(),
            frame.cone_type[keep].copy(),
            frame.ids[keep].copy(),
        )

    def add_false_detections(
        self,
        frame: Frame,
        rate: float,
        domain: float | tuple[float, float] | tuple[float, float, float, float],
    ) -> Frame:
        """Add false detections using a Poisson count with the supplied rate."""

        if rate < 0:
            raise ValueError("rate must be non-negative")
        rng = self._child_rng("sensor:false_detections")
        count = int(rng.poisson(rate * len(frame)))
        if count == 0:
            return Frame(frame.xy.copy(), frame.cone_type.copy(), frame.ids.copy())

        if isinstance(domain, tuple):
            if len(domain) == 2:
                max_range = float(domain[0])
                fov = float(domain[1])
                x_min, y_min, x_max, y_max = 0.0, -max_range, max_range, max_range
            elif len(domain) == 4:
                x_min, y_min, x_max, y_max = map(float, domain)
            else:
                raise ValueError("domain must be (max_range, fov) or (xmin, ymin, xmax, ymax)")
        else:
            max_range = float(domain)
            fov = float(getattr(self.sensor, "fov_rad", 2 * np.pi))
            x_min, y_min, x_max, y_max = 0.0, -max_range, max_range, max_range

        xy = rng.uniform(
            low=np.array([x_min, y_min]),
            high=np.array([x_max, y_max]),
            size=(count, 2),
        )
        if isinstance(domain, tuple) and len(domain) == 2:
            half_fov = fov / 2.0
            ranges = rng.uniform(0.0, max_range, count)
            bearings = rng.uniform(-half_fov, half_fov, count)
            xy = np.column_stack(
                (ranges * np.cos(bearings), ranges * np.sin(bearings))
            )

        cone_types = rng.integers(0, 4, size=count, dtype=np.int64)
        negative_ids = -np.arange(1, count + 1, dtype=np.int64)
        return Frame(
            np.vstack((frame.xy, xy)),
            np.concatenate((frame.cone_type, cone_types)),
            np.concatenate((frame.ids, negative_ids)),
        )

    def flip_classes(
        self,
        frame: Frame,
        confusion_matrix: Iterable[Iterable[float]] | None,
    ) -> Frame:
        """Flip cone classes according to a 4-by-4 row stochastic matrix."""

        if confusion_matrix is None:
            return Frame(frame.xy.copy(), frame.cone_type.copy(), frame.ids.copy())
        matrix = np.asarray(confusion_matrix, dtype=np.float64)
        if matrix.shape != (4, 4):
            raise ValueError("confusion_matrix must have shape (4, 4)")
        if np.any(matrix < 0) or not np.allclose(matrix.sum(axis=1), 1.0):
            raise ValueError("confusion_matrix rows must be non-negative and sum to 1")
        rng = self._child_rng("sensor:class_flip")
        flipped = np.empty_like(frame.cone_type)
        for source in range(4):
            indices = np.flatnonzero(frame.cone_type == source)
            flipped[indices] = rng.choice(
                4,
                size=len(indices),
                replace=True,
                p=matrix[source],
            )
        return Frame(frame.xy.copy(), flipped, frame.ids.copy())


__all__ = ["Frame", "PerceptionSimulator", "BLUE", "YELLOW", "SMALL_ORANGE", "LARGE_ORANGE"]