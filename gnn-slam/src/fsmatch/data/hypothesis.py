"""Controlled hypothesis observations for one Formula Student scene."""

from __future__ import annotations

from hashlib import sha256
from typing import Any, Iterable, Mapping

import numpy as np
from numpy.typing import NDArray

from fsmatch.config import (
    Config,
    HypothesisConfig,
    PerceptionConfig,
    PoseNoiseConfig,
    SensorNoiseConfig,
)
from fsmatch.data.perception import Frame, PerceptionSimulator
from fsmatch.data.pose_error import PoseError, pose_error_scalar
from fsmatch.data.scene_sample import SceneSample
from fsmatch.data.track_generator import Track


class HypothesisGenerator:
    """Build one noisy observation and five controlled pose hypotheses."""

    def __init__(
        self,
        cfg: Config | HypothesisConfig | Mapping[str, Any] | Any,
        rng: np.random.Generator,
    ) -> None:
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        self.rng = rng
        self.cfg = cfg
        self.hypothesis_cfg = self._extract_hypothesis_config(cfg)
        self.perception_cfg = self._extract_perception_config(cfg)
        self.pose_error_mode = getattr(
            self.hypothesis_cfg,
            "pose_error_mode",
            "rms_cone_displacement",
        )
        self.reference_radius = float(
            getattr(self.hypothesis_cfg, "reference_radius", 10.0)
        )

    @staticmethod
    def _extract_hypothesis_config(
        cfg: Config | HypothesisConfig | Mapping[str, Any] | Any,
    ) -> HypothesisConfig:
        if isinstance(cfg, HypothesisConfig):
            return cfg
        if isinstance(cfg, Config):
            return cfg.hypothesis
        if isinstance(cfg, Mapping):
            value = cfg.get("hypothesis", {})
            if isinstance(value, HypothesisConfig):
                return value
            if isinstance(value, Mapping):
                values = dict(value)
                if "near_zero_prob" in values:
                    values.setdefault(
                        "near_zero_probability",
                        values.pop("near_zero_prob"),
                    )
                    values.pop("near_zero_prob", None)
                if "num_hypotheses" not in values and "count" in values:
                    values["num_hypotheses"] = values.pop("count")
                unknown = set(values) - {
                    "num_hypotheses",
                    "near_zero_probability",
                    "magnitude_bins",
                    "combinations",
                    "pose_error_mode",
                    "reference_radius",
                }
                if unknown:
                    names = ", ".join(sorted(unknown))
                    raise ValueError(f"Unknown hypothesis configuration key: {names}")
                return HypothesisConfig(**values)
        return HypothesisConfig()

    @staticmethod
    def _extract_perception_config(
        cfg: Config | HypothesisConfig | Mapping[str, Any] | Any,
    ) -> PerceptionConfig:
        if isinstance(cfg, Config):
            return cfg.perception
        if isinstance(cfg, Mapping):
            perception = cfg.get("perception", {})
            if isinstance(perception, PerceptionConfig):
                return perception
            if isinstance(perception, Mapping):
                pose_value = perception.get("pose_noise")
                sensor_value = perception.get("sensor_noise")
                pose = (
                    PoseNoiseConfig(**pose_value)
                    if isinstance(pose_value, Mapping)
                    else pose_value
                    if isinstance(pose_value, PoseNoiseConfig)
                    else PoseNoiseConfig()
                )
                sensor = (
                    SensorNoiseConfig(**sensor_value)
                    if isinstance(sensor_value, Mapping)
                    else sensor_value
                    if isinstance(sensor_value, SensorNoiseConfig)
                    else SensorNoiseConfig()
                )
                return PerceptionConfig(pose_noise=pose, sensor_noise=sensor)
        return PerceptionConfig()

    def _purpose_rng(self, purpose: str) -> np.random.Generator:
        state = repr(self.rng.bit_generator.state).encode("utf-8")
        digest = sha256(state + b":" + purpose.encode("utf-8")).digest()
        return np.random.default_rng(int.from_bytes(digest[:8], "big"))

    @staticmethod
    def _pose_vector(pose: NDArray[np.float64] | list[float] | tuple[float, ...]) -> np.ndarray:
        pose_array = np.asarray(pose, dtype=np.float64)
        if pose_array.shape == (3, 3):
            return np.array(
                [
                    pose_array[0, 2],
                    pose_array[1, 2],
                    np.arctan2(pose_array[1, 0], pose_array[0, 0]),
                ],
                dtype=np.float64,
            )
        if pose_array.shape in ((2,), (3,)):
            return np.array(
                [
                    pose_array[0],
                    pose_array[1],
                    pose_array[2] if pose_array.shape == (3,) else 0.0,
                ],
                dtype=np.float64,
            )
        raise ValueError("true_pose must be (x, y), (x, y, yaw), or a 3x3 SE2 matrix")

    @staticmethod
    def _compose_poses(
        true_pose: NDArray[np.float64] | list[float] | tuple[float, ...],
        delta: PoseError,
    ) -> np.ndarray:
        true = HypothesisGenerator._pose_vector(true_pose)
        cos_yaw = np.cos(true[2])
        sin_yaw = np.sin(true[2])
        translated = np.array(
            [
                cos_yaw * delta.dx - sin_yaw * delta.dy,
                sin_yaw * delta.dx + cos_yaw * delta.dy,
            ]
        )
        return np.array(
            [
                true[0] + translated[0],
                true[1] + translated[1],
                true[2] + delta.dyaw,
            ],
            dtype=np.float64,
        )

    def _draw_delta(self, rng: np.random.Generator, index: int) -> PoseError:
        bins = getattr(
            self.hypothesis_cfg,
            "magnitude_bins",
            [[0.05, 0.25], [0.25, 0.75], [0.75, 1.5], [1.5, 3.0], [3.0, 5.0]],
        )
        combinations = getattr(
            self.hypothesis_cfg,
            "combinations",
            ["translation_only", "yaw_only", "combined"],
        )
        if not bins:
            bins = [[0.25, 1.0]]
        if not combinations:
            combinations = ["combined"]

        bin_index = index % len(bins)
        low_high = bins[bin_index]
        if len(low_high) != 2:
            raise ValueError("Each magnitude bin must contain [minimum, maximum]")
        minimum = float(low_high[0])
        maximum = float(low_high[1])
        if maximum < minimum or minimum < 0:
            raise ValueError("Magnitude bins must satisfy 0 <= minimum <= maximum")

        near_probability = float(
            getattr(self.hypothesis_cfg, "near_zero_probability", 0.3)
        )
        if index == 0 and rng.random() < near_probability:
            magnitude = float(rng.uniform(0.0, max(minimum, 0.05)))
        else:
            magnitude = float(rng.uniform(minimum, maximum))

        combination = str(combinations[index % len(combinations)])
        angle = float(rng.uniform(-np.pi, np.pi))

        if combination == "translation_only":
            return PoseError(
                dx=float(magnitude * np.cos(angle)),
                dy=float(magnitude * np.sin(angle)),
                dyaw=0.0,
            )
        if combination == "yaw_only":
            return PoseError(
                dx=0.0,
                dy=0.0,
                dyaw=float(magnitude),
            )
        if combination == "combined":
            translation_fraction = float(rng.uniform(0.35, 0.75))
            return PoseError(
                dx=float(magnitude * translation_fraction * np.cos(angle)),
                dy=float(magnitude * translation_fraction * np.sin(angle)),
                dyaw=float(magnitude * (1.0 - translation_fraction)),
            )
        raise ValueError(
            "Hypothesis combinations must be translation_only, yaw_only, or combined"
        )

    def generate(
        self,
        track: Track,
        true_pose: NDArray[np.float64] | list[float] | tuple[float, ...],
    ) -> SceneSample:
        """Generate a reference view and independently observed hypotheses."""

        true_pose_vector = self._pose_vector(true_pose)
        simulator = PerceptionSimulator(self.perception_cfg, self.rng)
        reference = simulator.observe(track, true_pose_vector)

        count = int(getattr(self.hypothesis_cfg, "num_hypotheses", 5))
        if count < 1:
            raise ValueError("num_hypotheses must be at least 1")

        pose_errors: list[PoseError] = []
        frames: list[Frame] = []
        seeds: list[int] = []

        for index in range(count):
            seed = int(
                sha256(
                    repr(self.rng.bit_generator.state).encode("utf-8")
                    + f":hypothesis:{index}".encode("ascii")
                ).hexdigest()[:16],
                16,
            )
            seeds.append(seed)
            rng = np.random.default_rng(seed)
            delta = self._draw_delta(rng, index)
            pose_errors.append(delta)
            perturbed_pose = self._compose_poses(true_pose_vector, delta)

            hypothesis_rng = np.random.default_rng(
                int(sha256(f"{seed}:hypothesis-sensor".encode()).hexdigest()[:16], 16)
            )
            hypothesis_simulator = PerceptionSimulator(
                self.perception_cfg,
                hypothesis_rng,
            )
            hypothesis = hypothesis_simulator.observe(track, perturbed_pose)
            frames.append(hypothesis)

        permutation_rng = self._purpose_rng("hypothesis:permutation")
        permutation = np.arange(count, dtype=np.int64)
        permutation_rng.shuffle(permutation)
        hypotheses = [frames[int(index)] for index in permutation]
        permuted_errors = [pose_errors[int(index)] for index in permutation]

        error_scalars = [
            pose_error_scalar(
                error.dx,
                error.dy,
                error.dyaw,
                mode=self.pose_error_mode,
                ring_radius=self.reference_radius,
            )
            for error in permuted_errors
        ]

        track_id = getattr(track, "metadata", {}).get("track_id")
        segment_id = getattr(track, "metadata", {}).get("segment_id")

        meta = {
            "pose_errors": [
                {
                    "dx": error.dx,
                    "dy": error.dy,
                    "dyaw": error.dyaw,
                }
                for error in permuted_errors
            ],
            "error_scalars": error_scalars,
            "permutation": permutation.tolist(),
            "track_id": track_id,
            "segment_id": segment_id,
            "seeds": [
                seeds[int(index)]
                for index in permutation
            ],
        }

        return SceneSample(reference=reference, hypotheses=hypotheses, meta=meta)


__all__ = ["SceneSample", "HypothesisGenerator"]
