"""Controlled perturbation experiments with tidy DataFrame results."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

try:
    import pandas as pd
except ImportError as exc:  # pragma: no cover
    raise ImportError("pandas is required for controlled experiments") from exc

from fsmatch.config import Config, TrackConfig
from fsmatch.data.perception import Frame, PerceptionSimulator
from fsmatch.data.track_generator import Track, TrackGenerator


DEFAULT_MAGNITUDES = (0.0, 0.25, 0.5, 1.0, 2.0)
DEFAULT_SEEDS = (11, 22, 33, 44, 55)


def _positive_int(value: Any, name: str) -> int:
    result = int(value)
    if result < 1:
        raise ValueError(f"{name} must be positive")
    return result


def _as_values(value: Any, default: Sequence[Any], name: str) -> list[Any]:
    if value is None:
        result = list(default)
    elif isinstance(value, (str, bytes, int, float)):
        result = [value]
    else:
        result = list(value)
    if not result:
        raise ValueError(f"{name} must not be empty")
    return result


def _seeds(sampling_seeds: Any, seed: int) -> list[int]:
    values = _as_values(sampling_seeds, DEFAULT_SEEDS, "sampling_seeds")
    return [int(value) for value in values]


def _track_config(cfg: Any) -> TrackConfig:
    if isinstance(cfg, Config):
        return cfg.track
    if isinstance(cfg, TrackConfig):
        return cfg
    if isinstance(cfg, Mapping):
        value = cfg.get("track", {})
        if isinstance(value, TrackConfig):
            return value
        if isinstance(value, Mapping):
            return TrackConfig(**value)
    return TrackConfig()


def _perception_config(cfg: Any) -> Any:
    if isinstance(cfg, Config):
        return cfg.perception
    if isinstance(cfg, Mapping):
        return cfg.get("perception", cfg)
    return cfg


def _generate_track(cfg: Any, scene_seed: int) -> Track:
    generator = TrackGenerator(_track_config(cfg), np.random.default_rng(scene_seed))
    return generator.generate()


def _observe(cfg: Any, track: Track, seed: int) -> Frame:
    pose = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    return PerceptionSimulator(_perception_config(cfg), np.random.default_rng(seed)).observe(
        track, pose
    )


def frame_descriptors(frame: Frame) -> dict[str, float | int]:
    xy = np.asarray(frame.xy, dtype=np.float64).reshape(-1, 2)
    classes = np.asarray(frame.cone_type, dtype=np.int64).reshape(-1)
    ranges = np.linalg.norm(xy, axis=1) if len(xy) else np.empty(0)
    bearings = np.arctan2(xy[:, 1], xy[:, 0]) if len(xy) else np.empty(0)
    result: dict[str, float | int] = {
        "cone_count": int(len(frame)),
        "aux_count": 0,
        "vehicle_count": 1,
        "mean_range": float(np.mean(ranges)) if len(ranges) else 0.0,
        "std_range": float(np.std(ranges)) if len(ranges) else 0.0,
        "mean_bearing": float(np.mean(bearings)) if len(bearings) else 0.0,
        "std_bearing": float(np.std(bearings)) if len(bearings) else 0.0,
    }
    for cone_class in range(4):
        result[f"class_{cone_class}_count"] = int(
            np.count_nonzero(classes == cone_class)
        )
    return result


def descriptors_from_frame(
    frame: Frame,
    *,
    missing_count: int = 0,
    misclassified_count: int = 0,
    representation: str | None = None,
) -> dict[str, float | int | str]:
    result: dict[str, float | int | str] = frame_descriptors(frame)
    result["missing_count"] = int(missing_count)
    result["misclassified_count"] = int(misclassified_count)
    if representation is not None:
        result["representation"] = representation
    return result


def _scene_frames(
    cfg: Any,
    num_scenes: int,
    sampling_seeds: Sequence[int],
) -> Iterable[tuple[int, int, Frame]]:
    for scene in range(num_scenes):
        for sampling_seed in sampling_seeds:
            scene_seed = scene * 1000003 + sampling_seed
            track = _generate_track(cfg, scene_seed)
            yield scene, int(sampling_seed), _observe(cfg, track, scene_seed)


def _tidy(rows: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(list(rows))
    if frame.empty:
        raise ValueError("experiment produced no rows")
    for column in ("scene", "seed", "condition", "magnitude", "descriptors"):
        if column not in frame:
            raise RuntimeError(f"experiment result missing required column: {column}")

    descriptor_keys = sorted(
        {
            str(key)
            for descriptors in frame["descriptors"]
            for key in descriptors
        }
    )
    for key in descriptor_keys:
        frame[f"descriptor_{key}"] = [
            descriptors.get(key) for descriptors in frame["descriptors"]
        ]
    return frame


def exp_identical(
    cfg: Any = None,
    *,
    num_scenes: int = 20,
    sampling_seeds: Any = None,
    seed: int = 42,
    magnitudes: Any = None,
) -> pd.DataFrame:
    num_scenes = _positive_int(num_scenes, "num_scenes")
    seeds = _seeds(sampling_seeds, seed)
    rows = []
    for scene, sampling_seed, frame in _scene_frames(cfg, num_scenes, seeds):
        rows.append({
            "scene": scene,
            "seed": sampling_seed,
            "condition": "identical",
            "magnitude": 0.0,
            "descriptors": descriptors_from_frame(frame),
        })
    return _tidy(rows)


def _translate(frame: Frame, dx: float, dy: float) -> Frame:
    return Frame(
        frame.xy + np.array([dx, dy], dtype=np.float64),
        frame.cone_type.copy(),
        frame.ids.copy(),
    )


def _rotate(frame: Frame, yaw: float) -> Frame:
    cosine, sine = np.cos(yaw), np.sin(yaw)
    return Frame(
        frame.xy @ np.array([[cosine, sine], [-sine, cosine]], dtype=np.float64),
        frame.cone_type.copy(),
        frame.ids.copy(),
    )


def _sweep(
    cfg: Any,
    num_scenes: int,
    sampling_seeds: Any,
    seed: int,
    magnitudes: Any,
    kind: str,
) -> pd.DataFrame:
    num_scenes = _positive_int(num_scenes, "num_scenes")
    seeds = _seeds(sampling_seeds, seed)
    values = _as_values(magnitudes, DEFAULT_MAGNITUDES, "magnitudes")
    condition = f"{kind}_sweep"
    rows = []
    for scene, sampling_seed, frame in _scene_frames(cfg, num_scenes, seeds):
        for magnitude_value in values:
            magnitude = float(magnitude_value)
            if kind == "longitudinal":
                transformed = _translate(frame, magnitude, 0.0)
            elif kind == "lateral":
                transformed = _translate(frame, 0.0, magnitude)
            elif kind == "yaw":
                transformed = _rotate(frame, magnitude)
                condition = "yaw_sweep"
            else:
                transformed = _rotate(
                    _translate(frame, magnitude, magnitude),
                    magnitude,
                )
                condition = "combined_sweep"
            rows.append({
                "scene": scene,
                "seed": sampling_seed,
                "condition": condition,
                "magnitude": magnitude,
                "descriptors": descriptors_from_frame(transformed),
            })
    return _tidy(rows)


def exp_longitudinal_sweep(
    cfg: Any = None,
    *,
    num_scenes: int = 20,
    sampling_seeds: Any = None,
    magnitudes: Any = None,
    seed: int = 42,
) -> pd.DataFrame:
    return _sweep(cfg, num_scenes, sampling_seeds, seed, magnitudes, "longitudinal")


def exp_lateral_sweep(
    cfg: Any = None,
    *,
    num_scenes: int = 20,
    sampling_seeds: Any = None,
    magnitudes: Any = None,
    seed: int = 42,
) -> pd.DataFrame:
    return _sweep(cfg, num_scenes, sampling_seeds, seed, magnitudes, "lateral")


def exp_yaw_sweep(
    cfg: Any = None,
    *,
    num_scenes: int = 20,
    sampling_seeds: Any = None,
    magnitudes: Any = None,
    seed: int = 42,
) -> pd.DataFrame:
    return _sweep(cfg, num_scenes, sampling_seeds, seed, magnitudes, "yaw")


def exp_combined_sweep(
    cfg: Any = None,
    *,
    num_scenes: int = 20,
    sampling_seeds: Any = None,
    magnitudes: Any = None,
    seed: int = 42,
) -> pd.DataFrame:
    return _sweep(cfg, num_scenes, sampling_seeds, seed, magnitudes, "combined")


def exp_noise_only(
    cfg: Any = None,
    *,
    num_scenes: int = 20,
    sampling_seeds: Any = None,
    magnitudes: Any = None,
    noise_magnitudes: Any = None,
    seed: int = 42,
) -> pd.DataFrame:
    num_scenes = _positive_int(num_scenes, "num_scenes")
    seeds = _seeds(sampling_seeds, seed)
    values = _as_values(
        noise_magnitudes if noise_magnitudes is not None else magnitudes,
        DEFAULT_MAGNITUDES,
        "noise_magnitudes",
    )
    rows = []
    for scene, sampling_seed, frame in _scene_frames(cfg, num_scenes, seeds):
        for magnitude_value in values:
            magnitude = float(magnitude_value)
            rng = np.random.default_rng(
                sampling_seed * 1009 + scene * 101 + int(round(magnitude * 1000))
            )
            ranges = np.linalg.norm(frame.xy, axis=1)
            bearings = np.arctan2(frame.xy[:, 1], frame.xy[:, 0])
            noisy_ranges = np.maximum(
                0.0,
                ranges + rng.normal(0.0, magnitude, len(ranges)),
            )
            noisy_bearings = bearings + rng.normal(
                0.0,
                magnitude,
                len(bearings),
            )
            noisy_xy = np.column_stack((
                noisy_ranges * np.cos(noisy_bearings),
                noisy_ranges * np.sin(noisy_bearings),
            ))
            transformed = Frame(
                noisy_xy,
                frame.cone_type.copy(),
                frame.ids.copy(),
            )
            rows.append({
                "scene": scene,
                "seed": sampling_seed,
                "condition": "noise_only",
                "magnitude": magnitude,
                "descriptors": descriptors_from_frame(transformed),
            })
    return _tidy(rows)


def exp_missing_and_misclassified(
    cfg: Any = None,
    *,
    num_scenes: int = 20,
    sampling_seeds: Any = None,
    magnitudes: Any = None,
    missing_rates: Any = None,
    misclassification_rates: Any = None,
    seed: int = 42,
) -> pd.DataFrame:
    num_scenes = _positive_int(num_scenes, "num_scenes")
    seeds = _seeds(sampling_seeds, seed)
    missing_values = _as_values(
        missing_rates if missing_rates is not None else magnitudes,
        (0.0, 0.1, 0.25, 0.5),
        "missing_rates",
    )
    misclassified_values = _as_values(
        misclassification_rates,
        (0.0, 0.1, 0.25),
        "misclassification_rates",
    )
    rows = []
    for scene, sampling_seed, frame in _scene_frames(cfg, num_scenes, seeds):
        for missing_value in missing_values:
            for misclassified_value in misclassified_values:
                missing_rate = float(missing_value)
                misclassified_rate = float(misclassified_value)
                if not 0 <= missing_rate <= 1 or not 0 <= misclassified_rate <= 1:
                    raise ValueError("missing rate must be within [0, 1]")
                if not 0 <= misclassified_rate <= 1:
                    raise ValueError("misclassification rate must be within [0, 1]")

                rng = np.random.default_rng(
                    sampling_seed * 10007
                    + scene * 1009
                    + int(round((missing_rate + misclassified_rate) * 1000))
                )
                keep = rng.random(len(frame)) >= missing_rate
                missing_count = int(len(frame) - np.count_nonzero(keep))
                xy = frame.xy[keep].copy()
                classes = frame.cone_type[keep].copy()
                ids = frame.ids[keep].copy()
                flip_mask = rng.random(len(classes)) < misclassified_rate
                misclassified_count = int(np.count_nonzero(flip_mask))
                for index in np.flatnonzero(flip_mask):
                    choices = [value for value in range(4) if value != classes[index]]
                    classes[index] = int(rng.choice(choices))

                transformed = Frame(xy, classes, ids)
                rows.append({
                    "scene": scene,
                    "seed": sampling_seed,
                    "condition": "missing_and_misclassified",
                    "magnitude": float(missing_rate + misclassified_rate),
                    "descriptors": descriptors_from_frame(
                        transformed,
                        missing_count=missing_count,
                        misclassified_count=misclassified_count,
                    ),
                })
    return _tidy(rows)


def exp_seed_variation(
    cfg: Any = None,
    *,
    num_scenes: int = 20,
    sampling_seeds: Any = None,
    seed: int = 42,
    magnitudes: Any = None,
) -> pd.DataFrame:
    num_scenes = _positive_int(num_scenes, "num_scenes")
    seeds = _seeds(sampling_seeds, seed)
    rows = []
    for scene, sampling_seed, frame in _scene_frames(cfg, num_scenes, seeds):
        rows.append({
            "scene": scene,
            "seed": sampling_seed,
            "condition": "seed_variation",
            "magnitude": 0.0,
            "descriptors": descriptors_from_frame(frame),
        })
    return _tidy(rows)


def exp_aux_value(
    cfg: Any = None,
    *,
    num_scenes: int = 20,
    sampling_seeds: Any = None,
    representations: Any = None,
    seed: int = 42,
    magnitudes: Any = None,
) -> pd.DataFrame:
    num_scenes = _positive_int(num_scenes, "num_scenes")
    seeds = _seeds(sampling_seeds, seed)
    values = _as_values(
        representations,
        ("cone_only", "cone_vehicle", "full"),
        "representations",
    )
    allowed = {"cone_only", "cone_vehicle", "full"}
    rows = []
    for scene, sampling_seed, frame in _scene_frames(cfg, num_scenes, seeds):
        for representation_value in values:
            representation = str(representation_value).lower()
            if representation not in allowed:
                raise ValueError(
                    "representations must contain cone_only, cone_vehicle, and/or full"
                )
            descriptors = descriptors_from_frame(
                frame,
                representation=representation,
            )
            if representation == "cone_only":
                descriptors["vehicle_count"] = 0
                descriptors["aux_count"] = 0
            elif representation == "cone_vehicle":
                descriptors["vehicle_count"] = 1
                descriptors["aux_count"] = 0
            else:
                descriptors["vehicle_count"] = 1
                descriptors["aux_count"] = 1
            rows.append({
                "scene": scene,
                "seed": sampling_seed,
                "condition": representation,
                "magnitude": 0.0,
                "descriptors": descriptors,
            })
    return _tidy(rows)


__all__ = [
    "frame_descriptors",
    "descriptors_from_frame",
    "exp_identical",
    "exp_longitudinal_sweep",
    "exp_lateral_sweep",
    "exp_yaw_sweep",
    "exp_combined_sweep",
    "exp_noise_only",
    "exp_missing_and_misclassified",
    "exp_seed_variation",
    "exp_aux_value",
]