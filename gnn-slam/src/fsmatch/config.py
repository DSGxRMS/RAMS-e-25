"""Typed experiment configuration and configuration loading utilities."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml


@dataclass
class TrackConfig:
    num_tracks: int = 100
    points_per_track: int = 100
    track_length: int = 100
    seed: int = 42


@dataclass
class PoseNoiseConfig:
    enabled: bool = False
    translation_std_m: float = 0.0
    rotation_std_rad: float = 0.0
    xy_std_m: float = 0.0
    yaw_std_rad: float = 0.0


@dataclass
class SensorNoiseConfig:
    enabled: bool = False
    range_std_m: float = 0.0
    bearing_std_rad: float = 0.0
    dropout_prob: float = 0.0
    false_positive_prob: float = 0.0
    measurement_noise_enabled: bool = False
    dropout_enabled: bool = False
    false_detections_enabled: bool = False
    class_flip_enabled: bool = False
    fov_rad: float = 2.0 * 3.141592653589793
    max_range_m: float = 20.0
    detection_probability_base: float = 0.99
    detection_probability_decay: float = 0.005
    confusion_matrix: list[list[float]] | None = None


@dataclass
class PerceptionConfig:
    pose_noise: PoseNoiseConfig = None  # type: ignore[assignment]
    sensor_noise: SensorNoiseConfig = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.pose_noise is None:
            self.pose_noise = PoseNoiseConfig()
        if self.sensor_noise is None:
            self.sensor_noise = SensorNoiseConfig()


@dataclass
class SamplingConfig:
    method: str = "uniform"
    num_samples: int = 64
    shared_field: bool = True
    seed: int | None = None


@dataclass
class GraphConfig:
    type: str = "knn"
    k: int = 8
    radius_m: float | None = None
    directed: bool = False


@dataclass
class GateConfig:
    identical_max_distance: float = 0.05
    min_monotonicity: float = 0.70
    min_separability_ratio: float = 1.50
    max_seed_variance: float = 0.05
    min_aux_gain: float = 0.00


@dataclass
class FeatureConfig:
    node_features: list[str] = None  # type: ignore[assignment]
    edge_features: list[str] = None  # type: ignore[assignment]
    normalize: bool = True

    def __post_init__(self) -> None:
        if self.node_features is None:
            self.node_features = []
        if self.edge_features is None:
            self.edge_features = []


@dataclass
class ModelConfig:
    name: str = "siamese_gine"
    variant: str = "full"
    hidden_dim: int = 128
    embedding_dim: int = 128
    num_layers: int = 4
    dropout: float = 0.1
    node_channels: int = 20
    edge_channels: int = 10
    cone_pool: str = "attention"
    aux_pool: str = "mean_max"
    aux_weight: float = 1.0
    density_weighted_aux: bool = False
    pool: str = "hierarchical"
    disable_edge_attrs: bool = False
    disable_path_attrs: bool = False
    similarity: str = "cosine"
    score_head: bool | dict[str, Any] = False
    num_hypotheses: int = 5
    mlp_hidden_dim: int | None = None


@dataclass
class TrainConfig:
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 1e-3
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 42
    early_stopping_patience: int = 10
    noise_weight: float = 1.0
    ranking_weight: float = 1.0
    collapse_weight: float = 0.0
    collapse_enabled: bool = False
    pose_tolerance: float = 0.0
    ranking_margin: float = 0.2
    tolerance_reference: float | None = None
    ranking_mode: str = "pairwise"
    ranking_temperature: float = 1.0
    variance_weight: float = 1.0
    covariance_weight: float = 1.0
    collapse_gamma: float = 1.0


@dataclass
class LossConfig:
    noise_weight: float = 1.0
    ranking_weight: float = 1.0
    collapse_weight: float = 0.0
    collapse_enabled: bool = False
    pose_tolerance: float = 0.0
    ranking_margin: float = 0.2
    tolerance_reference: float | None = None
    ranking_mode: str = "pairwise"
    ranking_temperature: float = 1.0
    variance_weight: float = 1.0
    covariance_weight: float = 1.0
    collapse_gamma: float = 1.0


@dataclass
class EvalConfig:
    batch_size: int = 32
    top_k: int = 10
    seed: int = 42
    output_dir: str = "reports"


@dataclass
class HypothesisConfig:
    num_hypotheses: int = 5
    near_zero_probability: float = 0.3
    magnitude_bins: list[list[float]] = None  # type: ignore[assignment]
    combinations: list[str] = None  # type: ignore[assignment]
    pose_error_mode: str = "rms_cone_displacement"
    reference_radius: float = 10.0

    def __post_init__(self) -> None:
        if self.magnitude_bins is None:
            self.magnitude_bins = [
                [0.05, 0.25],
                [0.25, 0.75],
                [0.75, 1.5],
                [1.5, 3.0],
                [3.0, 5.0],
            ]
        if self.combinations is None:
            self.combinations = ["translation_only", "yaw_only", "combined"]


@dataclass
class Config:
    track: TrackConfig = None  # type: ignore[assignment]
    perception: PerceptionConfig = None  # type: ignore[assignment]
    sampling: SamplingConfig = None  # type: ignore[assignment]
    graph: GraphConfig = None  # type: ignore[assignment]
    features: FeatureConfig = None  # type: ignore[assignment]
    gate: GateConfig = None  # type: ignore[assignment]
    model: ModelConfig = None  # type: ignore[assignment]
    train: TrainConfig = None  # type: ignore[assignment]
    loss: LossConfig = None  # type: ignore[assignment]
    eval: EvalConfig = None  # type: ignore[assignment]
    hypothesis: HypothesisConfig = None  # type: ignore[assignment]
    seed: int = 42
    pose_noise: PoseNoiseConfig = None  # type: ignore[assignment]
    sensor_noise: SensorNoiseConfig = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.track is None:
            self.track = TrackConfig()
        if self.perception is None:
            self.perception = PerceptionConfig()
        if self.sampling is None:
            self.sampling = SamplingConfig()
        if self.graph is None:
            self.graph = GraphConfig()
        if self.features is None:
            self.features = FeatureConfig()
        if self.gate is None:
            self.gate = GateConfig()
        if self.model is None:
            self.model = ModelConfig()
        if self.train is None:
            self.train = TrainConfig()
        if self.loss is None:
            self.loss = LossConfig()
        if self.eval is None:
            self.eval = EvalConfig()
        if self.hypothesis is None:
            self.hypothesis = HypothesisConfig()
        if self.pose_noise is None:
            self.pose_noise = self.perception.pose_noise
        else:
            self.perception.pose_noise = self.pose_noise
        if self.sensor_noise is None:
            self.sensor_noise = self.perception.sensor_noise
        else:
            self.perception.sensor_noise = self.sensor_noise

def _deep_merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(dict(base))
    for key, value in overlay.items():
        if key in result and isinstance(result[key], Mapping) and isinstance(value, Mapping):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _field_names(cls: type[Any]) -> set[str]:
    return {item.name for item in fields(cls)}


def _convert(cls: type[Any], value: Mapping[str, Any], path: str) -> Any:
    value = dict(value)
    unknown = set(value) - _field_names(cls)
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"Unknown configuration key at '{path}': {names}")
    return cls(**value)


def _construct_config(data: Mapping[str, Any]) -> Config:
    data = dict(data)
    if "feature" in data:
        if "features" in data:
            raise ValueError("Use either 'feature' or 'features', not both")
        data["features"] = data.pop("feature")

    unknown_sections = set(data) - _field_names(Config)
    train_keys = _field_names(TrainConfig)
    if unknown_sections and unknown_sections.issubset(train_keys):
        data = {"train": data}
        unknown_sections = set(data) - _field_names(Config)
    if unknown_sections:
        names = ", ".join(sorted(unknown_sections))
        raise ValueError(f"Unknown configuration section: {names}")

    kwargs: dict[str, Any] = {}
    sections = {
        "track": TrackConfig,
        "perception": PerceptionConfig,
        "sampling": SamplingConfig,
        "graph": GraphConfig,
        "features": FeatureConfig,
        "gate": GateConfig,
        "model": ModelConfig,
        "train": TrainConfig,
        "loss": LossConfig,
        "eval": EvalConfig,
        "hypothesis": HypothesisConfig,
        "pose_noise": PoseNoiseConfig,
        "sensor_noise": SensorNoiseConfig,
    }
    for key, value in data.items():
        if key in sections:
            if not isinstance(value, Mapping):
                raise ValueError(f"Configuration section '{key}' must be a mapping")
            if key == "perception":
                perception_data = dict(value)
                nested: dict[str, Any] = {}
                for nested_key in ("pose_noise", "sensor_noise"):
                    nested_value = perception_data.pop(nested_key, None)
                    if nested_value is not None:
                        if not isinstance(nested_value, Mapping):
                            raise ValueError(
                                f"Configuration section 'perception.{nested_key}' must be a mapping"
                            )
                        nested_class = (
                            PoseNoiseConfig
                            if nested_key == "pose_noise"
                            else SensorNoiseConfig
                        )
                        nested[nested_key] = _convert(
                            nested_class, nested_value, f"perception.{nested_key}"
                        )
                unknown_perception = set(perception_data)
                if unknown_perception:
                    names = ", ".join(sorted(unknown_perception))
                    raise ValueError(
                        f"Unknown configuration key at 'perception': {names}"
                    )
                kwargs[key] = PerceptionConfig(**nested)
            else:
                kwargs[key] = _convert(sections[key], value, key)
        else:
            kwargs[key] = value
    return Config(**kwargs)


def _parse_override_value(text: str) -> Any:
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def _set_override(root: dict[str, Any], dotted_key: str, value: Any) -> None:
    if not dotted_key or dotted_key.startswith(".") or dotted_key.endswith(".") or ".." in dotted_key:
        raise ValueError(f"Invalid override key: '{dotted_key}'")
    parts = dotted_key.split(".")
    cursor = root
    for part in parts[:-1]:
        if part not in cursor:
            cursor[part] = {}
        elif not isinstance(cursor[part], dict):
            raise ValueError(
                f"Cannot apply override '{dotted_key}': '{part}' is not a mapping"
            )
        cursor = cursor[part]
    cursor[parts[-1]] = value


def load_config(
    paths: Sequence[str | Path] | None = None,
    overrides: Sequence[str] | None = None,
) -> Config:
    """Load YAML files in order, then apply dotted CLI-style overrides."""

    merged: dict[str, Any] = {}
    for path in paths or []:
        config_path = Path(path)
        if not config_path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        with config_path.open("r", encoding="utf-8") as handle:
            document = yaml.safe_load(handle) or {}
        if not isinstance(document, Mapping):
            raise ValueError(
                f"Configuration file must contain a YAML mapping: {config_path}"
            )
        merged = _deep_merge(merged, document)

    for override in overrides or []:
        if "=" not in override:
            raise ValueError(f"Invalid override '{override}'; expected a.b=c")
        key, text = override.split("=", 1)
        _set_override(merged, key.strip(), _parse_override_value(text.strip()))

    return _construct_config(merged)


def config_hash(cfg: Config) -> str:
    """Return a deterministic SHA-256 hash of a configuration."""

    canonical = json.dumps(
        asdict(cfg),
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()