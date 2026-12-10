"""Run every configured ablation arm over identical seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch

from fsmatch.baselines.colour_icp import ColourICP
from fsmatch.baselines.feature_stats import FeatureStatsRanker
from fsmatch.config import LossConfig, config_hash, load_config
from fsmatch.data.hypothesis import HypothesisGenerator
from fsmatch.data.perception import PerceptionSimulator
from fsmatch.data.track_generator import TrackGenerator
from fsmatch.evaluation.ablation_runner import run_ablations
from fsmatch.features.edge_features import compute_edge_features
from fsmatch.features.node_features import compute_node_features
from fsmatch.graph.builder import ConstellationBuilder
from fsmatch.models.ablation_variants import build_model
from fsmatch.sampling.shared_field import SharedField


DEFAULT_BASE_CONFIGS = (
    "configs/data/default.yaml",
    "configs/graph/knn.yaml",
    "configs/sampling/default.yaml",
    "configs/features/default.yaml",
    "configs/model/siamese_gine.yaml",
    "configs/train/default.yaml",
    "configs/eval/default.yaml",
)


def _sync_loss_cfg(cfg: Any) -> None:
    """Copy train loss defaults without overwriting arm-specific loss values."""
    defaults = LossConfig()
    for name in (
        "noise_weight",
        "ranking_weight",
        "collapse_weight",
        "collapse_enabled",
        "pose_tolerance",
        "ranking_margin",
        "tolerance_reference",
        "ranking_mode",
        "ranking_temperature",
        "variance_weight",
        "covariance_weight",
        "collapse_gamma",
    ):
        if (
            hasattr(cfg.train, name)
            and getattr(cfg.loss, name) == getattr(defaults, name)
        ):
            setattr(cfg.loss, name, getattr(cfg.train, name))


def _graph_to_tensors(graph: Any, cfg: Any) -> dict[str, torch.Tensor]:
    """Build the same enriched input tensors for ablations that 04_train.py uses."""
    node_features, _node_mask, _node_names = compute_node_features(graph, cfg)
    edge_features, _edge_mask, _edge_names = compute_edge_features(graph, cfg)

    positions = np.asarray(graph.positions, dtype=np.float32).reshape(-1, 2)
    kinds = np.asarray(graph.kind, dtype=np.int64).reshape(-1)
    cone_type = np.asarray(graph.cone_type, dtype=np.int64).reshape(-1)
    edge_index = np.asarray(graph.edge_index, dtype=np.int64).reshape(2, -1)

    edge_types = np.asarray(graph.edge_type).astype(str).reshape(-1)
    edge_type_ids = np.zeros(len(edge_types), dtype=np.int64)
    edge_type_ids[edge_types == "path"] = 1
    edge_type_ids[edge_types == "both"] = 2

    primary_edge_ids = np.flatnonzero(
        (edge_types == "path") | (edge_types == "both")
    ).astype(np.int64)

    return {
        "x": torch.as_tensor(node_features, dtype=torch.float32),
        "edge_attr": torch.as_tensor(edge_features, dtype=torch.float32),
        "edge_index": torch.as_tensor(edge_index, dtype=torch.long),
        "pos": torch.as_tensor(positions, dtype=torch.float32),
        "kind": torch.as_tensor(kinds, dtype=torch.long),
        "cone_type": torch.as_tensor(cone_type, dtype=torch.long),
        "edge_type": torch.as_tensor(edge_type_ids, dtype=torch.long),
        "primary_edge_ids": torch.as_tensor(primary_edge_ids, dtype=torch.long),
    }


def _batch_graphs(graphs: Sequence[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    if not graphs:
        raise ValueError("Cannot batch an empty graph sequence")

    node_offset = 0
    edge_offset = 0
    batched: dict[str, list[torch.Tensor]] = {
        "x": [],
        "edge_attr": [],
        "edge_index": [],
        "pos": [],
        "kind": [],
        "cone_type": [],
        "edge_type": [],
        "batch": [],
        "primary_edge_ids": [],
    }

    for graph_id, graph in enumerate(graphs):
        x = graph["x"]
        edge_index = graph["edge_index"]
        edge_attr = graph["edge_attr"]
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape (2, E)")
        if edge_index.shape[1] != edge_attr.shape[0]:
            raise ValueError("edge_index and edge_attr edge counts differ")
        if len(graph["edge_type"]) != edge_index.shape[1]:
            raise ValueError("edge_type and edge_index edge counts differ")
        batched["x"].append(x)
        batched["edge_attr"].append(edge_attr)
        batched["edge_index"].append(edge_index + node_offset)
        batched["pos"].append(graph["pos"])
        batched["kind"].append(graph["kind"])
        batched["cone_type"].append(graph["cone_type"])
        batched["edge_type"].append(graph["edge_type"])
        batched["batch"].append(torch.full((len(x),), graph_id, dtype=torch.long))
        batched["primary_edge_ids"].append(graph["primary_edge_ids"] + edge_offset)

        node_offset += len(x)
        edge_offset += edge_index.shape[1]

    return {
        key: torch.cat(values, dim=1 if key == "edge_index" else 0)
        for key, values in batched.items()
    }


def _make_noise_view(frame: Any, cfg: Any, seed: int) -> Any:
    simulator = PerceptionSimulator(cfg.perception, np.random.default_rng(seed))
    sensor = simulator.sensor
    result = frame

    if getattr(sensor, "enabled", False):
        if getattr(sensor, "measurement_noise_enabled", False):
            result = simulator.add_measurement_noise(result)
        if getattr(sensor, "dropout_enabled", False):
            result = simulator.drop_cones(
                result,
                float(getattr(sensor, "dropout_prob", 0.0)),
            )
        if getattr(sensor, "false_detections_enabled", False):
            result = simulator.add_false_detections(
                result,
                float(getattr(sensor, "false_positive_prob", 0.0)),
                domain=(
                    float(getattr(sensor, "max_range_m", 20.0)),
                    float(getattr(sensor, "fov_rad", 2.0 * np.pi)),
                ),
            )
        if getattr(sensor, "class_flip_enabled", False):
            result = simulator.flip_classes(
                result,
                getattr(sensor, "confusion_matrix", None),
            )
    return result


def _collate_scene_items(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not items:
        raise ValueError("Cannot collate an empty scene batch")
    hypothesis_count = len(items[0]["hypotheses"])
    if hypothesis_count < 1 or any(
        len(item["hypotheses"]) != hypothesis_count for item in items
    ):
        raise ValueError(
            "Every scene in a batch must have the same non-zero hypothesis count"
        )
    return {
        "reference": _batch_graphs([item["reference"] for item in items]),
        "hypotheses": [
            _batch_graphs([item["hypotheses"][index] for item in items])
            for index in range(hypothesis_count)
        ],
        "noise_reference": _batch_graphs([item["noise_reference"] for item in items]),
        "meta": [item["meta"] for item in items],
    }


def _scene_factory(cfg: Any):
    def create(seed: int) -> Iterable[Any]:
        count = max(2, int(getattr(cfg.track, "num_tracks", 20)))
        scenes = []
        for scene_id in range(count):
            rng = np.random.default_rng(seed + scene_id)
            track = TrackGenerator(cfg.track, rng).generate()
            track.metadata = {
                **(track.metadata or {}),
                "track_id": int(scene_id),
                "segment_id": int(scene_id),
            }
            scenes.append(HypothesisGenerator(cfg, rng).generate(track, (0.0, 0.0, 0.0)))
        return tuple(scenes)

    return create


def _loaders_factory(cfg: Any, seed: int, scenes: Sequence[Any]) -> dict[str, Any]:
    configured_sampling_seed = getattr(cfg.sampling, "seed", None)
    sampling_seed = seed + int(configured_sampling_seed or 0)
    shared_field = bool(getattr(cfg.sampling, "shared_field", True))
    items: list[dict[str, Any]] = []

    for scene_id, sample in enumerate(scenes):
        def build_graph(frame: Any, graph_index: int) -> Any:
            field_seed = sampling_seed + scene_id * 1_000_003
            if not shared_field:
                field_seed += graph_index
            field = SharedField.create(
                (-20.0, 20.0, -20.0, 20.0),
                base_rate=0.08,
                rng=np.random.default_rng(field_seed),
            )
            return ConstellationBuilder(cfg, field).build(frame)

        reference_graph = build_graph(sample.reference, 0)
        hypothesis_graphs = [
            build_graph(frame, index + 1)
            for index, frame in enumerate(sample.hypotheses)
        ]
        noise_frame = _make_noise_view(
            sample.reference,
            cfg,
            seed + scene_id + 9_000_001,
        )
        noise_graph = build_graph(noise_frame, len(hypothesis_graphs) + 1)

        meta = {
            "scene_id": int(scene_id),
            "track_id": int(scene_id),
            "error_scalars": list(sample.meta["error_scalars"]),
        }
        items.append(
            {
                "reference": _graph_to_tensors(reference_graph, cfg),
                "hypotheses": [
                    _graph_to_tensors(graph, cfg) for graph in hypothesis_graphs
                ],
                "noise_reference": _graph_to_tensors(noise_graph, cfg),
                "meta": meta,
            }
        )

    count = len(items)
    permutation = np.random.default_rng(seed).permutation(count).tolist()
    val_count = min(count - 1, max(1, int(round(count * 0.2))))
    val_ids = permutation[:val_count]
    train_ids = permutation[val_count:] if val_count < count else permutation

    batch_size = max(1, int(getattr(cfg.train, "batch_size", 32)))

    def make_batches(indices: Sequence[int], *, shuffle: bool) -> list[dict[str, Any]]:
        ordered = list(indices)
        if shuffle:
            ordered = np.random.default_rng(seed + 1).permutation(ordered).tolist()
        return [
            _collate_scene_items(
                [items[idx] for idx in ordered[start : start + batch_size]]
            )
            for start in range(0, len(ordered), batch_size)
        ]

    return {
        "train": make_batches(train_ids, shuffle=True),
        "val": make_batches(val_ids, shuffle=False),
        "train_samples": [scenes[idx] for idx in train_ids],
        "val_samples": [scenes[idx] for idx in val_ids],
    }


class _BaselineTrainer:
    def __init__(self, model: Any, loaders: Any, cfg: Any) -> None:
        del cfg
        self.model = model
        self.train_samples = loaders.get("train_samples", [])
        self.val_samples = loaders.get("val_samples", [])
        self.best_spearman = 0.0

    def fit(self) -> list[dict[str, Any]]:
        if isinstance(self.model, FeatureStatsRanker):
            if not self.train_samples:
                raise ValueError("FeatureStatsRanker requires training scenes")
            self.model.fit(
                [sample.reference for sample in self.train_samples],
                [sample.hypotheses for sample in self.train_samples],
                [sample.meta["error_scalars"] for sample in self.train_samples],
            )
        return []

    def validate(self) -> dict[str, float]:
        from fsmatch.training.trainer import _spearman

        if not self.val_samples:
            return {"top1": 0.0, "spearman": 0.0}

        top1_correct = 0
        spearmans: list[float] = []
        with torch.no_grad():
            for sample in self.val_samples:
                if hasattr(self.model, "score_hypotheses"):
                    raw_scores = self.model.score_hypotheses(sample.reference, sample.hypotheses)
                elif hasattr(self.model, "score"):
                    raw_scores = self.model.score(sample.reference, sample.hypotheses)
                else:
                    raw_scores = self.model(sample.reference, sample.hypotheses)

                if hasattr(raw_scores, "detach"):
                    raw_scores = raw_scores.detach().cpu().numpy()
                scores = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
                errors = np.asarray(sample.meta["error_scalars"], dtype=np.float64)
                top1_correct += int(int(np.argmax(scores)) == int(np.argmin(errors)))
                spearmans.append(_spearman(scores, -errors))

        mean_spearman = float(np.mean(spearmans)) if spearmans else 0.0
        self.best_spearman = mean_spearman
        return {
            "top1": top1_correct / len(self.val_samples),
            "spearman": mean_spearman,
        }


def _model_factory(cfg: Any) -> Any:
    _sync_loss_cfg(cfg)
    name = str(getattr(cfg.model, "name", "siamese_gine")).lower()
    if name in {"colour_icp", "b1_colour_icp"}:
        return ColourICP()
    if name in {"feature_stats", "b2_feature_stats"}:
        return FeatureStatsRanker()
    return build_model(cfg)


def _trainer_factory(model: Any, loaders: Any, cfg: Any) -> Any:
    _sync_loss_cfg(cfg)
    name = str(getattr(cfg.model, "name", "")).lower()
    if name in {"colour_icp", "b1_colour_icp", "feature_stats", "b2_feature_stats"}:
        return _BaselineTrainer(model, loaders, cfg)
    from fsmatch.training.trainer import Trainer

    return Trainer(model, loaders, cfg)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", default="configs/ablations")
    parser.add_argument("--base-config", action="append", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--output", default="reports/ablations.json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    base_paths = tuple(args.base_config or DEFAULT_BASE_CONFIGS)
    cfg = load_config(base_paths)
    results = run_ablations(
        config_dir=args.config_dir,
        seeds=args.seeds,
        scene_factory=_scene_factory(cfg),
        loaders_factory=_loaders_factory,
        base_config_paths=base_paths,
        model_factory=_model_factory,
        trainer_factory=_trainer_factory,
        n_bootstrap=args.n_bootstrap,
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")

    arm_dir = Path(args.config_dir)
    for arm_path in sorted(arm_dir.glob("*.yaml")):
        arm_cfg = load_config([*base_paths, arm_path])
        print(f"Arm {arm_path.stem}: {config_hash(arm_cfg)}")
    print(f"Results: {output.resolve()}")
    print(f"Config: {config_hash(cfg)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
