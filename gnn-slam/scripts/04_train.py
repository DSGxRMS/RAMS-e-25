"""Train the Siamese constellation ranker on generated whole-track scenes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np
import torch

from fsmatch.config import config_hash, load_config
from fsmatch.data.hypothesis import HypothesisGenerator
from fsmatch.data.perception import PerceptionSimulator
from fsmatch.data.splits import split_hash
from fsmatch.data.track_generator import TrackGenerator
from fsmatch.features.edge_features import compute_edge_features
from fsmatch.features.node_features import compute_node_features
from fsmatch.graph.builder import ConstellationBuilder
from fsmatch.models.ablation_variants import build_model
from fsmatch.sampling.shared_field import SharedField
from fsmatch.training.checkpoints import save_checkpoint
from fsmatch.training.trainer import Trainer
from fsmatch.utils.io import save_scene


DEFAULT_CONFIGS = (
    "configs/data/default.yaml",
    "configs/graph/knn.yaml",
    "configs/sampling/default.yaml",
    "configs/features/default.yaml",
    "configs/model/siamese_gine.yaml",
    "configs/train/default.yaml",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append", default=None)
    parser.add_argument(
        "--num-scenes",
        type=int,
        default=None,
        help="Number of independently generated tracks. Defaults to track.num_tracks.",
    )
    parser.add_argument("--output", default="runs/model.pt")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--save-scenes",
        action="store_true",
        help="Also save generated scene archives under data/train_scenes/.",
    )
    return parser


def _graph_to_tensors(graph: Any, cfg: Any) -> dict[str, torch.Tensor]:
    """Build the same enriched input tensors for training that inference uses."""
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

    # The hierarchical pool uses these edge embeddings as its path readout.
    primary_edge_ids = np.flatnonzero(
        (edge_types == "path") | (edge_types == "both")
    ).astype(np.int64)

    if node_features.shape[1] != 20:
        raise ValueError(
            f"Current encoder expects 20 node features; got {node_features.shape[1]}"
        )
    if edge_features.shape[1] != 10:
        raise ValueError(
            f"Current encoder expects 10 edge features; got {edge_features.shape[1]}"
        )
    if not np.all(np.isfinite(node_features)) or not np.all(np.isfinite(edge_features)):
        raise ValueError("Graph features contain non-finite values")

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
    """Batch variable-sized graphs, preserving their per-graph node assignments."""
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
        if edge_index.shape[1] != edge_attr.shape[0]:
            raise ValueError("edge_index and edge_attr edge counts differ")

        batched["x"].append(x)
        batched["edge_attr"].append(edge_attr)
        batched["edge_index"].append(edge_index + node_offset)
        batched["pos"].append(graph["pos"])
        batched["kind"].append(graph["kind"])
        batched["cone_type"].append(graph["cone_type"])
        batched["edge_type"].append(graph["edge_type"])
        batched["batch"].append(
            torch.full((len(x),), graph_id, dtype=torch.long)
        )
        batched["primary_edge_ids"].append(graph["primary_edge_ids"] + edge_offset)

        node_offset += len(x)
        edge_offset += edge_index.shape[1]

    result = {
        "x": torch.cat(batched["x"], dim=0),
        "edge_attr": torch.cat(batched["edge_attr"], dim=0),
        "edge_index": torch.cat(batched["edge_index"], dim=1),
        "pos": torch.cat(batched["pos"], dim=0),
        "kind": torch.cat(batched["kind"], dim=0),
        "cone_type": torch.cat(batched["cone_type"], dim=0),
        "edge_type": torch.cat(batched["edge_type"], dim=0),
        "batch": torch.cat(batched["batch"], dim=0),
        "primary_edge_ids": torch.cat(batched["primary_edge_ids"], dim=0),
    }
    return result


def _make_noise_view(frame: Any, cfg: Any, seed: int) -> Any:
    """Create an independent sensor-noise view without changing pose labels."""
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


def _make_scene_item(
    cfg: Any,
    scene_id: int,
    seed: int,
    *,
    save_scenes: bool,
) -> dict[str, Any]:
    """Generate one scene and its six graphs from a single frozen field."""
    rng = np.random.default_rng(seed)
    track = TrackGenerator(cfg.track, rng).generate()
    track.metadata = {
        **(track.metadata or {}),
        "track_id": int(scene_id),
        "segment_id": int(scene_id),
    }

    sample = HypothesisGenerator(cfg, rng).generate(
        track,
        (0.0, 0.0, 0.0),
    )

    if save_scenes:
        save_scene(
            Path("data/train_scenes") / f"scene_{scene_id:06d}.npz",
            {
                "reference": {
                    "xy": sample.reference.xy,
                    "cone_type": sample.reference.cone_type,
                    "ids": sample.reference.ids,
                },
                "hypotheses": [
                    {
                        "xy": frame.xy,
                        "cone_type": frame.cone_type,
                        "ids": frame.ids,
                    }
                    for frame in sample.hypotheses
                ],
                "meta": sample.meta,
            },
        )

    # Create one frozen point/mark process for this scene. Every graph,
    # including the noise-consistency view, is constructed from this field.
    sampling_seed = int(cfg.sampling.seed or seed)
    field_rng = np.random.default_rng(sampling_seed + scene_id)
    field = SharedField.create(
        (-20.0, 20.0, -20.0, 20.0),
        base_rate=0.08,
        rng=field_rng,
    )
    builder = ConstellationBuilder(cfg, field)

    reference_graph = builder.build(sample.reference)
    hypothesis_graphs = [
        builder.build(frame)
        for frame in sample.hypotheses
    ]
    noise_frame = _make_noise_view(
        sample.reference,
        cfg,
        seed + 9_000_001,
    )
    noise_graph = builder.build(noise_frame)

    # Keep one complete same-scene ranking unit together. Pose error metadata
    # is only carried to the loss/metrics and is never placed in graph inputs.
    meta = {
        "scene_id": int(scene_id),
        "track_id": int(scene_id),
        "error_scalars": list(sample.meta["error_scalars"]),
    }
    return {
        "reference": _graph_to_tensors(reference_graph, cfg),
        "hypotheses": [
            _graph_to_tensors(graph, cfg)
            for graph in hypothesis_graphs
        ],
        "noise_reference": _graph_to_tensors(noise_graph, cfg),
        "meta": meta,
    }


def _collate_scene_items(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not items:
        raise ValueError("Cannot collate an empty scene batch")
    hypothesis_count = len(items[0]["hypotheses"])
    if hypothesis_count != 5 or any(
        len(item["hypotheses"]) != hypothesis_count for item in items
    ):
        raise ValueError("Each training scene must contain exactly five hypotheses")

    return {
        "reference": _batch_graphs([item["reference"] for item in items]),
        "hypotheses": [
            _batch_graphs([item["hypotheses"][index] for item in items])
            for index in range(hypothesis_count)
        ],
        "noise_reference": _batch_graphs(
            [item["noise_reference"] for item in items]
        ),
        "meta": [item["meta"] for item in items],
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(tuple(args.config or DEFAULT_CONFIGS))

    count = args.num_scenes if args.num_scenes is not None else cfg.track.num_tracks
    if count < 2:
        raise ValueError("Training requires at least two scenes for train/validation")
    if not 0.0 < args.val_fraction < 1.0:
        raise ValueError("--val-fraction must be between 0 and 1")

    seed = int(cfg.train.seed if args.seed is None else args.seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # The current Trainer reads loss settings from cfg.loss. The project YAML
    # stores these values in cfg.train, so copy configured values across.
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
        if hasattr(cfg.train, name):
            setattr(cfg.loss, name, getattr(cfg.train, name))

    items = [
        _make_scene_item(
            cfg,
            scene_id=scene_id,
            seed=seed + scene_id,
            save_scenes=args.save_scenes,
        )
        for scene_id in range(count)
    ]

    # Split whole independently generated tracks; do not split hypotheses from
    # one scene across train and validation.
    permutation = np.random.default_rng(seed).permutation(count).tolist()
    val_count = min(count - 1, max(1, int(round(count * args.val_fraction))))
    val_ids = permutation[:val_count]
    train_ids = permutation[val_count:]
    split = {
        "train": [int(index) for index in train_ids],
        "val": [int(index) for index in val_ids],
        "test": [],
    }
    if set(split["train"]) & set(split["val"]):
        raise RuntimeError("Train and validation track IDs overlap")

    batch_size = max(1, int(cfg.train.batch_size))

    def batches(indices: Sequence[int], *, shuffle: bool) -> list[dict[str, Any]]:
        ordered = list(indices)
        if shuffle:
            ordered = np.random.default_rng(seed + 1).permutation(ordered).tolist()
        return [
            _collate_scene_items(
                [items[index] for index in ordered[start : start + batch_size]]
            )
            for start in range(0, len(ordered), batch_size)
        ]

    loaders = {
        "train": batches(train_ids, shuffle=True),
        "val": batches(val_ids, shuffle=False),
    }

    model = build_model(cfg)
    trainer = Trainer(
        model,
        loaders,
        cfg,
        device=args.device,
    )
    history = trainer.fit()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path = save_checkpoint(
        output,
        model=trainer.model,
        cfg=cfg,
        split=split,
        split_hash_value=split_hash(split),
        seed=seed,
    )

    history_path = checkpoint_path.with_suffix(".history.json")
    history_path.write_text(
        json.dumps(history, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )

    print(f"Checkpoint: {checkpoint_path.resolve()}")
    print(f"Training history: {history_path.resolve()}")
    print(f"Train scenes: {len(train_ids)}; validation scenes: {len(val_ids)}")
    print(f"Best validation Spearman: {trainer.best_spearman:.6f}")
    print(f"Config: {config_hash(cfg)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())