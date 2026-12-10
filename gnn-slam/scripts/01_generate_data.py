"""Generate synthetic Formula Student scenes and five controlled hypotheses."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np

from fsmatch.config import config_hash, load_config
from fsmatch.data.hypothesis import HypothesisGenerator
from fsmatch.data.track_generator import TrackGenerator
from fsmatch.utils.io import save_scene


DEFAULT_CONFIGS = (
    "configs/data/default.yaml",
    "configs/graph/knn.yaml",
    "configs/sampling/default.yaml",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append", default=None)
    parser.add_argument("--out-dir", default="data/scenes")
    parser.add_argument("--num_scenes", type=int, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(tuple(args.config or DEFAULT_CONFIGS))
    count = args.num_scenes if args.num_scenes is not None else cfg.track.num_tracks
    if count < 1:
        raise ValueError("--num_scenes must be positive")

    out_dir = Path(args.out_dir)
    for scene_id in range(count):
        rng = np.random.default_rng(cfg.track.seed + scene_id)
        track = TrackGenerator(cfg.track, rng).generate()
        track.metadata = {"track_id": scene_id}
        pose = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        del pose
        sample = HypothesisGenerator(cfg, rng).generate(track, (0.0, 0.0, 0.0))
        scene = {
            "reference": {
                "xy": sample.reference.xy,
                "cone_type": sample.reference.cone_type,
                "ids": sample.reference.ids,
            },
            "hypotheses": [
                {"xy": frame.xy, "cone_type": frame.cone_type, "ids": frame.ids}
                for frame in sample.hypotheses
            ],
            "meta": sample.meta,
        }
        path = save_scene(out_dir / f"scene_{scene_id:06d}.npz", scene)
        if scene_id == 0:
            print(f"First scene: {path.resolve()}")
    print(f"Generated: {count} scenes")
    print(f"Output: {out_dir.resolve()}")
    print(f"Config: {config_hash(cfg)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())