"""Build and cache constellation graphs from synthetic scene archives."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np

from fsmatch.config import config_hash, load_config
from fsmatch.data.perception import Frame
from fsmatch.graph.builder import ConstellationBuilder
from fsmatch.sampling.shared_field import SharedField
from fsmatch.utils.io import load_scene


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append", default=None)
    parser.add_argument("--in-dir", default="data/scenes")
    parser.add_argument("--out-dir", default="data/cache/graphs")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(tuple(args.config or (
        "configs/data/default.yaml",
        "configs/graph/knn.yaml",
        "configs/sampling/default.yaml",
        "configs/features/default.yaml",
    )))
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(in_dir.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No scene NPZ files found in {in_dir}")

    for scene_index, path in enumerate(paths):
        scene = load_scene(path)
        reference = scene["reference"]
        rng = np.random.default_rng(cfg.sampling.seed + scene_index)
        field = SharedField.create(
            (-20.0, 20.0, -20.0, 20.0),
            base_rate=0.08,
            rng=rng,
        )
        builder = ConstellationBuilder(cfg, field)
        ref_frame = Frame(reference["xy"], reference["cone_type"], reference["ids"])
        graph = builder.build(ref_frame)
        np.savez_compressed(
            out_dir / f"{path.stem}.npz",
            positions=graph.positions,
            kind=graph.kind,
            cone_type=graph.cone_type,
            edge_index=graph.edge_index,
            edge_attributes=graph.edge_attributes,
        )
    print(f"Built: {len(paths)} graphs")
    print(f"Output: {out_dir.resolve()}")
    print(f"Config: {config_hash(cfg)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())