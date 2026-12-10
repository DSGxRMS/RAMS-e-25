"""Run pre-training controlled representation-sensitivity experiments."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import pandas as pd

from fsmatch.config import config_hash, load_config
from fsmatch.validation.controlled_experiments import (
    exp_identical,
    exp_longitudinal_sweep,
    exp_lateral_sweep,
    exp_yaw_sweep,
    exp_combined_sweep,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append", default=None)
    parser.add_argument("--out", default="reports/representation_validation.csv")
    parser.add_argument("--num_scenes", type=int, default=20)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(tuple(args.config or (
        "configs/data/default.yaml",
        "configs/graph/knn.yaml",
        "configs/sampling/default.yaml",
    )))
    frames = [
        exp_identical(cfg, num_scenes=args.num_scenes),
        exp_longitudinal_sweep(cfg, num_scenes=args.num_scenes),
        exp_lateral_sweep(cfg, num_scenes=args.num_scenes),
        exp_yaw_sweep(cfg, num_scenes=args.num_scenes),
        exp_combined_sweep(cfg, num_scenes=args.num_scenes),
    ]
    result = pd.concat(frames, ignore_index=True)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(f"Output: {output.resolve()}")
    print(f"Config: {config_hash(cfg)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())