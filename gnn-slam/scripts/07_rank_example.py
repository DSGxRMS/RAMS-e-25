"""Rank example hypotheses with a trained Siamese ranker."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from fsmatch.config import config_hash, load_config
from fsmatch.data.hypothesis import HypothesisGenerator
from fsmatch.data.track_generator import TrackGenerator
from fsmatch.inference.ranker import HypothesisRanker


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", default="runs/model.pt")
    parser.add_argument("--config", action="append", default=None)
    parser.add_argument("--output", default="reports/ranking.json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(tuple(args.config or (
        "configs/data/default.yaml",
        "configs/graph/knn.yaml",
        "configs/sampling/default.yaml",
        "configs/features/default.yaml",
        "configs/model/siamese_gine.yaml",
    )))
    rng = np.random.default_rng(cfg.track.seed)
    track = TrackGenerator(cfg.track, rng).generate()
    sample = HypothesisGenerator(cfg, rng).generate(track, (0.0, 0.0, 0.0))

    ranker = HypothesisRanker.load(args.ckpt)
    result = ranker.rank(sample.reference, sample.hypotheses)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    print(f"Output: {output.resolve()}")
    print(f"Config: {config_hash(cfg)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())