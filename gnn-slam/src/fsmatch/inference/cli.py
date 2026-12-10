"""Command-line interface for ranking five frame hypotheses."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from fsmatch.data.perception import Frame
from fsmatch.inference.ranker import HypothesisRanker
from fsmatch.utils.io import load_scene


def _first_value(
    data: Mapping[str, Any],
    names: Sequence[str],
    default: Any = None,
) -> Any:
    for name in names:
        if name in data:
            return data[name]
    return default


def load_frame(path: str | Path) -> Frame:
    """Load a vehicle-local Frame from a flat or scene NPZ archive."""

    input_path = Path(path)
    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    data = load_scene(input_path)
    xy = _first_value(
        data,
        ("xy", "positions", "pos", "x", "frame.xy", "frame.positions"),
    )
    if xy is None:
        raise ValueError(
            f"{input_path} must contain xy, positions, pos, or x"
        )

    cone_type = _first_value(
        data,
        (
            "cone_type",
            "classes",
            "types",
            "cone_types",
            "class",
            "frame.cone_type",
            "frame.classes",
        ),
        np.full(len(np.asarray(xy).reshape(-1, 2)), -1, dtype=np.int64),
    )
    ids = _first_value(
        data,
        ("ids", "cone_ids", "id", "frame.ids", "frame.cone_ids"),
        np.arange(len(np.asarray(xy).reshape(-1, 2)), dtype=np.int64),
    )
    return Frame(
        xy=np.asarray(xy, dtype=np.float64),
        cone_type=np.asarray(cone_type, dtype=np.int64),
        ids=np.asarray(ids, dtype=np.int64),
    )


def _without_probability(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _without_probability(item)
            for key, item in value.items()
            if str(key).lower() != "probability"
        }
    if isinstance(value, list):
        return [_without_probability(item) for item in value]
    if isinstance(value, tuple):
        return [_without_probability(item) for item in value]
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Rank one reference frame against five hypotheses.",
    )
    parser.add_argument("--ckpt", required=True, help="Training checkpoint path")
    parser.add_argument("--reference", required=True, help="Reference frame NPZ")
    parser.add_argument(
        "--hypotheses",
        nargs=5,
        required=True,
        metavar="HYPOTHESIS",
        help="Exactly five hypothesis frame NPZ paths",
    )
    parser.add_argument("--out", required=True, help="Output ranking JSON path")
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=1,
        help="Number of shared-field sampling seeds",
    )
    parser.add_argument(
        "--relative",
        choices=("minmax", "softmax"),
        default="minmax",
        help="Uncalibrated relative-score transformation",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.n_seeds < 1:
        raise ValueError("--n-seeds must be positive")

    ranker = HypothesisRanker.load(args.ckpt)
    reference = load_frame(args.reference)
    hypotheses = [load_frame(path) for path in args.hypotheses]
    result = ranker.rank(
        reference,
        hypotheses,
        n_seeds=args.n_seeds,
        relative=args.relative,
    )

    payload = (
        result.to_dict()
        if hasattr(result, "to_dict")
        else dict(result)
    )
    payload = _without_probability(payload)
    if isinstance(payload, dict) and "probability" in payload:
        raise RuntimeError("ranking JSON must not contain a probability field")

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["load_frame", "build_parser", "main"]