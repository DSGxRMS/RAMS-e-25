"""Evaluate a trained constellation ranker on independent synthetic scenes.

This evaluates model-generated hypothesis scores; it does not use pose-error
labels to choose or alter those scores. Pose errors are used only afterward
for ranking metrics.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:
    import torch
except (ImportError, OSError, RuntimeError, SyntaxError) as exc:
    raise ImportError(
        "Evaluation requires PyTorch. Install the project with "
        '`python -m pip install -e ".[train,test]"`.'
    ) from exc

from fsmatch.data.perception import PerceptionSimulator
from fsmatch.data.hypothesis import HypothesisGenerator
from fsmatch.data.track_generator import TrackGenerator
from fsmatch.evaluation.metrics import (
    mean_rank,
    oracle_gap,
    selected_translation_error,
    selected_yaw_error,
    spearman_per_scene,
    top_k_accuracy,
)
from fsmatch.graph.builder import ConstellationBuilder
from fsmatch.inference.ranker import HypothesisRanker


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ckpt",
        required=True,
        help="Path to a valid training checkpoint containing model and config.",
    )
    parser.add_argument(
        "--num-scenes",
        type=int,
        default=100,
        help="Number of independently generated test tracks/scenes.",
    )
    parser.add_argument(
        "--sampling-seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44],
        help="Independent shared-field seeds used to test sampling sensitivity.",
    )
    parser.add_argument(
        "--seed-offset",
        type=int,
        default=100_000,
        help="Offset from the configured track seed for test-track generation.",
    )
    parser.add_argument(
        "--ambiguity-margin",
        type=float,
        default=0.05,
        help=(
            "Raw top-score gap at or below which a scene is marked ambiguous. "
            "This is a heuristic threshold, not a calibrated probability."
        ),
    )
    parser.add_argument(
        "--output",
        default="reports/evaluation.json",
        help="JSON report output path.",
    )
    return parser


def _pose_error_array(samples: Sequence[Any]) -> np.ndarray:
    """Extract (dx, dy, dyaw) targets for metrics only."""
    rows = []
    for sample in samples:
        errors = sample.meta.get("pose_errors")
        if errors is None or len(errors) != 5:
            raise ValueError("Each test scene must contain five pose_errors")
        rows.append(
            [
                [
                    float(error["dx"] if isinstance(error, dict) else error.dx),
                    float(error["dy"] if isinstance(error, dict) else error.dy),
                    float(error["dyaw"] if isinstance(error, dict) else error.dyaw),
                ]
                for error in errors
            ]
        )
    return np.asarray(rows, dtype=np.float64)

def _pose_error_scalar_array(samples: Sequence[Any]) -> np.ndarray:
    """Extract configured pose-error scalars from generated samples."""
    rows = []

    for sample in samples:
        scalars = sample.meta.get("error_scalars")

        if scalars is None:
            raise ValueError(
                "Each test scene must contain meta['error_scalars']"
            )

        scalars = np.asarray(scalars, dtype=np.float64)

        if scalars.shape != (5,):
            raise ValueError(
                f"Expected five error scalars, got shape {scalars.shape}"
            )

        if not np.all(np.isfinite(scalars)):
            raise ValueError("Pose-error scalars must all be finite")

        rows.append(scalars)

    return np.asarray(rows, dtype=np.float64)

def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def _cosine_distance(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Pairwise corresponding-row cosine distance for L2-normalized embeddings."""
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    denom = np.linalg.norm(left, axis=-1) * np.linalg.norm(right, axis=-1)
    similarity = np.sum(left * right, axis=-1) / np.maximum(denom, 1e-12)
    return 1.0 - np.clip(similarity, -1.0, 1.0)


def _effective_rank(embeddings: np.ndarray) -> float:
    """Entropy effective rank of a centered embedding matrix."""
    matrix = np.asarray(embeddings, dtype=np.float64)
    if matrix.ndim != 2 or len(matrix) < 2:
        return 0.0
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    singular_values = np.linalg.svd(centered, compute_uv=False)
    energy = singular_values**2
    total = float(energy.sum())
    if total <= 1e-12:
        return 0.0
    probabilities = energy / total
    entropy = -float(np.sum(probabilities * np.log(probabilities + 1e-12)))
    return float(np.exp(entropy))


def _summary(values: Sequence[float]) -> dict[str, float | None]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if not len(array):
        return {"mean": None, "std": None}
    return {
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
    }


def _evaluate_scene_seed(
    ranker: HypothesisRanker,
    sample: Any,
    noise_frame: Any,
    sampling_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Score one scene with a single frozen field shared by all its graphs.

    The ranker's graph preparation and shared-field factory are used so that
    evaluation follows the same feature and sampling path as inference.
    """
    if not hasattr(ranker, "_shared_field") or not hasattr(ranker, "_prepare_graph"):
        raise RuntimeError(
            "This evaluator expects the current HypothesisRanker interface "
            "(_shared_field and _prepare_graph)."
        )

    graph_start = time.perf_counter()
    field = ranker._shared_field(sampling_seed)
    builder = ConstellationBuilder(ranker.cfg, field)

    reference_graph = builder.build(sample.reference)
    hypothesis_graphs = [builder.build(frame) for frame in sample.hypotheses]
    graph_seconds = time.perf_counter() - graph_start

    # Build the independent sensor-noise view with the exact same frozen field.
    noise_graph_start = time.perf_counter()
    noise_graph = builder.build(noise_frame)
    noise_graph_seconds = time.perf_counter() - noise_graph_start

    feature_start = time.perf_counter()
    reference_input = ranker._prepare_graph(reference_graph)
    hypothesis_inputs = [ranker._prepare_graph(graph) for graph in hypothesis_graphs]
    noise_input = ranker._prepare_graph(noise_graph)
    feature_seconds = time.perf_counter() - feature_start

    ranker.model.eval()
    inference_start = time.perf_counter()
    with torch.no_grad():
        score_tensor = ranker.model(reference_input, hypothesis_inputs)
    inference_seconds = time.perf_counter() - inference_start

    scores = _to_numpy(score_tensor).reshape(-1)
    if scores.shape != (5,) or not np.all(np.isfinite(scores)):
        raise ValueError(f"Expected five finite hypothesis scores, got {scores!r}")

    z_ref = _to_numpy(ranker.model.z_ref).reshape(1, -1)[0]
    z_hyp = _to_numpy(ranker.model.z_hyp).reshape(5, -1)

    with torch.no_grad():
        z_noise = _to_numpy(ranker.model.encode(noise_input)).reshape(1, -1)[0]

    timings = {
        "graph_generation_ms": graph_seconds * 1000.0,
        "noise_graph_generation_ms": noise_graph_seconds * 1000.0,
        "feature_preparation_ms": feature_seconds * 1000.0,
        "gnn_inference_ms": inference_seconds * 1000.0,
        "end_to_end_ms": (
            graph_seconds + noise_graph_seconds + feature_seconds + inference_seconds
        )
        * 1000.0,
    }
    return scores, z_ref, z_hyp, {**timings, "_noise_embedding": z_noise}


def _metric_set(
    scores: np.ndarray,
    errors: np.ndarray,
    scalar_errors: np.ndarray,
) -> dict[str, float]:

    correlations = spearman_per_scene(scores, scalar_errors)

    return {
        "top1_accuracy": top_k_accuracy(
            scores, pose_errors=scalar_errors, k=1
        ),
        "top2_accuracy": top_k_accuracy(
            scores, pose_errors=scalar_errors, k=2
        ),
        "mean_rank": mean_rank(
            scores, pose_errors=scalar_errors
        ),
        "spearman": float(np.mean(correlations)),
        "selected_translation_error_m": selected_translation_error(
            scores, errors
        ),
        "selected_yaw_error_rad": selected_yaw_error(
            scores, errors
        ),
        "oracle_gap": oracle_gap(scores, scalar_errors),
    }

def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.num_scenes < 1:
        raise ValueError("--num-scenes must be positive")
    if not args.sampling_seeds:
        raise ValueError("At least one --sampling-seeds value is required")
    if args.ambiguity_margin < 0:
        raise ValueError("--ambiguity-margin must be non-negative")

    # The checkpoint's saved config is authoritative for model and feature setup.
    ranker = HypothesisRanker.load(args.ckpt)
    cfg = ranker.cfg
    if torch.cuda.is_available():
        ranker.model = ranker.model.to(torch.device("cuda"))

    samples: list[Any] = []
    noise_frames: list[Any] = []

    for scene_id in range(args.num_scenes):
        scene_seed = int(cfg.track.seed + args.seed_offset + scene_id)
        rng = np.random.default_rng(scene_seed)
        track = TrackGenerator(cfg.track, rng).generate()
        if getattr(track, "metadata", None) is None:
            track.metadata = {}
        track.metadata.update({"track_id": f"test_{scene_id:06d}"})

        sample = HypothesisGenerator(cfg, rng).generate(track, (0.0, 0.0, 0.0))
        samples.append(sample)

        # Independent sensor draw of the same underlying true-pose scene.
        noise_rng = np.random.default_rng(scene_seed + 9_000_001)
        noise_frame = PerceptionSimulator(cfg.perception, noise_rng).observe(
            track, (0.0, 0.0, 0.0)
        )
        noise_frames.append(noise_frame)

    pose_errors = _pose_error_array(samples)
    scalar_errors = _pose_error_scalar_array(samples)

    scene_count = len(samples)
    seed_count = len(args.sampling_seeds)

    score_cube = np.empty((scene_count, seed_count, 5), dtype=np.float64)
    reference_embeddings = None
    hypothesis_embeddings = None
    noise_embeddings = None
    timing_values: dict[str, list[float]] = {
        "graph_generation_ms": [],
        "noise_graph_generation_ms": [],
        "feature_preparation_ms": [],
        "gnn_inference_ms": [],
        "end_to_end_ms": [],
    }

    for scene_index, (sample, noise_frame) in enumerate(zip(samples, noise_frames)):
        for seed_index, sampling_seed in enumerate(args.sampling_seeds):
            scores, z_ref, z_hyp, timings = _evaluate_scene_seed(
                ranker, sample, noise_frame, int(sampling_seed)
            )
            score_cube[scene_index, seed_index] = scores

            if reference_embeddings is None:
                embedding_dim = len(z_ref)
                reference_embeddings = np.empty(
                    (scene_count, seed_count, embedding_dim), dtype=np.float64
                )
                hypothesis_embeddings = np.empty(
                    (scene_count, seed_count, 5, embedding_dim), dtype=np.float64
                )
                noise_embeddings = np.empty(
                    (scene_count, seed_count, embedding_dim), dtype=np.float64
                )

            reference_embeddings[scene_index, seed_index] = z_ref
            hypothesis_embeddings[scene_index, seed_index] = z_hyp
            noise_embeddings[scene_index, seed_index] = timings.pop("_noise_embedding")
            for name in timing_values:
                timing_values[name].append(float(timings[name]))

    mean_scores = score_cube.mean(axis=1)
    seed_metrics = [
        {
            "sampling_seed": int(seed),
            **_metric_set(
                score_cube[:, index, :],
                pose_errors,
                scalar_errors,
            ),
        }
        for index, seed in enumerate(args.sampling_seeds)
    ]

    metrics = _metric_set(mean_scores, pose_errors, scalar_errors,)
    metrics["per_sampling_seed"] = seed_metrics

    within_scene_distances = _cosine_distance(
        np.broadcast_to(reference_embeddings[:, :, None, :], hypothesis_embeddings.shape),
        hypothesis_embeddings,
    )
    sensor_noise_distances = _cosine_distance(
        reference_embeddings.reshape(-1, reference_embeddings.shape[-1]),
        noise_embeddings.reshape(-1, noise_embeddings.shape[-1]),
    )

    # Compare one averaged reference embedding per independent test scene.
    scene_embeddings = reference_embeddings.mean(axis=1)
    between_scene_distances: list[float] = []
    if scene_count > 1:
        for left in range(scene_count):
            right = np.arange(left + 1, scene_count)
            left_rows = np.broadcast_to(scene_embeddings[left], (len(right), scene_embeddings.shape[1]))
            between_scene_distances.extend(
                _cosine_distance(left_rows, scene_embeddings[right]).tolist()
            )

    ranks = np.argsort(-mean_scores, axis=1, kind="stable")
    scene_results = []
    for scene_index, order in enumerate(ranks):
        scores = mean_scores[scene_index]
        sorted_scores = scores[order]
        top_gap = float(sorted_scores[0] - sorted_scores[1])
        score_range = float(np.max(scores) - np.min(scores))
        relative_margin = top_gap / score_range if score_range > 1e-12 else 0.0
        records = []
        for rank_position, hypothesis_index in enumerate(order, start=1):
            error = pose_errors[scene_index, hypothesis_index]
            records.append(
                {
                    "hypothesis_id": int(hypothesis_index),
                    "score": float(scores[hypothesis_index]),
                    "rank": rank_position,
                    "pose_error": {
                        "dx_m": float(error[0]),
                        "dy_m": float(error[1]),
                        "dyaw_rad": float(error[2]),
                    },
                }
            )
        scene_results.append(
            {
                "scene_id": f"test_{scene_index:06d}",
                "ranked_hypotheses": records,
                "top_two_score_margin": top_gap,
                "relative_margin": relative_margin,
                "ambiguous": bool(top_gap <= args.ambiguity_margin),
                # No-good-match cannot be estimated without calibrated scores
                # or a validated rejection threshold.
                "no_good_match": None,
            }
        )

    report = {
        "checkpoint": str(Path(args.ckpt).resolve()),
        "num_scenes": scene_count,
        "sampling_seeds": [int(seed) for seed in args.sampling_seeds],
        "metrics_on_sampling_seed_averaged_scores": metrics,
        "embedding_diagnostics": {
            "within_scene_reference_candidate_cosine_distance_mean": float(
                np.mean(within_scene_distances)
            ),
            "between_scene_reference_cosine_distance_mean": (
                float(np.mean(between_scene_distances))
                if between_scene_distances
                else None
            ),
            "sensor_noise_reference_cosine_distance_mean": float(
                np.mean(sensor_noise_distances)
            ),
            "effective_embedding_rank": _effective_rank(
                reference_embeddings.reshape(-1, reference_embeddings.shape[-1])
            ),
        },
        "latency_ms": {
            name: {
                "mean": float(np.mean(values)),
                "p50": float(np.percentile(values, 50)),
                "p95": float(np.percentile(values, 95)),
            }
            for name, values in timing_values.items()
        },
        "score_semantics": (
            "Model ranking scores are relative and uncalibrated; they are not "
            "probabilities or direct predictions of trajectory error."
        ),
        "ambiguity_note": (
            "The ambiguity flag uses the configured raw score-gap heuristic. "
            "No-good-match is null because the scores have no calibrated "
            "absolute rejection threshold."
        ),
        "scenes": scene_results,
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    print(f"Evaluation report: {output.resolve()}")
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())