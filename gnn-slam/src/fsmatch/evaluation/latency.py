"""Latency benchmarks for graph preparation, model inference, and ranking."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from fsmatch.data.hypothesis import Frame
from fsmatch.graph.builder import ConstellationBuilder


def _synchronize(device: str) -> None:
    if device.startswith("cuda"):
        try:
            import torch
        except (ImportError, OSError, RuntimeError, SyntaxError) as exc:
            raise ImportError("PyTorch is required for CUDA latency benchmarks") from exc
        torch.cuda.synchronize(device)


def _time_callable(
    function: Any,
    *,
    device: str,
    warmup: int,
    runs: int,
) -> dict[str, float]:
    for _ in range(warmup):
        function()
        _synchronize(device)

    durations = []
    for _ in range(runs):
        _synchronize(device)
        start = time.perf_counter()
        function()
        _synchronize(device)
        durations.append((time.perf_counter() - start) * 1000.0)

    values = np.asarray(durations, dtype=np.float64)
    return {
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
    }


def benchmark_latency(
    ranker: Any,
    reference_frame: Frame,
    hypothesis_frames: list[Frame],
    *,
    devices: tuple[str, ...] = ("cpu", "cuda"),
    warmup: int = 5,
    runs: int = 30,
) -> dict[str, Any]:
    """Benchmark one six-frame scene, reporting median/p95/p99 in milliseconds."""

    if not isinstance(reference_frame, Frame):
        raise TypeError("reference_frame must be a Frame")
    if not isinstance(hypothesis_frames, list) or len(hypothesis_frames) != 5:
        raise ValueError("hypothesis_frames must be a list of exactly five Frames")
    if not all(isinstance(frame, Frame) for frame in hypothesis_frames):
        raise TypeError("hypothesis_frames must contain Frame objects")
    if warmup < 0 or runs < 1:
        raise ValueError("warmup must be non-negative and runs must be positive")
    if not devices or any(device not in ("cpu", "cuda") for device in devices):
        raise ValueError("devices must contain 'cpu' and/or 'cuda'")

    try:
        import torch
    except (ImportError, OSError, RuntimeError, SyntaxError) as exc:
        raise ImportError("PyTorch is required for latency benchmarks") from exc

    model = ranker.model
    original_device = "cpu"
    parameters = getattr(model, "parameters", None)
    if callable(parameters):
        parameter = next(iter(parameters()), None)
        if parameter is not None:
            original_device = str(parameter.device)

    results: dict[str, Any] = {}
    try:
        for device in devices:
            if device == "cuda" and not torch.cuda.is_available():
                results[device] = {"available": False, "reason": "CUDA is unavailable"}
                continue

            model.to(device)
            results[device] = {"available": True}

            def generate_graphs() -> tuple[Any, list[Any]]:
                shared_field = ranker._shared_field()
                builder = ConstellationBuilder(ranker.cfg, shared_field)
                reference_graph = ranker._prepare_graph(
                    builder.build(reference_frame)
                )
                hypothesis_graphs = [
                    ranker._prepare_graph(builder.build(frame))
                    for frame in hypothesis_frames
                ]
                return reference_graph, hypothesis_graphs

            prepared_reference, prepared_hypotheses = generate_graphs()

            def infer() -> Any:
                return ranker._score(prepared_reference, prepared_hypotheses)

            results[device].update({
                "graph_generation": _time_callable(
                    generate_graphs,
                    device=device,
                    warmup=warmup,
                    runs=runs,
                ),
                "gnn_inference": _time_callable(
                    infer,
                    device=device,
                    warmup=warmup,
                    runs=runs,
                ),
                "end_to_end_ranking": _time_callable(
                    lambda: ranker.rank(reference_frame, hypothesis_frames),
                    device=device,
                    warmup=warmup,
                    runs=runs,
                ),
            })
    finally:
        model.to(original_device)

    return {
        "scene_count": 1,
        "warmup_runs": warmup,
        "measurement_runs": runs,
        "latency_unit": "milliseconds",
        "devices": results,
    }


__all__ = ["benchmark_latency"]