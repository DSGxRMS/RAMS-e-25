"""Timing helpers for context blocks and callable benchmarks."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np


def _cuda_synchronize() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except (ImportError, OSError, RuntimeError, SyntaxError):
        pass


class Timer:
    """Measure wall-clock duration with ``elapsed`` available after exit."""

    def __init__(self) -> None:
        self.elapsed: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> "Timer":
        self.elapsed = 0.0
        _cuda_synchronize()
        self._start = time.perf_counter()
        return self

    @property
    def elapsed_s(self) -> float:
        return self.elapsed

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        _cuda_synchronize()
        self.elapsed = time.perf_counter() - self._start
        return False


def time_fn(
    fn: Callable[[], Any],
    n_warmup: int = 3,
    n_runs: int = 20,
) -> dict[str, float]:
    """Benchmark a callable and return median, p95, and p99 seconds."""

    if n_warmup < 0:
        raise ValueError("n_warmup must be non-negative")
    if n_runs < 1:
        raise ValueError("n_runs must be at least 1")

    for _ in range(n_warmup):
        fn()
        _cuda_synchronize()

    durations: list[float] = []
    for _ in range(n_runs):
        start = time.perf_counter()
        fn()
        _cuda_synchronize()
        durations.append(time.perf_counter() - start)

    values = np.asarray(durations, dtype=np.float64)
    return {
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
    }


__all__ = ["Timer", "time_fn"]