"""Deterministic seeding and purpose-separated NumPy random streams."""

from __future__ import annotations

import hashlib
import random
import warnings
from threading import Lock
from typing import Final

import numpy as np

_DEFAULT_SEED: Final = 0
_master_seed = _DEFAULT_SEED
_seed_lock = Lock()


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch, and set the master for child RNGs."""

    global _master_seed

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")

    normalized_seed = seed % (1 << 63)
    with _seed_lock:
        random.seed(normalized_seed)
        np.random.seed(normalized_seed % (1 << 32))
        _master_seed = normalized_seed

    try:
        import torch
    except (ImportError, OSError, RuntimeError, SyntaxError) as exc:
        torch = None
        warnings.warn(
            f"PyTorch seeding skipped because torch could not be imported: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )

    if torch is not None:
        try:
            torch.manual_seed(normalized_seed % (1 << 63))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(normalized_seed % (1 << 63))
        except (RuntimeError, OSError) as exc:
            warnings.warn(
                f"PyTorch seeding failed: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )


def make_rng(*keys: str | int) -> np.random.Generator:
    """Create a deterministic NumPy stream from the master seed and purpose keys."""

    with _seed_lock:
        master_seed = _master_seed

    digest = hashlib.sha256()
    digest.update(master_seed.to_bytes(8, "big", signed=False))
    for key in keys:
        if isinstance(key, bool) or not isinstance(key, (str, int)):
            raise TypeError("RNG keys must be strings or integers")
        if isinstance(key, int):
            payload = b"i:" + str(key).encode("ascii")
        else:
            payload = b"s:" + key.encode("utf-8")
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)

    stream_seed = int.from_bytes(digest.digest()[:8], "big", signed=False)
    return np.random.default_rng(stream_seed)


__all__ = ["seed_everything", "make_rng"]