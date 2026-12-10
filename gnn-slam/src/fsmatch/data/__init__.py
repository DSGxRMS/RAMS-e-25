"""Synthetic data, scene generation, and dataset utilities."""

from importlib import import_module

from fsmatch.data.perception import Frame
from fsmatch.data.scene_sample import SceneSample

__all__ = ["Frame", "HypothesisGenerator", "SceneSample"]


def __getattr__(name: str):
    """Load hypothesis generation only when callers explicitly request it."""

    if name == "HypothesisGenerator":
        return import_module("fsmatch.data.hypothesis").HypothesisGenerator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
