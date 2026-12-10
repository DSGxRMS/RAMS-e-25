"""Input observations and metadata for one generated scene."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fsmatch.data.perception import Frame


@dataclass
class SceneSample:
    """A reference observation, candidate observations, and scene metadata."""

    reference: Frame
    hypotheses: list[Frame]
    meta: dict[str, Any]


__all__ = ["SceneSample"]
