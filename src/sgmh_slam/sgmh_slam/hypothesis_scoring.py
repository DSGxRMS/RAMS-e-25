"""Backend-neutral scoring contract for persistent pose hypotheses.

The contract intentionally reports *similarity evidence*, not probabilities.  The
current adapter calls ICP; a learned backend can replace it without importing or
changing ESEKF, map, consensus, or hypothesis-management code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence
import math
import numpy as np


@dataclass(frozen=True)
class ReferenceConstellation:
    points: np.ndarray
    timestamp: float
    frame_id: int
    colours: np.ndarray | None = None


@dataclass(frozen=True)
class CandidateConstellation:
    hypothesis_id: int
    pose: np.ndarray
    timestamp: float
    frame_id: int
    points: np.ndarray | None = None


@dataclass(frozen=True)
class ScoringRequest:
    reference: ReferenceConstellation
    candidates: Sequence[CandidateConstellation]
    frame_info: dict[str, Any] = field(default_factory=dict)


@dataclass
class MatchingQuality:
    accepted: bool
    matches: int
    fitness: float
    rmse: float
    iterations: int
    converged: bool


@dataclass
class HypothesisScore:
    hypothesis_id: int
    similarity: float
    quality: MatchingQuality
    backend_data: Any = None


@dataclass
class ScoringResult:
    scores: list[HypothesisScore]
    ranked_hypotheses: list[int]
    ambiguous: bool
    ambiguity_margin: float
    backend: str


class HypothesisScoringBackend(Protocol):
    def score(self, request: ScoringRequest) -> ScoringResult: ...


class IcpScoringBackend:
    """Adapter for existing ICP / figure-ICP matching.

    ``matcher`` receives the complete request and exactly one candidate and returns
    ``(icp_result, seed_cost)``.  Keeping target construction in the caller lets
    the current constellation-route option remain unchanged while presenting a
    stable scoring API to later GNN work.
    """
    name = "icp"

    def __init__(self, matcher: Callable[[ScoringRequest, CandidateConstellation], tuple[Any, float]],
                 min_fitness: float, max_rmse: float, ambiguity_margin: float = 0.05):
        self._matcher = matcher
        self.min_fitness = float(min_fitness)
        self.max_rmse = float(max_rmse)
        self._ambiguity_margin = float(ambiguity_margin)

    def score(self, request: ScoringRequest) -> ScoringResult:
        scores: list[HypothesisScore] = []
        for candidate in request.candidates:
            result, seed_cost = self._matcher(request, candidate)
            accepted = bool(result.ok and result.fitness >= self.min_fitness and result.rmse <= self.max_rmse)
            # Cost is converted only to a bounded relative similarity for ranking/UI.
            # It is explicitly not a posterior probability or a filter likelihood.
            similarity = 0.0 if not accepted or not math.isfinite(result.cost) else 1.0 / (1.0 + max(0.0, float(result.cost)))
            quality = MatchingQuality(accepted, int(result.matches), float(result.fitness), float(result.rmse),
                                      int(result.iterations), bool(result.converged))
            scores.append(HypothesisScore(candidate.hypothesis_id, similarity, quality,
                                          backend_data={"icp": result, "seed_cost": float(seed_cost)}))
        ranked = [s.hypothesis_id for s in sorted(scores, key=lambda s: s.similarity, reverse=True)]
        finite = sorted((s.similarity for s in scores if s.quality.accepted), reverse=True)
        margin = finite[0] - finite[1] if len(finite) > 1 else math.inf
        return ScoringResult(scores, ranked, len(finite) > 1 and margin < self._ambiguity_margin,
                             float(margin), self.name)
