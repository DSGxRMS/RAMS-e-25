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
    # Body frame of THIS candidate pose: the map landmarks the vehicle should see from here (audit S3).
    # The ICP path ignores these fields; learned and no-ICP backends compare them with the observation.
    predicted_points: np.ndarray | None = None
    predicted_colours: np.ndarray | None = None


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


# =====================================================================================================
#  No-ICP scoring (architect decision D1): candidates are compared with the observation at their FIXED
#  pose, with no registration. Costs use evaluate_pose's scale (sum over observations, each capped at
#  outlier_cost), so HypothesisManager's absolute quality q = 1 - cost/(n_obs*outlier_cost) still applies.
# =====================================================================================================

def _rot(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])


def predict_candidates(map_xy, map_colours, poses, timestamp, frame_id,
                       x_min=0.2, x_max=15.0, y_abs_max=8.0) -> list:
    """One CandidateConstellation per pose: map landmarks inside the sensor box, in that pose's body frame."""
    map_xy = np.asarray(map_xy, float).reshape(-1, 2)
    if map_colours is None:
        map_colours = np.full(len(map_xy), -1, dtype=np.int64)
    map_colours = np.asarray(map_colours, np.int64)
    out = []
    for i, p in enumerate(np.asarray(poses, float).reshape(-1, 3)):
        loc = (map_xy - p[:2]) @ _rot(float(p[2]))
        m = (loc[:, 0] > x_min) & (loc[:, 0] < x_max) & (np.abs(loc[:, 1]) < y_abs_max)
        out.append(CandidateConstellation(i, p.copy(), timestamp, frame_id, points=None,
                                          predicted_points=loc[m], predicted_colours=map_colours[m]))
    return out


class ColourNNScoringBackend:
    """Colour-aware nearest-neighbour cost of the observation against each candidate's predicted landmarks.
    sigma_eff = hypot(sigma, kernel_xy): without registration a good candidate is still about one hypothesis
    spacing off (frame_info['kernel_xy'] from HypothesisManager._sigmas), so the noise scale includes it (N0)."""
    name = "colour_nn"

    def __init__(self, sigma=0.12, outlier_cost=4.0, q_min=0.3, min_matches=4, ambiguity_margin=0.05, pred_recall_min=None):
        # pred_recall_min: None/negative = original gate (q >= q_min and >= min_matches). A value in [0, 1] = accept when there
        # are >= 2 matches and at least this fraction of the PREDICTED map cones is observed: this does not starve a sparse
        # map front, and it still detects a lost vehicle.
        self.pred_recall_min = None if pred_recall_min is None or pred_recall_min < 0 else float(pred_recall_min)
        self.sigma, self.oc = float(sigma), float(outlier_cost)
        self.q_min, self.min_matches = float(q_min), int(min_matches)
        self._ambiguity_margin = float(ambiguity_margin)

    def costs(self, request):
        from scipy.spatial import cKDTree
        obs = np.asarray(request.reference.points, float).reshape(-1, 2)
        if request.reference.colours is None:
            cls = np.full(len(obs), -1, dtype=np.int64)
        else:
            cls = np.asarray(request.reference.colours, np.int64)
        sig = math.hypot(self.sigma, float(request.frame_info.get("kernel_xy", 0.0)))
        out = []
        for cand in request.candidates:
            pxy = np.asarray(cand.predicted_points, float).reshape(-1, 2)
            pcl = np.asarray(cand.predicted_colours, np.int64)
            if len(pxy) == 0 or len(obs) == 0:
                out.append((len(obs) * self.oc, 0, 0.0))
                continue
            dp, _ = cKDTree(obs).query(pxy)
            recall = float(np.mean(dp <= 3.0 * sig))
            d = np.full(len(obs), np.inf)
            for g in np.unique(cls):
                om = cls == g
                pm = np.ones(len(pxy), bool) if g < 0 else ((pcl == g) | (pcl < 0))
                if pm.any():
                    d[om], _ = cKDTree(pxy[pm]).query(obs[om])
            out.append((float(np.minimum(d ** 2 / sig ** 2, self.oc).sum()), int((d <= 3.0 * sig).sum()), recall))
        return out, len(obs)

    def _result(self, request, costs, n_obs, similarities=None, accepted=None):
        scores = []
        for k, cand in enumerate(request.candidates):
            cost, matches, recall = costs[k]
            q = 1.0 - cost / (max(n_obs, 1) * self.oc)
            if accepted is not None:
                acc = bool(accepted[k])
            elif self.pred_recall_min is None:
                acc = bool(q >= self.q_min and matches >= self.min_matches)
            else:
                acc = bool(matches >= 2 and recall >= self.pred_recall_min)
            sim = float(np.clip(q, 0.0, 1.0)) if similarities is None else float(similarities[k])
            rank_cost = float(cost) if similarities is None else float(max(n_obs, 1) * self.oc * (1.0 - sim))
            quality = MatchingQuality(acc, int(matches), float(q), math.nan, 0, True)
            scores.append(HypothesisScore(cand.hypothesis_id, sim, quality, backend_data={"cost": rank_cost}))
        ranked = [s.hypothesis_id for s in sorted(scores, key=lambda s: s.similarity, reverse=True)]
        acc_sims = sorted((s.similarity for s in scores if s.quality.accepted), reverse=True)
        margin = acc_sims[0] - acc_sims[1] if len(acc_sims) > 1 else math.inf
        return ScoringResult(scores, ranked, len(acc_sims) > 1 and margin < self._ambiguity_margin,
                             float(margin), self.name)

    def score(self, request):
        costs, n = self.costs(request)
        return self._result(request, costs, n)


class GnnScoringBackend(ColourNNScoringBackend):
    """fsmatch HypothesisRanker ranks the candidates (relative, uncalibrated, min-max normalised per frame).
    Acceptance still comes from the colour-NN absolute check: the GNN has no calibrated reject signal.
    The ranker takes exactly 5 frames, so candidates are scored in blocks of 5 (padding discarded)."""
    name = "gnn"

    def __init__(self, ranker, **kw):
        super().__init__(**kw)
        self.ranker = ranker

    def score(self, request):
        from fsmatch.data.perception import Frame

        def mk(xy, c):
            xy = np.asarray(xy, float).reshape(-1, 2)
            return Frame(xy, np.asarray(c, np.int64), np.full(len(xy), -1, dtype=np.int64))

        obs = np.asarray(request.reference.points, float).reshape(-1, 2)
        if request.reference.colours is None:
            cls = np.full(len(obs), -1, dtype=np.int64)
        else:
            cls = np.asarray(request.reference.colours, np.int64)
        ref = mk(obs, cls)
        cands = list(request.candidates)
        raw = np.full(len(cands), np.nan)
        for b in range(0, len(cands), 5):
            idx = [min(b + j, len(cands) - 1) for j in range(5)]
            res = self.ranker.rank(ref, [mk(cands[i].predicted_points, cands[i].predicted_colours) for i in idx])
            by = {int(r.hypothesis_id): float(r.score) for r in res.records}
            for j, i in enumerate(idx):
                if b + j < len(cands):
                    raw[i] = by[j]
        span = float(np.nanmax(raw) - np.nanmin(raw)) if len(raw) else 0.0
        sims = (raw - np.nanmin(raw)) / span if span > 1e-9 else np.ones(len(raw))
        costs, n = self.costs(request)
        if self.pred_recall_min is None:
            accepted = [bool((1.0 - c / (max(n, 1) * self.oc)) >= self.q_min and m >= self.min_matches) for c, m, _ in costs]
        else:
            accepted = [bool(m >= 2 and r >= self.pred_recall_min) for _, m, r in costs]
        return self._result(request, costs, n, similarities=sims, accepted=accepted)
