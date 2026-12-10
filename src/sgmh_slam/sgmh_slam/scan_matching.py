"""
scan_matching.py  —  data association + scan-to-map registration (no ROS dependency)

Differences from the old slam_core.icp_register_points:
  * Gauss-Newton directly on (x, y, theta) -> a proper 3x3 covariance falls out
    of the same Hessian (the ESEKF needs it; degenerate "corridor" directions get
    huge variance instead of a confident wrong answer).
  * Association is gated (shrinking gate), one-to-one, and ambiguity-tested.
  * Huber weighting instead of plain least squares.
  * Only physical landmarks are in the target (no interpolated route points).
   * LandmarkMap: tentative -> confirmed life-cycle.  Tentative landmarks are
     excluded from normal ICP and used only by the node's provisional fallback.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.spatial import cKDTree


def wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def rot(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])


def transform(points: np.ndarray, pose) -> np.ndarray:
    return np.asarray(points, dtype=float).reshape(-1, 2) @ rot(pose[2]).T + np.asarray(pose[:2])


@dataclass
class IcpResult:
    pose: np.ndarray
    ok: bool = False
    matches: int = 0
    fitness: float = 0.0
    rmse: float = math.inf
    cost: float = math.inf            # truncated-Gaussian cost, used for hypothesis weights
    iterations: int = 0
    converged: bool = False
    cov: np.ndarray = field(default_factory=lambda: np.diag([1e3, 1e3, 1e3]))
    obs_idx: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    tgt_idx: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    dist: np.ndarray = field(default_factory=lambda: np.empty(0))


def _associate(src, tgt, tree, pose, gate, ratio, one_to_one, source_colours=None, target_colours=None):
    world = transform(src, pose)
    k = 2 if len(tgt) >= 2 else 1
    dist, idx = tree.query(world, k=k, distance_upper_bound=gate)
    if k == 1:
        dist, idx = dist[:, None], idx[:, None]
    d1, i1 = dist[:, 0], idx[:, 0]
    valid = np.isfinite(d1)
    if source_colours is not None and target_colours is not None:
        sc = np.asarray(source_colours, dtype=np.int64).reshape(-1)
        tc = np.asarray(target_colours, dtype=np.int64).reshape(-1)
        # Unknown colour is deliberately permissive; known incompatible classes never associate.
        valid &= (sc < 0) | (tc[np.minimum(i1, len(tc) - 1)] < 0) | (sc == tc[np.minimum(i1, len(tc) - 1)])
    if k == 2 and ratio < 1.0:
        d2 = dist[:, 1]
        ambiguous = np.isfinite(d2) & (d1 > ratio * d2)
        valid &= ~ambiguous
    obs = np.flatnonzero(valid)
    if len(obs) == 0:
        return obs, np.empty(0, dtype=int), np.empty(0)
    tg, dd = i1[obs], d1[obs]
    if one_to_one:
        order = np.argsort(dd)
        obs, tg, dd = obs[order], tg[order], dd[order]
        _, first = np.unique(tg, return_index=True)
        first.sort()
        obs, tg, dd = obs[first], tg[first], dd[first]
    return obs, tg, dd


def _normal_equations(src, tgt, pose, obs, tg, huber):
    s = src[obs]
    m = tgt[tg]
    R = rot(pose[2])
    Rp = np.array([[-math.sin(pose[2]), -math.cos(pose[2])],
                   [math.cos(pose[2]), -math.sin(pose[2])]])
    res = s @ R.T + pose[:2] - m
    jth = s @ Rp.T
    d = np.linalg.norm(res, axis=1)
    w = np.where(d <= huber, 1.0, huber / np.maximum(d, 1e-9))
    H = np.zeros((3, 3))
    H[0, 0] = H[1, 1] = w.sum()
    H[0, 2] = H[2, 0] = float(w @ jth[:, 0])
    H[1, 2] = H[2, 1] = float(w @ jth[:, 1])
    H[2, 2] = float(w @ np.sum(jth * jth, axis=1))
    g = np.array([float(w @ res[:, 0]), float(w @ res[:, 1]), float(w @ np.sum(jth * res, axis=1))])
    return H, g, res


def gated_icp(
    source_local: np.ndarray,
    target_world: np.ndarray,
    init_pose,
    tree: Optional[cKDTree] = None,
    max_iterations: int = 15,
    gate_start: float = 1.25,
    gate_end: float = 0.6,
    gate_decay: float = 0.7,
    ratio: float = 0.8,
    huber: float = 0.3,
    sigma: float = 0.35,
    outlier_cost: float = 4.0,
    min_matches: int = 4,
    damping: float = 1e-3,
    tol: float = 1e-4,
    one_to_one: bool = True,
    source_colours=None,
    target_colours=None,
) -> IcpResult:
    src = np.asarray(source_local, dtype=float).reshape(-1, 2)
    tgt = np.asarray(target_world, dtype=float).reshape(-1, 2)
    pose = np.array([init_pose[0], init_pose[1], wrap_angle(init_pose[2])], dtype=float)
    result = IcpResult(pose=pose.copy())
    n = len(src)
    if n < min_matches or len(tgt) < min_matches:
        return result
    if tree is None:
        tree = cKDTree(tgt)

    gate = gate_start
    iterations = 0
    converged = False
    for it in range(1, max_iterations + 1):
        obs, tg, _ = _associate(src, tgt, tree, pose, gate, ratio, one_to_one, source_colours, target_colours)
        if len(obs) < min_matches:
            iterations = it
            break
        H, g, _ = _normal_equations(src, tgt, pose, obs, tg, huber)
        step = -np.linalg.solve(H + damping * np.eye(3), g)
        pose[:2] += step[:2]
        pose[2] = wrap_angle(pose[2] + step[2])
        iterations = it
        gate = max(gate_end, gate * gate_decay)
        if gate <= gate_end + 1e-12 and max(abs(step[0]), abs(step[1]), abs(step[2])) < tol:
            converged = True
            break

    # ---- final association / statistics at the converged pose ----------------
    obs, tg, dd = _associate(src, tgt, tree, pose, gate_end, ratio, one_to_one, source_colours, target_colours)
    matches = len(obs)
    result.pose = pose.copy()
    result.iterations = iterations
    result.converged = converged
    result.matches = matches
    result.fitness = matches / max(n, 1)
    if matches < min_matches:
        return result

    H, _, res = _normal_equations(src, tgt, pose, obs, tg, huber)
    r2 = np.sum(res * res, axis=1)
    rmse = float(math.sqrt(r2.mean()))
    cost = float(np.minimum(r2 / sigma ** 2, outlier_cost).sum() + (n - matches) * outlier_cost)
    # a-posteriori variance factor: grow the covariance if residuals exceed the nominal noise
    var_scale = max(1.0, rmse ** 2 / sigma ** 2)
    # unweighted information (Huber only protects the solve, not the uncertainty)
    Hu = _information(src[obs], pose)
    cov = sigma ** 2 * var_scale * np.linalg.inv(Hu + 1e-6 * np.eye(3))
    result.ok = True
    result.rmse = rmse
    result.cost = cost
    result.cov = 0.5 * (cov + cov.T)
    result.obs_idx, result.tgt_idx, result.dist = obs, tg, dd
    return result


def evaluate_pose(source_local, target_world, pose, tree, gate=1.0, sigma=0.12,
                  outlier_cost=4.0, ratio=0.8, one_to_one=True):
    """Truncated-Gaussian cost of the scan at a FIXED pose (no optimisation).
    This is what discriminates hypotheses: after ICP they all sit on the same minimum."""
    src = np.asarray(source_local, dtype=float).reshape(-1, 2)
    obs, _, dd = _associate(src, np.asarray(target_world, dtype=float).reshape(-1, 2), tree, pose, gate, ratio, one_to_one)
    cost = float(np.minimum(dd ** 2 / sigma ** 2, outlier_cost).sum() + (len(src) - len(obs)) * outlier_cost)
    return cost, int(len(obs))


def _information(s_matched: np.ndarray, pose) -> np.ndarray:
    Rp = np.array([[-math.sin(pose[2]), -math.cos(pose[2])],
                   [math.cos(pose[2]), -math.sin(pose[2])]])
    jth = s_matched @ Rp.T
    n = len(s_matched)
    H = np.zeros((3, 3))
    H[0, 0] = H[1, 1] = n
    H[0, 2] = H[2, 0] = jth[:, 0].sum()
    H[1, 2] = H[2, 1] = jth[:, 1].sum()
    H[2, 2] = float(np.sum(jth * jth))
    return H


def consistent_hypothesis_cluster(poses: np.ndarray, weights: np.ndarray, covs: np.ndarray,
                                  xy_gate: float = 0.75, yaw_gate: float = 0.20,
                                  ambiguity_ratio: float = 0.60):
    """Return one spatial/yaw-consistent mode, never an average of separate modes.

    ``weights`` are only relative evidence used to rank support; they are not treated as
    calibrated probabilities.  The returned covariance scores also favour precise matches.
    """
    p = np.asarray(poses, float).reshape(-1, 3)
    w = np.asarray(weights, float).reshape(-1)
    c = np.asarray(covs, float).reshape(-1, 3, 3)
    if not len(p):
        return np.empty(0, dtype=int), {"ambiguous": True, "clusters": []}
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    if not w.any(): w[:] = 1.0
    # Build connected components in SE(2), retaining yaw's circular topology.
    remaining, clusters = set(range(len(p))), []
    while remaining:
        seed, component, stack = remaining.pop(), set(), [next(iter(remaining))] if False else []
        component.add(seed); stack.append(seed)
        while stack:
            i = stack.pop()
            neighbours = [j for j in remaining
                          if np.hypot(*(p[j, :2] - p[i, :2])) <= xy_gate
                          and abs(float(wrap_angle(p[j, 2] - p[i, 2]))) <= yaw_gate]
            for j in neighbours:
                remaining.remove(j); component.add(j); stack.append(j)
        idx = np.fromiter(component, dtype=int)
        # Matching covariance reduces support only for ranking; it never sharpens R.
        precision = 1.0 / np.maximum(np.trace(c[idx, :2, :2], axis1=1, axis2=2), 1e-6)
        clusters.append((idx, float(np.sum(w[idx] * precision))))
    clusters.sort(key=lambda q: q[1], reverse=True)
    best, score = clusters[0]
    ambiguous = len(clusters) > 1 and clusters[1][1] >= ambiguity_ratio * score
    return best, {"ambiguous": ambiguous, "clusters": [{"size": int(len(i)), "support": s}
                                                          for i, s in clusters]}


def fuse_hypotheses(poses: np.ndarray, weights: np.ndarray, covs: np.ndarray):
    """Circular-Gaussian moment match of one already-consistent scan-match mode."""
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    xy = w @ poses[:, :2]
    th = math.atan2(float(w @ np.sin(poses[:, 2])), float(w @ np.cos(poses[:, 2])))
    d = np.column_stack([poses[:, 0] - xy[0], poses[:, 1] - xy[1], wrap_angle(poses[:, 2] - th)])
    spread = (d.T * w) @ d
    cov = np.tensordot(w, covs, axes=1) + spread
    return np.array([xy[0], xy[1], th]), 0.5 * (cov + cov.T), spread


class LandmarkMap:
    """Persistent cone map with a tentative -> confirmed life-cycle."""

    def __init__(self, merge_radius=0.45, confirm_count=2, min_gain=0.05, tentative_ttl=15,
                 min_baseline=0.75, max_cov_trace=2.0):
        self.merge_radius = merge_radius
        self.confirm_count = confirm_count
        self.min_gain = min_gain
        self.tentative_ttl = tentative_ttl
        self.pos = np.empty((0, 2))
        self.count = np.empty(0, dtype=int)
        self.first = np.empty(0, dtype=int)
        self.last_view = np.empty((0, 2))
        self.cov = np.empty((0, 2, 2))
        self.colour = np.empty(0, dtype=np.int64)  # -1 = unknown
        self.inconsistent = np.empty(0, dtype=int)
        self.min_baseline, self.max_cov_trace = float(min_baseline), float(max_cov_trace)

    @property
    def size(self) -> int:
        return len(self.pos)

    def _confirmed_mask(self) -> np.ndarray:
        return self.count >= self.confirm_count

    def confirmed(self):
        mask = self._confirmed_mask()
        ids = np.flatnonzero(mask)
        return ids, self.pos[mask]

    def tentative(self):
        """Return only unconfirmed landmarks for a provisional registration pass.

        They retain their normal life-cycle: matching them does not itself confirm
        them.  Confirmation still happens only in ``integrate`` after an accepted
        posterior and an independent viewpoint observation.
        """
        mask = ~self._confirmed_mask()
        ids = np.flatnonzero(mask)
        return ids, self.pos[mask]

    def add(self, points, frame: int, confirmed: bool = False, vehicle_xy=None, colours=None) -> None:
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        if len(points) == 0:
            return
        c0 = self.confirm_count if confirmed else 1
        self.pos = np.vstack([self.pos, points])
        self.count = np.concatenate([self.count, np.full(len(points), c0, dtype=int)])
        self.first = np.concatenate([self.first, np.full(len(points), frame, dtype=int)])
        view = np.zeros(2) if vehicle_xy is None else np.asarray(vehicle_xy, float).reshape(2)
        self.last_view = np.vstack([self.last_view, np.tile(view, (len(points), 1))])
        self.cov = np.concatenate([self.cov, np.tile(np.eye(2)[None] * self.merge_radius ** 2, (len(points), 1, 1))])
        cols = np.full(len(points), -1, dtype=np.int64) if colours is None else np.asarray(colours, dtype=np.int64).reshape(-1)
        self.colour = np.concatenate([self.colour, cols])
        self.inconsistent = np.concatenate([self.inconsistent, np.zeros(len(points), dtype=int)])

    def integrate(self, world_points, frame: int, update_existing: bool = True, vehicle_pose=None,
                  pose_cov=None, colours=None, localisation_confident: bool = True, allow_new: bool = True,
                  confirm: bool = True) -> dict:
        pts = np.asarray(world_points, dtype=float).reshape(-1, 2)
        stats = {"matched": 0, "added": 0, "quarantined": 0}
        if vehicle_pose is None and self.min_baseline > 0:
            # Without the viewpoint, the independent-baseline test compares a landmark's last view with
            # itself and can never pass: no tentative landmark would ever be confirmed (audit S1).
            raise ValueError("LandmarkMap.integrate needs vehicle_pose when min_baseline > 0")
        if not localisation_confident:
            return stats
        if len(pts) == 0:
            return stats
        if self.size == 0:
            self.add(pts, frame, vehicle_xy=None if vehicle_pose is None else vehicle_pose[:2], colours=colours)
            stats["added"] = len(pts)
            return stats
        tree = cKDTree(self.pos)
        dist, idx = tree.query(pts, k=1, distance_upper_bound=self.merge_radius)
        matched = np.flatnonzero(np.isfinite(dist))
        used = set()
        for j in matched[np.argsort(dist[matched])]:
            lm = int(idx[j])
            if lm in used:
                continue
            used.add(lm)
            colour_ok = colours is None or self.colour[lm] < 0 or int(colours[j]) < 0 or self.colour[lm] == int(colours[j])
            if not colour_ok:
                self.inconsistent[lm] += 1; stats["quarantined"] += 1
                continue
            view = self.last_view[lm] if vehicle_pose is None else np.asarray(vehicle_pose[:2], float)
            independent = np.linalg.norm(view - self.last_view[lm]) >= self.min_baseline
            if confirm and (independent or self._confirmed_mask()[lm]):
                self.count[lm] += 1
            stats["matched"] += 1
            if not update_existing:      # prior-only frames: confirm, but never move landmarks
                continue
            gain = max(1.0 / self.count[lm], self.min_gain)
            self.pos[lm] += gain * (pts[j] - self.pos[lm])
            self.last_view[lm] = view
            obs_cov = np.eye(2) * self.merge_radius ** 2
            if pose_cov is not None: obs_cov += np.asarray(pose_cov, float)[:2, :2]
            self.cov[lm] = (1.0 - gain) * self.cov[lm] + gain * obs_cov
            if colours is not None and self.colour[lm] < 0: self.colour[lm] = int(colours[j])
        fresh, fresh_idx = [], []
        for j in np.flatnonzero(~np.isfinite(dist)):
            if fresh and np.min(np.linalg.norm(np.asarray(fresh) - pts[j], axis=1)) < self.merge_radius:
                continue
            fresh.append(pts[j]); fresh_idx.append(int(j))
        if fresh and allow_new:
            fresh_colours = None if colours is None else np.asarray(colours, dtype=np.int64)[fresh_idx]
            self.add(np.asarray(fresh), frame, vehicle_xy=None if vehicle_pose is None else vehicle_pose[:2],
                     colours=fresh_colours)
            stats["added"] = len(fresh)
        return stats

    def prune(self, frame: int) -> int:
        stale = ((~self._confirmed_mask()) & ((frame - self.first) > self.tentative_ttl)) | (self.inconsistent >= 3) | (np.trace(self.cov, axis1=1, axis2=2) > self.max_cov_trace)
        n = int(stale.sum())
        if n:
            keep = ~stale
            self.pos, self.count, self.first = self.pos[keep], self.count[keep], self.first[keep]
            self.last_view, self.cov = self.last_view[keep], self.cov[keep]
            self.colour, self.inconsistent = self.colour[keep], self.inconsistent[keep]
        return n


# =====================================================================================
#  Two-class ICP: cones (kind 0) + constellation route points (kind 1)
# =====================================================================================
#  * cones  <-> cones        point-to-point, gated + ratio-tested + one-to-one (unchanged behaviour)
#  * route  <-> route        point-to-line (the stored segment normal), nearest neighbour, many-to-one
#  * a route point is never matched to a cone and vice versa
#  * the pose covariance is built from CONE matches only (route_info_weight=0 by default): route points
#    come from the same cones, so counting them as independent evidence would make the filter overconfident
# =====================================================================================

@dataclass
class FigureIcpResult(IcpResult):
    route_matches: int = 0
    route_points: int = 0
    route_rmse: float = math.nan
    route_obs_idx: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    route_tgt_idx: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))


def _route_terms(src, tgt, nrm, pose, obs, tg, huber):
    """Signed point-to-line residuals r (m,), Jacobian rows J (m,3) and Huber weights (m,)."""
    s = src[obs]
    R = rot(pose[2])
    Rp = np.array([[-math.sin(pose[2]), -math.cos(pose[2])],
                   [math.cos(pose[2]), -math.sin(pose[2])]])
    n = nrm[tg]
    r = np.sum(n * (s @ R.T + pose[:2] - tgt[tg]), axis=1)
    J = np.column_stack([n[:, 0], n[:, 1], np.sum(n * (s @ Rp.T), axis=1)])
    w = np.where(np.abs(r) <= huber, 1.0, huber / np.maximum(np.abs(r), 1e-9))
    return r, J, w


def _associate_route(src, tree, pose, gate):
    dist, idx = tree.query(transform(src, pose), k=1, distance_upper_bound=gate)
    obs = np.flatnonzero(np.isfinite(dist))
    return obs, idx[obs].astype(int)


def _route_cost(r, n_src, sigma, outlier_cost):
    return float(np.minimum(r ** 2 / sigma ** 2, outlier_cost).sum() + (n_src - len(r)) * outlier_cost)


def gated_icp_figure(
    source_cones: np.ndarray,
    target_cones: np.ndarray,
    init_pose,
    source_route: Optional[np.ndarray] = None,
    target_route: Optional[np.ndarray] = None,
    target_route_normals: Optional[np.ndarray] = None,
    tree: Optional[cKDTree] = None,
    route_tree: Optional[cKDTree] = None,
    max_iterations: int = 15,
    gate_start: float = 1.25,
    gate_end: float = 0.6,
    gate_decay: float = 0.7,
    ratio: float = 0.8,
    huber: float = 0.3,
    sigma: float = 0.35,
    outlier_cost: float = 4.0,
    min_matches: int = 4,
    damping: float = 1e-3,
    tol: float = 1e-4,
    one_to_one: bool = True,
    route_weight: float = 0.1,
    route_gate: float = 0.4,
    route_huber: float = 0.1,
    route_sigma: float = 0.12,
    route_cost_weight: float = 0.1,
    route_info_weight: float = 0.0,
    source_colours=None,
    target_colours=None,
) -> FigureIcpResult:
    src = np.asarray(source_cones, dtype=float).reshape(-1, 2)
    tgt = np.asarray(target_cones, dtype=float).reshape(-1, 2)
    rsrc = np.empty((0, 2)) if source_route is None else np.asarray(source_route, dtype=float).reshape(-1, 2)
    rtgt = np.empty((0, 2)) if target_route is None else np.asarray(target_route, dtype=float).reshape(-1, 2)
    rnrm = np.empty((0, 2)) if target_route_normals is None else np.asarray(target_route_normals, dtype=float).reshape(-1, 2)
    use_route = len(rsrc) > 0 and len(rtgt) > 0 and len(rnrm) == len(rtgt)

    pose = np.array([init_pose[0], init_pose[1], wrap_angle(init_pose[2])], dtype=float)
    result = FigureIcpResult(pose=pose.copy(), route_points=len(rsrc))
    n = len(src)
    if n < min_matches or len(tgt) < min_matches:
        return result
    if tree is None:
        tree = cKDTree(tgt)
    if use_route and route_tree is None:
        route_tree = cKDTree(rtgt)

    gate = gate_start
    iterations = 0
    converged = False
    for it in range(1, max_iterations + 1):
        obs, tg, _ = _associate(src, tgt, tree, pose, gate, ratio, one_to_one, source_colours, target_colours)
        if len(obs) < min_matches:
            iterations = it
            break
        H, g, _ = _normal_equations(src, tgt, pose, obs, tg, huber)
        if use_route:
            ro, rt = _associate_route(rsrc, route_tree, pose, min(gate, route_gate))
            if len(ro):
                r, J, w = _route_terms(rsrc, rtgt, rnrm, pose, ro, rt, route_huber)
                ww = route_weight * w
                H = H + (J.T * ww) @ J
                g = g + J.T @ (ww * r)
        step = -np.linalg.solve(H + damping * np.eye(3), g)
        pose[:2] += step[:2]
        pose[2] = wrap_angle(pose[2] + step[2])
        iterations = it
        gate = max(gate_end, gate * gate_decay)
        if gate <= gate_end + 1e-12 and max(abs(step[0]), abs(step[1]), abs(step[2])) < tol:
            converged = True
            break

    obs, tg, dd = _associate(src, tgt, tree, pose, gate_end, ratio, one_to_one, source_colours, target_colours)
    matches = len(obs)
    result.pose = pose.copy()
    result.iterations = iterations
    result.converged = converged
    result.matches = matches
    result.fitness = matches / max(n, 1)
    if matches < min_matches:
        return result

    _, _, res = _normal_equations(src, tgt, pose, obs, tg, huber)
    r2 = np.sum(res * res, axis=1)
    rmse = float(math.sqrt(r2.mean()))
    cost = float(np.minimum(r2 / sigma ** 2, outlier_cost).sum() + (n - matches) * outlier_cost)
    Hu = _information(src[obs], pose)

    if use_route:
        ro, rt = _associate_route(rsrc, route_tree, pose, min(gate_end, route_gate))
        result.route_matches = int(len(ro))
        result.route_obs_idx, result.route_tgt_idx = ro, rt
        if len(ro):
            r, J, _ = _route_terms(rsrc, rtgt, rnrm, pose, ro, rt, route_huber)
            result.route_rmse = float(math.sqrt(np.mean(r ** 2)))
            cost += route_cost_weight * _route_cost(r, len(rsrc), route_sigma, outlier_cost)
            if route_info_weight > 0.0:
                Hu = Hu + route_info_weight * (J.T @ J)
        else:
            cost += route_cost_weight * len(rsrc) * outlier_cost

    var_scale = max(1.0, rmse ** 2 / sigma ** 2)
    cov = sigma ** 2 * var_scale * np.linalg.inv(Hu + 1e-6 * np.eye(3))
    result.ok = True
    result.rmse = rmse
    result.cost = cost
    result.cov = 0.5 * (cov + cov.T)
    result.obs_idx, result.tgt_idx, result.dist = obs, tg, dd
    return result


def evaluate_pose_figure(source_cones, target_cones, pose, tree, source_route=None, target_route=None,
                         target_route_normals=None, route_tree=None, gate=1.0, sigma=0.12,
                         outlier_cost=4.0, ratio=0.8, one_to_one=True, route_gate=0.4,
                         route_sigma=0.12, route_cost_weight=0.1):
    """evaluate_pose() plus the (down-weighted) route-point cost at a FIXED pose."""
    cost, n_obs = evaluate_pose(source_cones, target_cones, pose, tree, gate=gate, sigma=sigma,
                                outlier_cost=outlier_cost, ratio=ratio, one_to_one=one_to_one)
    rsrc = np.empty((0, 2)) if source_route is None else np.asarray(source_route, dtype=float).reshape(-1, 2)
    rtgt = np.empty((0, 2)) if target_route is None else np.asarray(target_route, dtype=float).reshape(-1, 2)
    rnrm = np.empty((0, 2)) if target_route_normals is None else np.asarray(target_route_normals, dtype=float).reshape(-1, 2)
    if len(rsrc) == 0 or len(rtgt) == 0 or len(rnrm) != len(rtgt):
        return cost, n_obs
    if route_tree is None:
        route_tree = cKDTree(rtgt)
    p = np.array([pose[0], pose[1], wrap_angle(pose[2])], dtype=float)
    ro, rt = _associate_route(rsrc, route_tree, p, route_gate)
    if len(ro):
        r, _, _ = _route_terms(rsrc, rtgt, rnrm, p, ro, rt, huber=1e9)
        cost += route_cost_weight * _route_cost(r, len(rsrc), route_sigma, outlier_cost)
    else:
        cost += route_cost_weight * len(rsrc) * outlier_cost
    return cost, n_obs
