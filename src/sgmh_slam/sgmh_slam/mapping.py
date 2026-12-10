"""Pose helpers, single-mode consensus and the persistent cone map (no registration; decision D1).

Extracted verbatim from the former scan_matching.py: ICP, figure-ICP and the fixed-pose evaluators were removed.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

def wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi

def rot(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])

def transform(points: np.ndarray, pose) -> np.ndarray:
    return np.asarray(points, dtype=float).reshape(-1, 2) @ rot(pose[2]).T + np.asarray(pose[:2])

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
                # the baseline is measured from the last viewpoint that COUNTED. Updating it on every match made the
                # 0.75 m test compare consecutive frames, so a slow car (0.3 m/frame) never confirmed anything.
                self.last_view[lm] = view
            stats["matched"] += 1
            if not update_existing:      # prior-only frames: confirm, but never move landmarks
                continue
            gain = max(1.0 / self.count[lm], self.min_gain)
            self.pos[lm] += gain * (pts[j] - self.pos[lm])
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
