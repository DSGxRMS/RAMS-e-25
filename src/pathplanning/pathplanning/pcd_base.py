"""
pcd_base.py  -  verbatim copy of the PCD planner embedded in pp_tls.py (class PCDPlanner, PCDConfig
and helpers, pp_tls lines 160-780 at commit 2efe7c6), so other planners can build on it without
importing the pp_tls node. Do not change it here: change pp_tls and copy again.
"""
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import splev, splprep
from scipy.spatial import Delaunay as _PCDDelaunay, cKDTree


@dataclass
class PCDConfig:
    # FOV (same sector model as the team's Delaunay node)
    fov_vertex: float = -5.0
    fov_radius: float = 30.0
    fov_angle_deg: float = 60.0
    # memory
    use_memory: bool = True
    merge_radius: float = 0.6
    window_ahead: float = 25.0
    window_behind: float = 4.0
    recency: float = 40.0           # [m] forget cones not seen during the last 40 m of driving
    # walls
    use_walls: bool = True          # False (ablation): no wall tracing; all cones go straight to Delaunay
    max_wall_edge: float = 6.5
    max_wall_turn_deg: float = 70.0
    fallback_max_edge: float = 5.5  # [m]   the non-Delaunay fallback must be shorter ...
    fallback_max_turn_deg: float = 40.0   # ... and straighter ...
    max_turn_change_deg: float = 45.0     # ... and turn about as much as the step before
    # corridor
    use_completion: bool = True     # False (ablation): no virtual cones
    tight_bend_factor: float = 0.9  # skip a virtual cone if |kappa| * w >= this (offset towards the centre)
    measure_width: bool = False     # False: use default_width as THE track width (fixed-width tracks)
    default_width: float = 3.0
    width_clip: Tuple[float, float] = (2.5, 6.0)
    # prediction
    use_prediction: bool = True
    predict_cones: int = 1
    predict_min_radius: float = 3.5
    predict_max_radius: float = 40.0
    predict_decay: float = 0.6
    predict_min_chain: int = 4
    check_predictions: bool = True
    predict_max_turn_deg: float = 45.0
    # edges / midpoints
    edge_min_frac: float = 0.55
    edge_max_frac: float = 1.75
    min_spacing: float = 1.0
    min_car_dist: float = 1.0
    max_hop: float = 7.0
    max_chain_turn_deg: float = 60.0
    order: str = "greedy"           # "greedy" (heading-limited best next point) or "graph"
                                    # (shortest-path search). The graph search was tested and was
                                    # NOT better on our tracks (more off-track frames), so greedy
                                    # stays the default; see pcd_v2_benchmark_output.txt
    turn_penalty: float = 1.0       # graph: edge cost = length * (1 + turn_penalty * turn) + trust penalty
    trust_penalty: float = 0.3      # graph: per metre, times (1 - weight of the midpoint reached)
    detour_weight: float = 1.0      # graph: end choice maximises length - detour_weight * (cost - length)
    # output
    smoothing: float = 0.4
    sample_step: float = 0.5
    safety_check: bool = True
    wall_margin: float = 0.75       # [m] path must stay this far from both walls (half a car)
    check_horizon: float = 15.0     # [m] how far along the path the check runs


REAL, VIRTUAL, PREDICTED = 0, 1, 2
W_OF = {(REAL, REAL): 1.0, (REAL, VIRTUAL): 0.6, (VIRTUAL, REAL): 0.6}


def _rot90(v, left=True):
    return np.stack([-v[..., 1], v[..., 0]], -1) if left else np.stack([v[..., 1], -v[..., 0]], -1)


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def _ang(a, b):
    c = np.clip(np.dot(_unit(a), _unit(b)), -1, 1)
    return math.acos(float(c))


def _dist_to_polyline(pts, poly):
    """Distance of each point to a polyline; points whose closest spot is an END of the
    polyline (i.e. beyond its extent) get +inf so they don't bias the width."""
    out = np.full(len(pts), np.inf)
    for k, p in enumerate(pts):
        best = np.inf
        for a, b in zip(poly[:-1], poly[1:]):
            ab = b - a
            t = float(np.dot(p - a, ab) / max(ab @ ab, 1e-9))
            if t < 0 or t > 1:
                continue
            best = min(best, float(np.linalg.norm(a + t * ab - p)))
        out[k] = best
    return out


def _resample(poly, step):
    """Points every `step` metres along a polyline (keeps the first point)."""
    if len(poly) < 2:
        return poly.copy()
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))]
    if d[-1] < 1e-6:
        return poly[:1].copy()
    u = np.arange(0, d[-1] + 1e-9, step)
    return np.c_[np.interp(u, d, poly[:, 0]), np.interp(u, d, poly[:, 1])]


def _seg_dist(pts, poly):
    """Distance from each point to a polyline (segments clamped at the ends)."""
    if len(poly) == 0 or len(pts) == 0:
        return np.full(len(pts), np.inf)
    if len(poly) == 1:
        return np.linalg.norm(pts - poly[0], axis=1)
    a, b = poly[:-1], poly[1:]
    ab = b - a
    t = np.clip(((pts[:, None] - a[None]) * ab[None]).sum(2) / np.maximum((ab * ab).sum(1), 1e-9)[None], 0, 1)
    return np.linalg.norm(a[None] + t[..., None] * ab[None] - pts[:, None], axis=2).min(1)


class PCDPlanner:
    def __init__(self, cfg: Optional[PCDConfig] = None):
        self.cfg = cfg or PCDConfig()
        self.mem = {"blue": np.zeros((0, 2)), "yellow": np.zeros((0, 2))}
        self.seen = {"blue": np.zeros(0), "yellow": np.zeros(0)}   # odometer when last seen
        self.odo, self._last_car = 0.0, None
        self.width = self.cfg.default_width
        self.n_width = 0
        self.debug: Dict = {}

    # ------------------------------------------------------------------ FOV + memory
    def fov_mask(self, pts, car, cdir):
        c = self.cfg
        if len(pts) == 0:
            return np.zeros(0, bool)
        d = _unit(cdir)
        rel = pts - car
        fwd = rel @ d
        lat = rel @ _rot90(d)
        vx = fwd - c.fov_vertex
        r = np.hypot(vx, lat)
        return (r <= c.fov_radius) & (np.abs(np.arctan2(lat, vx)) <= math.radians(c.fov_angle_deg) / 2)

    def _merge(self, key, new):
        """Add this frame's cones of one colour to memory.
        - detections that match the same remembered cone are AVERAGED first, then that
          average nudges the remembered position (70 % old, 30 % new);
        - unmatched detections are added;
        - cones not seen during the last `recency` metres of driving are deleted."""
        c = self.cfg
        old, t = self.mem[key], self.seen[key]
        if len(new):
            if len(old) == 0:
                old, t = new.copy(), np.full(len(new), self.odo)
            else:
                d, i = cKDTree(old).query(new)
                hit = d < c.merge_radius
                for j in np.unique(i[hit]):
                    obs = new[hit & (i == j)].mean(axis=0)
                    old[j] = 0.7 * old[j] + 0.3 * obs
                    t[j] = self.odo
                old = np.vstack([old, new[~hit]])
                t = np.r_[t, np.full(int((~hit).sum()), self.odo)]
        keep = self.odo - t <= c.recency
        self.mem[key], self.seen[key] = old[keep], t[keep]

    def _window(self, pts, car, cdir):
        if len(pts) == 0:
            return pts
        fwd = (pts - car) @ _unit(cdir)
        r = np.linalg.norm(pts - car, axis=1)
        return pts[(fwd > -self.cfg.window_behind) & (r < self.cfg.window_ahead)]

    # ------------------------------------------------------------------ walls
    def _chain(self, pts, edges_same, car, cdir):
        """Order one colour into a wall: start near the car, walk along same-colour
        Delaunay edges (fallback: any same-colour cone in range) keeping the heading."""
        c = self.cfg
        if len(pts) == 0:
            return np.zeros((0, 2))
        fwd = (pts - car) @ _unit(cdir)
        dist = np.linalg.norm(pts - car, axis=1)
        # start AHEAD of the car and close to it (a wall that starts 10 m away is some
        # other part of the track, e.g. the far leg of a hairpin held in memory)
        cand = np.where((fwd > -0.5) & (dist < max(2.2 * self.width, 10.0)))[0]
        if len(cand) == 0:
            return np.zeros((0, 2))
        start = cand[np.argmin(np.linalg.norm(pts[cand] - car, axis=1))]
        nbr = {i: set() for i in range(len(pts))}
        for i, j in edges_same:
            nbr[i].add(j); nbr[j].add(i)
        order, used, heading = [start], {start}, _unit(cdir)
        prev_turn = None                                    # signed turn at the previous cone
        while True:
            first = len(order) == 1
            cur = order[-1]
            best, best_s, best_turn = None, np.inf, 0.0
            # pool 1: same-colour Delaunay neighbours; pool 2 (fallback): any cone, but
            # shorter and straighter, so the wall cannot jump to another part of the track
            for pool, max_L, lim_deg in ((nbr[cur], c.max_wall_edge, 100.0 if first else c.max_wall_turn_deg),
                                         (range(len(pts)), c.fallback_max_edge, 100.0 if first else c.fallback_max_turn_deg)):
                lim = math.radians(lim_deg)
                for j in pool:
                    if j in used:
                        continue
                    v = pts[j] - pts[cur]
                    L = np.linalg.norm(v)
                    if L < 0.3 or L > max_L:
                        continue
                    t = _ang(v, heading)
                    if t > lim:
                        continue
                    st = math.copysign(t, heading[0] * v[1] - heading[1] * v[0])
                    # walls bend smoothly: the turn may not change much from one cone to the next
                    if prev_turn is not None and abs(st - prev_turn) > math.radians(c.max_turn_change_deg):
                        continue
                    s = L * (1 + 1.5 * t)
                    if s < best_s:
                        best, best_s, best_turn = j, s, st
                if best is not None:
                    break
            if best is None:
                break
            if not first:
                prev_turn = best_turn
            heading = _unit(pts[best] - pts[cur])
            order.append(best); used.add(best)
        return pts[order]

    @staticmethod
    def _normals(chain, cdir, interior_left: bool):
        if len(chain) == 1:
            t = _unit(cdir)[None]
        else:
            t = np.gradient(chain, axis=0)
            t = _unit(t)
        return _rot90(t, left=interior_left)

    # ------------------------------------------------------------------ main
    def plan(self, blue, yellow, car, cdir, already_fov_filtered=False):
        c = self.cfg
        blue = np.asarray(blue, float).reshape(-1, 2)
        yellow = np.asarray(yellow, float).reshape(-1, 2)
        car = np.asarray(car, float); cdir = _unit(np.asarray(cdir, float))
        if not already_fov_filtered:
            blue = blue[self.fov_mask(blue, car, cdir)]
            yellow = yellow[self.fov_mask(yellow, car, cdir)]

        # 1. memory
        if self._last_car is not None:
            self.odo += float(np.linalg.norm(car - self._last_car))
        self._last_car = car.copy()
        if c.use_memory:
            self._merge("blue", blue)
            self._merge("yellow", yellow)
            B = self._window(self.mem["blue"], car, cdir)
            Y = self._window(self.mem["yellow"], car, cdir)
        else:
            B, Y = blue, yellow
        self._car, self._cdir, self._B, self._Y = car, cdir, B, Y   # for subclasses / hooks
        self._on_frame(car, cdir, B, Y)

        # 2. walls from same-colour Delaunay edges
        P = np.vstack([B, Y]) if len(B) + len(Y) else np.zeros((0, 2))
        col = np.r_[np.zeros(len(B), int), np.ones(len(Y), int)]
        e_bb, e_yy = [], []
        if len(P) >= 3:
            try:
                for tri in _PCDDelaunay(P).simplices:
                    for i, j in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                        if col[i] == col[j] == 0:
                            e_bb.append((i, j))
                        elif col[i] == col[j] == 1:
                            e_yy.append((i - len(B), j - len(B)))
            except Exception:
                pass
        if c.use_walls:
            Lw = self._chain(B, e_bb, car, cdir)      # left wall  (blue)
            Rw = self._chain(Y, e_yy, car, cdir)      # right wall (yellow)
        else:                                         # ablation: unordered cones, no walls
            Lw, Rw = B, Y

        # 3a. measure width from real cones: distance from each cone to the OTHER
        #     wall's polyline (point-to-segment, correct on curves), ahead of the car,
        #     bootstrapped from the first frames, then gated so one bad frame can't drag it away
        if c.measure_width and len(Lw) >= 2 and len(Rw) >= 2:
            d = np.r_[_dist_to_polyline(Lw, Rw), _dist_to_polyline(Rw, Lw)]
            d = d[(d > c.width_clip[0] * 0.8) & (d < c.width_clip[1])]
            if len(d) >= 3:
                m = float(np.median(d))
                if self.n_width < 3:                       # bootstrap: trust the first measurements
                    self.width = m if self.n_width == 0 else 0.5 * self.width + 0.5 * m
                elif abs(m - self.width) < 0.4 * self.width:   # afterwards: slow, outlier-gated
                    self.width = 0.8 * self.width + 0.2 * m
                self.width = float(np.clip(self.width, *c.width_clip))
                self.n_width += 1
        w = self.width

        # 4. curvature prediction (extend each wall into the blind part of the bend)
        Lp, Rp = np.zeros((0, 2)), np.zeros((0, 2))
        if c.use_prediction and c.use_walls:
            self._pred_kappa = {}
            self._last_pred_kappa = None
            Lp = self._predict(Lw); self._pred_kappa["L"] = self._last_pred_kappa
            self._last_pred_kappa = None
            Rp = self._predict(Rw); self._pred_kappa["R"] = self._last_pred_kappa
            Lp, Rp = self._check_predictions(Lw, Lp, Rw, Rp, w)

        # 3b. corridor completion (virtual partner where the other wall has none)
        def complete(chain, other, interior_left):
            if len(chain) == 0 or not (c.use_completion and c.use_walls):
                return np.zeros((0, 2))
            n = self._normals(chain, cdir, interior_left)
            v = chain + n * w
            ok = np.ones(len(chain), bool)
            if len(other):
                ok &= cKDTree(other).query(chain)[0] > 1.35 * w
            # tight-bend guard: an offset of w TOWARDS the centre of a bend only exists if the
            # bend radius is larger than w; skip virtual cones where |kappa| * w is too big
            kap = self._vertex_curvature(chain)
            left_n = _rot90(_unit(np.gradient(chain, axis=0)) if len(chain) > 1 else _unit(cdir)[None], left=True)
            towards = (n * left_n).sum(1) * kap > 0
            ok &= ~(towards & (np.abs(kap) * w >= c.tight_bend_factor))
            return v[ok]

        Lfull = np.vstack([Lw, Lp]) if len(Lp) else Lw
        Rfull = np.vstack([Rw, Rp]) if len(Rp) else Rw
        vY = self._filter_virtual(complete(Lfull, Rfull, interior_left=False))   # left wall -> interior is to its right
        vB = self._filter_virtual(complete(Rfull, Lfull, interior_left=True))

        # 5. re-triangulate everything, keep width-consistent cross edges
        pts = [Lw, Lp, vB, Rw, Rp, vY]
        kinds = [REAL, PREDICTED, VIRTUAL, REAL, PREDICTED, VIRTUAL]
        cols = [0, 0, 0, 1, 1, 1]
        Q = np.vstack([p for p in pts if len(p)]) if any(len(p) for p in pts) else np.zeros((0, 2))
        qk = np.concatenate([np.full(len(p), k) for p, k in zip(pts, kinds)]) if len(Q) else np.zeros(0)
        qc = np.concatenate([np.full(len(p), k) for p, k in zip(pts, cols)]) if len(Q) else np.zeros(0)

        mids, wts = [], []
        if len(Q) >= 3:
            try:
                tris = _PCDDelaunay(Q).simplices
            except Exception:
                tris = []
            seen = set()
            for tri in tris:
                for i, j in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                    key = (min(i, j), max(i, j))
                    if key in seen or qc[i] == qc[j]:
                        continue
                    seen.add(key)
                    L = np.linalg.norm(Q[i] - Q[j])
                    if not (c.edge_min_frac * w <= L <= c.edge_max_frac * w):
                        continue
                    kk = (int(qk[i]), int(qk[j]))
                    wt = W_OF.get(kk, 0.3)
                    mids.append((Q[i] + Q[j]) / 2); wts.append(wt)
        mids = np.asarray(mids).reshape(-1, 2); wts = np.asarray(wts)

        path, info = self._order_and_fit(mids, wts, car, cdir)
        if c.safety_check and len(path) >= 2:
            path, info["safety"] = self._safety(path, info.get("chain"), Lfull, Rfull, vB, vY)
        self.debug = dict(left=Lw, right=Rw, left_pred=Lp, right_pred=Rp,
                          virt_blue=vB, virt_yellow=vY, mids=mids, weights=wts,
                          width=w, mem_blue=B, mem_yellow=Y, **info)
        return path

    # hooks (no-ops here; VisibilityPCD overrides them)
    def _on_frame(self, car, cdir, B, Y):
        pass

    def _filter_virtual(self, v):
        return v

    def _check_predictions(self, Lw, Lp, Rw, Rp, w):
        """The two walls of a track are parallel. If both walls were guessed and they bend in
        OPPOSITE directions, neither guess is used. A guess closer than 0.6 w to the other
        wall would cross the track: it is cut off, together with the guesses after it."""
        if not self.cfg.check_predictions:
            return Lp, Rp
        kL, kR = self._pred_kappa.get("L"), self._pred_kappa.get("R")
        if len(Lp) and len(Rp) and kL is not None and kR is not None and kL * kR < 0 \
                and min(abs(kL), abs(kR)) > 1 / 40:
            return np.zeros((0, 2)), np.zeros((0, 2))
        def keep(pred, other):
            if len(pred) == 0 or len(other) == 0:
                return pred
            d = cKDTree(other).query(pred)[0]
            return pred[np.cumprod(d > 0.6 * w).astype(bool)]
        oL = np.vstack([Rw, Rp]) if len(Rp) else Rw
        oR = np.vstack([Lw, Lp]) if len(Lp) else Lw
        return keep(Lp, oL), keep(Rp, oR)

    @staticmethod
    def _vertex_curvature(chain):
        """Signed curvature (+ = turning left) at every cone of an ordered wall."""
        n = len(chain)
        k = np.zeros(n)
        if n < 3:
            return k
        seg = np.diff(chain, axis=0); L = np.linalg.norm(seg, axis=1)
        h = np.arctan2(seg[:, 1], seg[:, 0])
        k[1:-1] = ((np.diff(h) + np.pi) % (2 * np.pi) - np.pi) / np.maximum(0.5 * (L[:-1] + L[1:]), 1e-6)
        k[0], k[-1] = k[1], k[-2]
        return k

    def _safety(self, path, chain, Lfull, Rfull, vB, vY):
        """Every path point (first `check_horizon` m) must be >= wall_margin from both walls.
        Walls = the traced wall polylines (incl. guesses) and the virtual cones.
        1st choice: the smoothed path; 2nd: the unsmoothed chain; else cut before the problem."""
        c = self.cfg
        def clearance(p):
            dl = np.minimum(_seg_dist(p, Lfull), _seg_dist(p, vB) if len(vB) else np.inf)
            dr = np.minimum(_seg_dist(p, Rfull), _seg_dist(p, vY) if len(vY) else np.inf)
            return np.minimum(dl, dr)
        def first_bad(p):
            a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            bad = np.where((clearance(p) < c.wall_margin) & (a <= c.check_horizon) & (a > 0.5))[0]
            return int(bad[0]) if len(bad) else None
        b = first_bad(path)
        if b is None:
            return path, "ok"
        if chain is not None and len(chain) >= 2:
            raw = _resample(chain, c.sample_step)
            if first_bad(raw) is None:
                return raw, "unsmoothed"
        return path[:max(b, 2)], "cut"

    def _predict(self, chain):
        """Clothoid continuation of a wall into the part of the bend the camera can't see.

        Discrete curvature at the last vertices of the wall:  kappa_i = turn angle / step.
        A clothoid is a curve whose curvature changes LINEARLY with distance (it is what
        roads and FS tracks are made of between straights and arcs), so the next
        curvature is extrapolated linearly from the last two:
            kappa_next = kappa_n + k * (kappa_n - kappa_{n-1})
        -> a bend that is tightening keeps tightening (entry), a bend that is opening
           relaxes toward straight (exit), and a sign flip (S-bend) is clamped to straight.
        With only one curvature sample, it decays geometrically instead.
        """
        c = self.cfg
        if len(chain) < max(3, c.predict_min_chain):
            return np.zeros((0, 2))
        seg = np.diff(chain, axis=0)
        L = np.linalg.norm(seg, axis=1)
        h = np.arctan2(seg[:, 1], seg[:, 0])
        turn = (np.diff(h) + np.pi) % (2 * np.pi) - np.pi
        kap = turn / np.maximum(0.5 * (L[:-1] + L[1:]), 1e-6)
        k_n = float(kap[-1])
        if abs(k_n) < 1.0 / c.predict_max_radius:
            return np.zeros((0, 2))                       # straight: nothing to predict
        # curvature change PER METRE: kap[-1] sits at chain[-2], kap[-2] at chain[-3],
        # which are L[-2] metres apart (uneven cone spacing no longer distorts the trend)
        dkds = float((kap[-1] - kap[-2]) / max(L[-2], 1e-6)) if len(kap) >= 2 else None
        step = float(np.median(L))
        k_cap = 1.0 / c.predict_min_radius
        cap = math.radians(c.predict_max_turn_deg)
        head0 = head = float(h[-1]); p, out = chain[-1].copy(), []
        s_from = float(L[-1])                             # arc length from chain[-2] to the last cone
        kk = 0.0
        for k in range(1, c.predict_cones + 1):
            if dkds is not None:
                # curvature trend continued to the START of this step (the last known cone for
                # the first guess). Continuing it to the middle of the step is the exact clothoid,
                # but extrapolates further and was less safe in testing (5 vs 1 off-track frames).
                kk = k_n + dkds * (s_from + (k - 1) * step)
                if kk * k_n <= 0:                         # would flip direction -> straight
                    kk = 0.0
                kk = float(np.clip(kk, -k_cap, k_cap))
                if abs(kk) > abs(k_n) * 1.5:
                    kk = math.copysign(abs(k_n) * 1.5, k_n)
            else:
                kk = k_n * (c.predict_decay ** k)
            if abs(head + kk * step - head0) > cap:
                break                                     # don't guess more turning than this
            mid = head + 0.5 * kk * step                  # midpoint rule: heading halfway along the step
            p = p + step * np.array([math.cos(mid), math.sin(mid)])
            head += kk * step
            out.append(p.copy())
        self._last_pred_kappa = kk if out else None
        return np.asarray(out).reshape(-1, 2)

    def _order_and_fit(self, mids, wts, car, cdir):
        """Midpoints -> ordered chain -> smoothed path. Returns (path, info).
        The path ALWAYS starts at the car position (or is empty)."""
        c = self.cfg
        empty = (np.zeros((0, 2)), dict(chain=None, n_chain=0))
        if len(mids) == 0:
            return empty
        # de-duplicate, keeping the more trustworthy midpoint
        order = np.argsort(-wts, kind="stable")
        K, KW = [], []
        for i in order:
            p = mids[i]
            if np.linalg.norm(p - car) < c.min_car_dist:
                continue
            if any(np.linalg.norm(p - q) < c.min_spacing for q in K):
                continue
            if (p - car) @ cdir < -1.0:
                continue
            K.append(p); KW.append(wts[i])
        if not K:
            return empty
        K, KW = np.asarray(K), np.asarray(KW)
        idx = self._order_graph(K, KW, car, cdir) if c.order == "graph" else self._order_greedy(K, car, cdir)
        if not idx:
            return empty
        seq = np.vstack([car, K[idx]]); sw = np.r_[1.0, KW[idx]]
        info = dict(chain=seq, n_chain=len(idx))
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(seq, axis=0), axis=1))]
        keep = np.r_[True, np.diff(d) > 1e-3]
        seq, d, sw = seq[keep], d[keep], sw[keep]
        if len(seq) < 3:                                   # too short to smooth: straight pieces
            return _resample(seq, c.sample_step), info
        k = min(3, len(seq) - 1)
        try:
            tck, _ = splprep(seq.T, u=d, w=sw * 2.0, k=k, s=c.smoothing * len(seq))
            uu = np.arange(0, d[-1] + 1e-9, c.sample_step)
            path = np.stack(splev(uu, tck), 1)
            path[0] = car                                  # contract: first point = car
            return path, info
        except Exception:
            return _resample(seq, c.sample_step), info

    def _order_greedy(self, K, car, cdir):
        """v1 ordering: from the car, repeatedly take the best next point (heading-limited)."""
        c = self.cfg
        used = np.zeros(len(K), bool); cur, head, idx = car.copy(), cdir.copy(), []
        lim = math.radians(c.max_chain_turn_deg)
        while True:
            v = K - cur; d = np.linalg.norm(v, axis=1)
            ok = (~used) & (d <= c.max_hop) & (d > 1e-6)
            if not ok.any():
                break
            ang = np.array([_ang(v[i], head) if ok[i] else np.inf for i in range(len(K))])
            ok &= ang <= lim
            if not ok.any():
                break
            score = np.full(len(K), np.inf); score[ok] = d[ok] * (1 + ang[ok])
            i = int(np.argmin(score)); used[i] = True
            head = _unit(K[i] - cur); cur = K[i]; idx.append(i)
        return idx

    def _order_graph(self, K, KW, car, cdir):
        """Shortest-path ordering over ALL midpoints instead of a greedy walk.

        Nodes: the car (index -1) and the midpoints. A step a -> b is allowed if it is at most
        `max_hop` long and turns at most `max_chain_turn_deg` from the step before (from the
        car: from its heading). Because the allowed next steps depend on the previous one, the
        search runs over STEPS (pairs a -> b), with Dijkstra.
          cost of a step = length * (1 + turn_penalty * turn [rad])
                         + trust_penalty * length * (1 - weight of b)
        Every reachable step ends a candidate path; the one chosen maximises
          length - detour_weight * (cost - length)
        i.e. it goes as far as possible while turning little and using trusted midpoints."""
        import heapq
        c = self.cfg
        n = len(K)
        lim = math.radians(c.max_chain_turn_deg)
        D = np.linalg.norm(K[:, None] - K[None], axis=2)
        nb = [np.where((D[i] <= c.max_hop) & (D[i] > 1e-6))[0] for i in range(n)]
        best = {}                                          # (a, b) -> (cost, length, parent)
        heap = []
        for b in range(n):
            v = K[b] - car; L = float(np.linalg.norm(v))
            if L > c.max_hop or L < 1e-6:
                continue
            t = _ang(v, cdir)
            if t > lim:
                continue
            cost = L * (1 + c.turn_penalty * t) + c.trust_penalty * L * (1 - KW[b])
            best[(-1, b)] = (cost, L, None)
            heapq.heappush(heap, (cost, -1, b))
        done = set()
        while heap:
            cost, a, b = heapq.heappop(heap)
            if (a, b) in done or cost > best[(a, b)][0] + 1e-12:
                continue
            done.add((a, b))
            L0 = best[(a, b)][1]
            pa = car if a == -1 else K[a]
            hd = _unit(K[b] - pa)
            for k in nb[b]:
                if k == a:
                    continue
                v = K[k] - K[b]; L = D[b, k]
                t = _ang(v, hd)
                if t > lim:
                    continue
                nc = cost + L * (1 + c.turn_penalty * t) + c.trust_penalty * L * (1 - KW[k])
                if nc < best.get((b, k), (np.inf,))[0]:
                    best[(b, k)] = (nc, L0 + L, (a, b))
                    heapq.heappush(heap, (nc, b, k))
        if not best:
            return []
        end = max(best, key=lambda e: best[e][1] - c.detour_weight * (best[e][0] - best[e][1]))
        idx, e, seen = [], end, set()
        while e is not None and e not in seen:            # walk back (guard against loops)
            seen.add(e); idx.append(e[1]); e = best[e][2]
        idx = idx[::-1]
        out, used = [], set()                             # a midpoint is used once
        for i in idx:
            if i in used:
                break
            used.add(i); out.append(i)
        return out
