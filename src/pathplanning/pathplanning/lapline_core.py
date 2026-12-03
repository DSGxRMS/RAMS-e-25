"""
lapline_core.py  -  merged planner = pp_tls PCD corridor (pcd_base.PCDPlanner, unchanged) +
pp_shadow_only ideas (shadow FOV extension, remembered centreline = "lapline").
Pure numpy / scipy, no ROS; the ROS node is pp_lapline.py.

Every tick (differences to pp_tls marked [new])
 1. FOV [new] (on the cone memory, see 3): origin `fov_ahead` (3 m) in front of the car, radius
    `fov_radius` (11 m), angle `fov_angle_deg` (60, as pp_tls). Axis tangent to the centreline:
    the direction of the last published path (which comes from the lapline) at the FOV origin;
    the car heading until then. Origin and axis are low-pass filtered in the car frame
    (`axis_smoothing` 0.8), otherwise a path change swings the FOV and changes the path again.
 2. SHADOW [new, pp_shadow_only rule]: a side with <= 1 cone in the FOV gets the FOV widened by
    `shadow_angle_deg` (40, at most) on that side; both sides when neither has a cone. Cones found
    there are shadow cones, treated as real. (`shadow_full_when_none` True: a side with no cone
    gets its whole side, up to `shadow_full_deg` 150 deg; off by default.)
 3. MEMORY (pp_tls merge): only the cones of the map message that lie inside the FOV or its
    shadow extension are remembered ("marked", `fov_only`), for the whole run; the rest of the
    SLAM map is ignored. The FOV / shadow then select from this memory (the stack's SLAM map
    carries only the cones perception sees at the moment). The walls use the cones in the FOV and the shadow plus the
    remembered cones 4 m behind to 25 m ahead of the car (`memory_window` "all", pp_tls window);
    this includes the remembered cones before the nearest visible one that the curvature
    prediction needs. `memory_window` "prev" uses only the last `remember_prev` (2) of them per
    wall, as first asked; in Gazebo run 20261204-000617 that made the path jump sideways twice as
    often as pp_tls (p95 0.27 m vs 0.13 m per tick at the 4 m look-ahead point), with "all" 0.15 m.
 4. WALLS, WIDTH, PREDICTION, VIRTUAL CONES, DELAUNAY MIDPOINTS: pp_tls, unchanged.
 5. WEIGHTS [new]: midpoint real-real 1.0, real-predicted 0.8, predicted-predicted 0.8,
    real-virtual 0.6, predicted-virtual 0.6, virtual-virtual 0.3 (pp_tls had 1.0 / 0.6 / 0.3).
 6. CENTRELINE: pp_tls ordering + weighted smoothing spline (w = 2 x weight), sampled every
    `sample_step` (0.2 m); each sample gets the weight of its stretch = the lower weight of the
    two midpoints around it [new]. pp_tls wall safety check.
 7. LAPLINE [new]: remembered centreline points with weights. New samples within `overlap`
    (1.0 m) of a remembered point are the same stretch: dropped, except that remembered points
    with a LOWER weight within `replace` (1.0 m) of the new line are moved onto it and take its
    weight. Samples further away are added. Shadow samples the same. Remembered points closer
    than `prune_clearance` to a mapped cone are deleted. Kept for the whole run (lap 2 starts
    with the lapline of lap 1).
 8. PATH [new]: this frame's centreline, where the lapline has a higher weight within `replace`
    (lap 2: real-real points of lap 1 against virtual / predicted points now) the lapline instead
    (`prefer_lapline`), continued beyond its end along the lapline up to
    `horizon` (20 m) (pp_shadow_only: the remembered path is used beyond what is seen); with no
    centreline, the lapline ahead of the car. Same weighted spline; pp_tls cut at real cones /
    walls (`cone_clearance`). `publish` "lapline" = the lapline ahead of the car only (worse in
    the offline test: the lapline has gaps where a frame had no centreline).

Offline closed-loop test (pure pursuit, 10 EUFS / FSD tracks, 2 laps; "clean" = 2 laps, no
cone within 0.75 m of the car centre): pp_tls core with its own FOV (5 m behind, 30 m) 7-8 clean;
pp_tls core with this FOV (3 m ahead, 11 m) 4-5; this planner 6 (+ rand: clean but only one lap
in the time limit). Walls from the FOV + 2 remembered cones alone, without the shadow: 0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.interpolate import splev, splprep
from scipy.spatial import Delaunay, cKDTree

from .pcd_base import PCDConfig, PCDPlanner, REAL, VIRTUAL, PREDICTED, _rot90, _unit, _dist_to_polyline

W_OF = {(REAL, REAL): 1.0,
        (REAL, PREDICTED): 0.8, (PREDICTED, REAL): 0.8, (PREDICTED, PREDICTED): 0.8,
        (REAL, VIRTUAL): 0.6, (VIRTUAL, REAL): 0.6,
        (PREDICTED, VIRTUAL): 0.6, (VIRTUAL, PREDICTED): 0.6,
        (VIRTUAL, VIRTUAL): 0.3}


@dataclass
class LaplineConfig(PCDConfig):
    # pp_tls node defaults that differ from PCDConfig
    measure_width: bool = True
    min_car_dist: float = 2.0
    recency: float = 1e9                # remember every cone for the whole run (pp_tls: 40 m of driving)
    # FOV
    fov_ahead: float = 3.0
    fov_radius: float = 11.0
    fov_angle_deg: float = 60.0
    tangent_from_lapline: bool = True
    axis_smoothing: float = 0.8         # FOV origin / axis: keep this share of the last tick's (car frame)
    # shadow
    shadow: bool = True
    shadow_angle_deg: float = 40.0
    shadow_max_cones: int = 1
    shadow_full_when_none: bool = False # True: a side with NO cone gets its whole side (default: +40 deg max)
    shadow_full_deg: float = 150.0      # [deg] from the axis: the "whole side" (beside / behind the FOV origin)
    shadow_behind: float = 1.0          # [m] shadow cones must be ahead of this point behind the car
    # memory for the walls
    fov_only: bool = True               # remember and use only cones that were inside the FOV / shadow
    memory_window: str = "prev"        # "prev": FOV + shadow cones + remember_prev per wall; "all": every
                                       # remembered cone 4 m behind to 25 m ahead (pp_tls window)
    remember_prev: int = 2
    # weights / samples
    user_weights: bool = True
    sample_step: float = 0.2
    # lapline
    lapline: bool = True                # False: publish this frame's centreline (pp_tls behaviour)
    prefer_lapline: bool = True         # published path takes the lapline where it has the higher weight
    publish: str = "extend"             # "extend": this frame's centreline, continued along the lapline
                                        # beyond its end; "lapline": the lapline ahead of the car
    overlap: float = 1.0
    replace: float = 1.0
    prune_clearance: float = 0.6
    horizon: float = 20.0
    path_hop: float = 1.5
    cone_clearance: float = 0.5
    anchor_car: bool = True             # True (pp_tls): the centreline starts at the car; False: it runs
                                        # through the midpoints only, so a car that drifted off sees the
                                        # centre again (the node still puts the car pose first)


def _arc(p):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


class LaplinePlanner(PCDPlanner):
    def __init__(self, cfg: Optional[LaplineConfig] = None):
        super().__init__(cfg or LaplineConfig())
        self.lap = np.zeros((0, 2))
        self.lap_w = np.zeros(0)
        self.lap_src = np.zeros(0, int)
        self.last_path = None
        self.fov_state = {}

    # ------------------------------------------------------------------ FOV + shadow
    def _origin_axis(self, car, cdir):
        """origin + axis, low-pass filtered in the car frame (`axis_smoothing`), so a change of the
        path does not swing the FOV, which would change the cones and the path again"""
        o, t, src = self._origin_axis_raw(car, cdir)
        a = self.cfg.axis_smoothing
        prev = getattr(self, "_axis_prev", None)
        rel = np.array([(o - car) @ cdir, (o - car) @ _rot90(cdir)])
        ang = math.atan2(t @ _rot90(cdir), t @ cdir)               # axis angle relative to the heading
        if prev is not None and a > 0:
            rel = prev[0] + (1 - a) * (rel - prev[0])
            ang = prev[1] + (1 - a) * ((ang - prev[1] + math.pi) % (2 * math.pi) - math.pi)
        self._axis_prev = (rel, ang)
        o = car + rel[0] * cdir + rel[1] * _rot90(cdir)
        t = math.cos(ang) * cdir + math.sin(ang) * _rot90(cdir)
        return o, _unit(t), src

    def _origin_axis_raw(self, car, cdir):
        c = self.cfg
        lp = self.last_path
        if c.tangent_from_lapline and lp is not None and len(lp) >= 3 and c.fov_ahead > 0:
            a = _arc(lp)
            if a[-1] >= c.fov_ahead + 0.5 and np.linalg.norm(lp[0] - car) < 0.5:
                i = int(np.clip(np.searchsorted(a, c.fov_ahead), 1, len(lp) - 2))
                t = _unit(lp[i + 1] - lp[i - 1])
                if t @ cdir > math.cos(math.radians(80)):
                    return lp[i].copy(), t, "lapline"
        return car + c.fov_ahead * cdir, cdir, "heading"

    def _sector(self, pts, origin, axis, lo, hi):
        if len(pts) == 0:
            return np.zeros(0, bool)
        rel = pts - origin
        ang = np.degrees(np.arctan2(rel @ _rot90(axis), rel @ axis))
        return (np.linalg.norm(rel, axis=1) <= self.cfg.fov_radius) & (ang >= lo) & (ang <= hi)

    def _select(self, blue, yellow, car, cdir, record=True):
        """nominal FOV + shadow bands; returns the selected left / right cones and the shadow ones"""
        c = self.cfg
        origin, axis, src = self._axis_now                  # set once per tick in plan()
        half = c.fov_angle_deg / 2
        nb, ny = self._sector(blue, origin, axis, -half, half), self._sector(yellow, origin, axis, -half, half)
        bands = []
        if c.shadow:
            outer, m = half + c.shadow_angle_deg, c.shadow_max_cones
            l_, r_ = int(nb.sum()), int(ny.sum())           # first argument = left wall (pp_tls convention)
            full = c.shadow_full_deg if c.shadow_full_when_none else outer
            if l_ == r_ == 0:
                bands = [(-full, -half), (half, full)]
            elif l_ <= m and l_ < r_:
                bands = [(half, full if l_ == 0 else outer)]
            elif r_ <= m and r_ < l_:
                bands = [(-(full if r_ == 0 else outer), -half)]
        sb, sy = np.zeros(len(blue), bool), np.zeros(len(yellow), bool)
        fwd_b = (blue - car) @ cdir if len(blue) else np.zeros(0)
        fwd_y = (yellow - car) @ cdir if len(yellow) else np.zeros(0)
        for lo, hi in bands:
            # a full side reaches back past the FOV origin: keep it to cones ahead of the car's rear
            sb |= self._sector(blue, origin, axis, lo, hi) & (fwd_b > -c.shadow_behind)
            sy |= self._sector(yellow, origin, axis, lo, hi) & (fwd_y > -c.shadow_behind)
        sb &= ~nb
        sy &= ~ny
        if record:
            self.fov_state = dict(origin=origin, axis=axis, axis_src=src, n_left=int(nb.sum()), n_right=int(ny.sum()),
                                  bands=bands, n_shadow=int(sb.sum() + sy.sum()))
        shadow = np.vstack([blue[sb], yellow[sy]])
        return blue[nb | sb], yellow[ny | sy], shadow

    def _prev_cones(self, wall, mem, cdir, car):
        """the last `remember_prev` remembered cones before the first cone of a wall"""
        c = self.cfg
        out, cur = [], wall[0]
        back = -_unit(wall[1] - wall[0]) if len(wall) >= 2 else -cdir
        for _ in range(c.remember_prev):
            if (cur - car) @ cdir < -c.window_behind:
                break
            v = mem - cur
            L = np.linalg.norm(v, axis=1)
            ok = (L > 0.3) & (L <= c.max_wall_edge)
            ok &= cKDTree(wall).query(mem)[0] > 0.1
            if out:
                ok &= cKDTree(np.asarray(out)).query(mem)[0] > 0.1
            if not ok.any():
                break
            ang = np.full(len(mem), np.inf)
            ang[ok] = np.arccos(np.clip((v[ok] @ back) / L[ok], -1, 1))
            ok &= ang <= math.radians(c.max_wall_turn_deg)
            if not ok.any():
                break
            score = np.full(len(mem), np.inf)
            score[ok] = L[ok] * (1 + 1.5 * ang[ok])
            j = int(np.argmin(score))
            back = _unit(mem[j] - cur)
            cur = mem[j]
            out.append(cur.copy())
        return np.asarray(out[::-1]).reshape(-1, 2)

    # ------------------------------------------------------------------ main (pp_tls plan + changes)
    def plan(self, blue, yellow, car, cdir, already_fov_filtered=False):
        c = self.cfg
        blue = np.asarray(blue, float).reshape(-1, 2)
        yellow = np.asarray(yellow, float).reshape(-1, 2)
        car = np.asarray(car, float)
        cdir = _unit(np.asarray(cdir, float))
        # memory first (pp_tls merge): every cone of the map message is remembered; the SLAM map in
        # the stack carries only what perception sees now, so the FOV works on the memory [new]
        if self._last_car is not None:
            self.odo += float(np.linalg.norm(car - self._last_car))
        self._last_car = car.copy()
        self._axis_now = self._origin_axis(car, cdir)
        if c.fov_only:
            # only cones inside the FOV (or its shadow extension) are remembered ("marked"); the
            # rest of the SLAM map is ignored
            inB, inY, _ = self._select(blue, yellow, car, cdir, record=False)
            self._merge("blue", inB)
            self._merge("yellow", inY)
        else:
            self._merge("blue", blue)
            self._merge("yellow", yellow)
        # 1-2. FOV + shadow [new], on the remembered cones
        selB, selY, shadow = self._select(self.mem["blue"], self.mem["yellow"], car, cdir)
        if c.memory_window == "all":
            B = self._window(self.mem["blue"], car, cdir)
            Y = self._window(self.mem["yellow"], car, cdir)
        else:
            B, Y = selB, selY
        self._car, self._cdir, self._B, self._Y = car, cdir, B, Y
        # 4. walls (pp_tls)
        P = np.vstack([B, Y]) if len(B) + len(Y) else np.zeros((0, 2))
        col = np.r_[np.zeros(len(B), int), np.ones(len(Y), int)]
        e_bb, e_yy = [], []
        if len(P) >= 3:
            try:
                for tri in Delaunay(P).simplices:
                    for i, j in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                        if col[i] == col[j] == 0:
                            e_bb.append((i, j))
                        elif col[i] == col[j] == 1:
                            e_yy.append((i - len(B), j - len(B)))
            except Exception:
                pass
        Lw = self._chain(B, e_bb, car, cdir)
        Rw = self._chain(Y, e_yy, car, cdir)
        # remembered cones before the nearest visible one [new]
        Lprev = Rprev = np.zeros((0, 2))
        if c.memory_window != "all" and c.remember_prev > 0:
            if len(Lw):
                Lprev = self._prev_cones(Lw, self.mem["blue"], cdir, car)
                Lw = np.vstack([Lprev, Lw]) if len(Lprev) else Lw
            if len(Rw):
                Rprev = self._prev_cones(Rw, self.mem["yellow"], cdir, car)
                Rw = np.vstack([Rprev, Rw]) if len(Rprev) else Rw
        # width (pp_tls 3a)
        if c.measure_width and len(Lw) >= 2 and len(Rw) >= 2:
            d = np.r_[_dist_to_polyline(Lw, Rw), _dist_to_polyline(Rw, Lw)]
            d = d[(d > c.width_clip[0] * 0.8) & (d < c.width_clip[1])]
            if len(d) >= 3:
                m = float(np.median(d))
                if self.n_width < 3:
                    self.width = m if self.n_width == 0 else 0.5 * self.width + 0.5 * m
                elif abs(m - self.width) < 0.4 * self.width:
                    self.width = 0.8 * self.width + 0.2 * m
                self.width = float(np.clip(self.width, *c.width_clip))
                self.n_width += 1
        w = self.width
        # prediction (pp_tls 4)
        Lp, Rp = np.zeros((0, 2)), np.zeros((0, 2))
        if c.use_prediction and c.use_walls:
            self._pred_kappa = {}
            self._last_pred_kappa = None
            Lp = self._predict(Lw)
            self._pred_kappa["L"] = self._last_pred_kappa
            self._last_pred_kappa = None
            Rp = self._predict(Rw)
            self._pred_kappa["R"] = self._last_pred_kappa
            Lp, Rp = self._check_predictions(Lw, Lp, Rw, Rp, w)

        # virtual cones (pp_tls 3b, unchanged)
        def complete(chain, other, interior_left):
            if len(chain) == 0 or not (c.use_completion and c.use_walls):
                return np.zeros((0, 2))
            n = self._normals(chain, cdir, interior_left)
            v = chain + n * w
            ok = np.ones(len(chain), bool)
            if len(other):
                ok &= cKDTree(other).query(chain)[0] > 1.35 * w
            kap = self._vertex_curvature(chain)
            left_n = _rot90(_unit(np.gradient(chain, axis=0)) if len(chain) > 1 else _unit(cdir)[None], left=True)
            towards = (n * left_n).sum(1) * kap > 0
            ok &= ~(towards & (np.abs(kap) * w >= c.tight_bend_factor))
            return v[ok]

        Lfull = np.vstack([Lw, Lp]) if len(Lp) else Lw
        Rfull = np.vstack([Rw, Rp]) if len(Rp) else Rw
        vY = self._filter_virtual(complete(Lfull, Rfull, interior_left=False))
        vB = self._filter_virtual(complete(Rfull, Lfull, interior_left=True))
        # Delaunay midpoints (pp_tls 5) with the [new] weights and shadow flags
        pts = [Lw, Lp, vB, Rw, Rp, vY]
        kinds = [REAL, PREDICTED, VIRTUAL, REAL, PREDICTED, VIRTUAL]
        cols = [0, 0, 0, 1, 1, 1]
        Q = np.vstack([p for p in pts if len(p)]) if any(len(p) for p in pts) else np.zeros((0, 2))
        qk = np.concatenate([np.full(len(p), k) for p, k in zip(pts, kinds)]) if len(Q) else np.zeros(0)
        qc = np.concatenate([np.full(len(p), k) for p, k in zip(pts, cols)]) if len(Q) else np.zeros(0)
        qs = (cKDTree(shadow).query(Q)[0] < 1e-3) if len(shadow) and len(Q) else np.zeros(len(Q), bool)
        table = W_OF if c.user_weights else {(REAL, REAL): 1.0, (REAL, VIRTUAL): 0.6, (VIRTUAL, REAL): 0.6}
        mids, wts, msh = [], [], []
        if len(Q) >= 3:
            try:
                tris = Delaunay(Q).simplices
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
                    mids.append((Q[i] + Q[j]) / 2)
                    wts.append(table.get((int(qk[i]), int(qk[j])), 0.3))
                    msh.append(bool(qs[i] or qs[j]))
        mids = np.asarray(mids).reshape(-1, 2)
        wts = np.asarray(wts)
        msh = np.asarray(msh, bool)
        # centreline: pp_tls order + weighted spline, per-sample weights [new]
        cl, cw, cs, info = self._centreline(mids, wts, msh, car, cdir)
        if c.safety_check and len(cl) >= 2:
            n0 = len(cl)
            a_old = _arc(cl)
            cl, info["safety"] = self._safety(cl, info.get("chain"), Lfull, Rfull, vB, vY)
            if len(cl) != n0 or info["safety"] == "unsmoothed":   # weights / flags follow the arc length
                a_new = _arc(cl)
                cw = np.interp(a_new, a_old, cw)
                cs = np.interp(a_new, a_old, cs.astype(float)) > 0.5
        self.debug = dict(left=Lw, right=Rw, left_pred=Lp, right_pred=Rp, left_prev=Lprev, right_prev=Rprev,
                          virt_blue=vB, virt_yellow=vY, mids=mids, weights=wts, width=w, mem_blue=B, mem_yellow=Y,
                          centreline=cl, centre_w=cw, shadow_cones=shadow, **info, **self.fov_state)
        if not c.lapline:
            path = self._cut_at_walls(cl, car) if len(cl) >= 2 else np.zeros((0, 2))
            self.last_path = path if len(path) >= 2 else None
            return path
        # lapline [new]
        added = replaced = 0
        if len(cl) >= 2:
            far = _arc(cl) >= 0.5
            added, replaced = self._merge_lapline(cl[far], cw[far], cs[far].astype(int))
        if c.publish == "extend":
            path, pw = self._extend_with_lapline(cl, cw, car, cdir)
        else:
            path, pw = self._path_from_lapline(car, cdir)
        if len(path):
            path = self._cut_at_walls(path, car)
        self.last_path = path if len(path) >= 2 else None
        self.debug.update(added=added, replaced=replaced, path_w=pw[:len(path)])
        return path

    def _centreline(self, mids, wts, msh, car, cdir):
        c = self.cfg
        empty = (np.zeros((0, 2)), np.zeros(0), np.zeros(0, bool), dict(chain=None, n_chain=0))
        if len(mids) == 0:
            return empty
        order = np.argsort(-wts, kind="stable")
        K, KW, KS = [], [], []
        for i in order:
            p = mids[i]
            if np.linalg.norm(p - car) < c.min_car_dist:
                continue
            if any(np.linalg.norm(p - q) < c.min_spacing for q in K):
                continue
            if (p - car) @ cdir < -1.0:
                continue
            K.append(p)
            KW.append(wts[i])
            KS.append(msh[i])
        if not K:
            return empty
        K, KW, KS = np.asarray(K), np.asarray(KW), np.asarray(KS, bool)
        idx = self._order_graph(K, KW, car, cdir) if c.order == "graph" else self._order_greedy(K, car, cdir)
        if not idx:
            return empty
        seq = np.vstack([car, K[idx]])
        sw = np.r_[1.0, KW[idx]]
        ss = np.r_[False, KS[idx]]
        info = dict(chain=seq, n_chain=len(idx))
        if not c.anchor_car and len(idx) >= 2:
            # centreline through the midpoints only, extended back to the car's position along its
            # first segment; samples behind the car dropped
            m0, m1 = K[idx[0]], K[idx[1]]
            u = _unit(m1 - m0)
            back = m0 + min(0.0, float((car - m0) @ u)) * u        # point level with the car
            seq2 = np.vstack([back, K[idx]]) if np.linalg.norm(back - m0) > 0.3 else K[idx]
            sw2 = np.r_[KW[idx][0], KW[idx]] if len(seq2) > len(idx) else KW[idx]
            ss2 = np.r_[KS[idx][0], KS[idx]] if len(seq2) > len(idx) else KS[idx]
            path, pw, sh = self._fit(seq2, sw2, ss2, seq2[0])
            ahead = (path - car) @ cdir > 0.5
            if ahead.sum() >= 2:
                return path[ahead], pw[ahead], sh[ahead], info
        path, pw, sh = self._fit(seq, sw, ss, car)
        return path, pw, sh, info

    def _fit(self, seq, sw, ss, car):
        """pp_tls weighted spline (splprep, w = 2 x weight); samples every sample_step with the
        weight of their stretch (lower of the two chain points around them)"""
        c = self.cfg
        d = _arc(seq)
        keep = np.r_[True, np.diff(d) > 1e-3]
        seq, d, sw, ss = seq[keep], d[keep], sw[keep], ss[keep]
        uu = np.arange(0, d[-1] + 1e-9, c.sample_step)
        if len(seq) >= 2:
            j = np.clip(np.searchsorted(d, uu, side="right") - 1, 0, len(seq) - 2)
            pw = np.minimum(sw[j], sw[j + 1])
            sh = ss[j] | ss[j + 1]
        else:
            pw, sh = np.ones(len(uu)), np.zeros(len(uu), bool)
        if len(seq) < 3:
            path = np.c_[np.interp(uu, d, seq[:, 0]), np.interp(uu, d, seq[:, 1])] if len(seq) >= 2 else seq[:1]
            return path, pw[:len(path)], sh[:len(path)]
        k = min(3, len(seq) - 1)
        try:
            tck, _ = splprep(seq.T, u=d, w=sw * 2.0, k=k, s=c.smoothing * len(seq))
            path = np.stack(splev(uu, tck), 1)
            path[0] = car
        except Exception:
            path = np.c_[np.interp(uu, d, seq[:, 0]), np.interp(uu, d, seq[:, 1])]
        return path, pw, sh

    # ------------------------------------------------------------------ lapline
    def _all_cones(self):
        return np.vstack([self.mem["blue"], self.mem["yellow"]])

    def _merge_lapline(self, pts, wts, src):
        c = self.cfg
        if not len(pts):
            return 0, 0
        cones = self._all_cones()
        if len(self.lap) and c.prune_clearance > 0 and len(cones):
            bad = cKDTree(cones).query(self.lap)[0] < c.prune_clearance
            if bad.any():
                self.lap, self.lap_w, self.lap_src = self.lap[~bad], self.lap_w[~bad], self.lap_src[~bad]
        if not len(self.lap):
            self.lap, self.lap_w, self.lap_src = pts.copy(), wts.copy(), src.copy()
            return len(pts), 0
        replaced = 0
        if len(pts) >= 2:
            seg_a, seg_b = pts[:-1], pts[1:]
            seg_w = np.minimum(wts[:-1], wts[1:])
            near = cKDTree(self.lap).query_ball_point(pts, c.replace + c.sample_step)
            idx = np.unique(np.concatenate([np.asarray(i, int) for i in near] + [np.zeros(0, int)]))
            if len(idx):
                Pq = self.lap[idx]
                ab = seg_b - seg_a
                t = np.clip(((Pq[:, None] - seg_a[None]) * ab[None]).sum(2) / np.maximum((ab * ab).sum(1), 1e-9)[None], 0, 1)
                proj = seg_a[None] + t[..., None] * ab[None]
                dd = np.linalg.norm(proj - Pq[:, None], axis=2)
                j = dd.argmin(1)
                r = np.arange(len(idx))
                go = (dd[r, j] <= c.replace) & (self.lap_w[idx] < seg_w[j] - 1e-9)
                if go.any():
                    k = idx[go]
                    self.lap[k] = proj[r, j][go]
                    self.lap_w[k] = seg_w[j][go]
                    self.lap_src[k] = src[np.minimum(j[go], len(src) - 1)]
                    replaced = int(go.sum())
        d = cKDTree(self.lap).query(pts)[0]
        add = d >= c.overlap
        if add.any():
            self.lap = np.vstack([self.lap, pts[add]])
            self.lap_w = np.r_[self.lap_w, wts[add]]
            self.lap_src = np.r_[self.lap_src, src[add]]
        return int(add.sum()), replaced

    def _path_from_lapline(self, car, cdir):
        c = self.cfg
        if len(self.lap) < 2:
            return np.zeros((0, 2)), np.zeros(0)
        dist = np.linalg.norm(self.lap - car, axis=1)
        sel = np.where((dist <= c.horizon + 2.0) & (dist >= 0.3))[0]
        if not len(sel):
            return np.zeros((0, 2)), np.zeros(0)
        K, KW = self.lap[sel], self.lap_w[sel]
        order = np.argsort(-KW, kind="stable")
        taken = np.zeros(len(K), bool)
        keep = []
        tree = cKDTree(K)
        for i in order:
            if taken[i]:
                continue
            keep.append(i)
            taken[tree.query_ball_point(K[i], 0.5 * c.sample_step + 1e-9)] = True
        keep = np.array(keep)
        K, KW = K[keep], KW[keep]
        idx = self._order_greedy_hop(K, car, cdir, c.path_hop, 45.0)
        if not idx:
            return np.zeros((0, 2)), np.zeros(0)
        seq = np.vstack([car, K[idx]])
        sw = np.r_[1.0, KW[idx]]
        n = int(np.searchsorted(_arc(seq), c.horizon, side="right"))
        seq, sw = seq[:max(n, 2)], sw[:max(n, 2)]
        path, pw, _ = self._fit(seq, sw, np.zeros(len(seq), bool), car)
        return path, pw

    def _prefer_lapline(self, cl, cw, car):
        """Where the lapline has a HIGHER weight than this frame's centreline within `replace`
        (e.g. lap 2: real-real points of lap 1 against virtual or predicted points now), the
        published path follows the lapline there; one smoothing spline through the result."""
        c = self.cfg
        d, j = cKDTree(self.lap).query(cl)
        a = _arc(cl)
        better = (d <= c.replace) & (self.lap_w[j] > cw + 1e-9) & (a > 1.0)
        self.debug["from_lapline"] = int(better.sum())
        if not better.any():
            return cl, cw
        pts, wts = cl.copy(), cw.copy()
        pts[better], wts[better] = self.lap[j[better]], self.lap_w[j[better]]
        step = max(1, int(round(1.0 / c.sample_step)))          # knots every ~1 m
        idx = np.unique(np.r_[np.arange(0, len(pts), step), len(pts) - 1])
        seq, sw = pts[idx], wts[idx]
        keep = np.r_[True, np.linalg.norm(np.diff(seq, axis=0), axis=1) > 0.3]
        seq, sw = seq[keep], sw[keep]
        if len(seq) < 3:
            return cl, cw
        path, pw, _ = self._fit(seq, sw, np.zeros(len(seq), bool), cl[0])
        return path, pw

    def _extend_with_lapline(self, cl, cw, car, cdir):
        """this frame's centreline; where it ends before `horizon`, continue along the lapline
        (remembered points ahead of its end, ordered from the end; pp_shadow_only: the remembered
        path is used beyond what is seen). No centreline: the lapline ahead of the car."""
        c = self.cfg
        if len(cl) < 2:
            return self._path_from_lapline(car, cdir)
        if c.prefer_lapline and len(self.lap) >= 2:
            cl, cw = self._prefer_lapline(cl, cw, car)
        L = _arc(cl)[-1]
        if L >= c.horizon or len(self.lap) < 2:
            return cl, cw
        end, head = cl[-1], _unit(cl[-1] - cl[max(0, len(cl) - 6)])
        rel = self.lap - end
        ahead = (rel @ head > 0.3) & (np.linalg.norm(rel, axis=1) <= c.horizon - L + 2.0)
        if not ahead.any():
            return cl, cw
        K, KW = self.lap[ahead], self.lap_w[ahead]
        idx = self._order_greedy_hop(K, end, head, c.path_hop, 45.0)
        if not idx:
            return cl, cw
        seq = np.vstack([cl[::max(1, int(round(1.0 / c.sample_step)))], K[idx]])
        sw = np.r_[np.interp(_arc(cl)[::max(1, int(round(1.0 / c.sample_step)))], _arc(cl), cw), KW[idx]]
        n = int(np.searchsorted(_arc(seq), c.horizon, side="right"))
        seq, sw = seq[:max(n, 2)], sw[:max(n, 2)]
        path, pw, _ = self._fit(seq, sw, np.zeros(len(seq), bool), seq[0])
        return path, pw

    @staticmethod
    def _order_greedy_hop(K, car, cdir, max_hop, lim_deg):
        lim = math.radians(lim_deg)
        used = np.zeros(len(K), bool)
        cur, head, idx = car.copy(), cdir.copy(), []
        while True:
            v = K - cur
            d = np.linalg.norm(v, axis=1)
            ok = (~used) & (d <= max_hop) & (d > 1e-6)
            if not ok.any():
                break
            ang = np.full(len(K), np.inf)
            ang[ok] = np.arccos(np.clip((v[ok] @ head) / d[ok], -1, 1))
            ok &= ang <= lim
            if not ok.any():
                break
            score = np.full(len(K), np.inf)
            score[ok] = d[ok] * (1 + ang[ok])
            i = int(np.argmin(score))
            used[i] = True
            head = _unit(K[i] - cur)
            cur = K[i]
            idx.append(i)
        return idx

    def _cut_at_walls(self, path, car):
        """pp_tls last safety net: cut where the path comes closer than cone_clearance to a real
        cone or same-colour Delaunay wall segment (< 6.5 m) of the remembered map"""
        c = self.cfg
        if c.cone_clearance <= 0 or not len(path):
            return path
        B, Y = self.mem["blue"], self.mem["yellow"]
        near = c.horizon + 10.0
        B = B[np.linalg.norm(B - car, axis=1) < near] if len(B) else B
        Y = Y[np.linalg.norm(Y - car, axis=1) < near] if len(Y) else Y
        P = np.vstack([B, Y])
        if not len(P):
            return path
        d = cKDTree(P).query(path)[0]
        if len(P) >= 3:
            col = np.r_[np.zeros(len(B), int), np.ones(len(Y), int)]
            segs = set()
            try:
                for tri in Delaunay(P).simplices:
                    for i, j in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                        if col[i] == col[j] and np.linalg.norm(P[i] - P[j]) < 6.5:
                            segs.add((min(i, j), max(i, j)))
            except Exception:
                segs = set()
            if segs:
                S = np.array(sorted(segs))
                a, b = P[S[:, 0]], P[S[:, 1]]
                ab = b - a
                t = np.clip(((path[:, None] - a[None]) * ab[None]).sum(2)
                            / np.maximum((ab * ab).sum(1), 1e-9)[None], 0.0, 1.0)
                dseg = np.linalg.norm(a[None] + t[..., None] * ab[None] - path[:, None], axis=2).min(1)
                d = np.minimum(d, dseg)
        hit = np.nonzero((d < c.cone_clearance) & (_arc(path) > 0.3))[0]
        return path[:hit[0]] if len(hit) else path

    def info(self):
        f, d, lw = self.fov_state, self.debug, self.lap_w
        return dict(planner="LAPLINE", axis=f.get("axis_src"), fov_left=f.get("n_left"), fov_right=f.get("n_right"),
                    shadow_bands=f.get("bands"), shadow_cones=f.get("n_shadow"), width=round(float(self.width), 2),
                    safety=d.get("safety"), lapline_points=int(len(self.lap)), lapline_added=d.get("added"),
                    lapline_replaced=d.get("replaced"),
                    lapline_w={str(k): int(np.isclose(lw, k).sum()) for k in (1.0, 0.8, 0.6, 0.3)},
                    cones=int(len(self.mem["blue"]) + len(self.mem["yellow"])))
