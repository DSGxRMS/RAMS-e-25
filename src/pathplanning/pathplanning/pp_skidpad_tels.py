#!/usr/bin/env python3
"""
pp_skidpad_tels.py  -  skidpad path planner: fit the known layout, then follow it

    ros2 run pathplanning pp_skidpad_tels
    ros2 launch bringup stack_skidpad.launch.py      (whole stack with this planner)

Same inputs and output as pp_tls / pp_tels_new (/slam/odom_raw + /slam/map_cones in,
/path_points out in "map", car pose first, then points every 0.5 m), so the controller
needs no change. Run it INSTEAD of pp_tls / pp_tels_new on the skidpad only.

Why a separate planner
    The skidpad layout is fixed by the rules (FS Rules 2026, D4 / DV skidpad):
      * two circles, centres 18.25 m apart
      * inner circle diameter 15.25 m (R 7.625 m), track 3 m wide -> outer R 10.625 m
      * middle of the track R = 9.125 m, both circles tangent to the entry/exit line at the
        crossing point (the timing line)
      * procedure: enter, 2 laps of the RIGHT circle (clockwise), 2 laps of the LEFT circle
        (counter-clockwise), leave along the exit lane and come to a full stop in the stop area
        (max 5 m long, ending at a row of orange cones across the exit lane; FS Driverless
        Specification 2026, Figure 3 / FS Rules D 4.2.5)
    Cone-by-cone planning (Delaunay/PCD) has to rediscover this every tick and is ambiguous
    at the crossing, where both circles overlap. Here only three numbers are unknown: where
    the layout sits in the map and how it is rotated (x, y, yaw). They are fitted to every
    cone seen so far; the path is then the exact rule geometry.

How it works (every tick)
    1. Memory: every cone of /slam/map_cones is merged into a map (0.5 m merge radius); the
       SLAM map is local, the fit uses everything seen.
    2. Prior: the layout's crossing point is assumed `skidpad.start_to_centre_m` (15 m) ahead
       of the car's first pose, along its heading (the car starts in the entry lane).
    3. Fit (x, y, yaw), colour-agnostic: each blue / yellow / unknown cone should lie on one
       of the four circles (inner / outer of the right and left circle); each orange cone on
       one of the two lane lines (|lateral| = lane half width) or near the crossing. Robust
       least squares (soft L1, 0.3 m), started from a coarse grid around the prior until the
       fit locks, then from the current estimate.
    4. Orientation and colour: the figure of eight looks the same rotated by 180 deg, so the
       fit must put the car in the entry lane heading along it. The colour convention (blue
       left / yellow right, or swapped as in some SLAM maps) is then read off the fitted pose
       and used as a SOFT association term (a boundary of the wrong colour costs 0.6 m).
    5. Lock, only when the pose is actually determined: >= 12 inliers, RMS <= 0.25 m, >= 4
       inliers on EACH circle, >= 60 deg angular coverage on each circle, 1-sigma uncertainty
       from rms^2 (J^T J)^-1 <= 0.05 m and 0.3 deg, and 3 consecutive fits agreeing. Until
       then the path is straight along the car's heading. After locking, a new fit is blended
       in (EMA) only if it is as good and moves the layout by < 0.5 m / 3 deg; dragged or
       false cones cannot pull it away.
    6. Progress: the reference (entry -> right x2 -> left x2 -> exit) is one polyline in the
       layout frame. The car's arc length s only moves forward and is searched in a window
       [s - 1 m, s + 6 m], so the five passes through the crossing are never confused.
    7. Output: car pose, then the reference from the car's projection for
       `skidpad.horizon_m` (20 m) at 0.5 m spacing, transformed into "map".
    8. Driving line (`skidpad.line`): "inner" (default) drives each circle at radius
       inner_radius + inner_clearance = 8.625 m instead of the middle 9.125 m: when grip limits
       the speed, a lap takes 2*pi*sqrt(R / a_lat), so the smaller radius is ~2.7% faster per lap.
       1.0 m = car half width ~0.75 m + cone ~0.11 m + the scatter of real cone positions (the EUFS
       skidpad's inner cones sit at R 7.49-7.74 m, not exactly 7.625). The lateral offset is
       blended with a cosine over `skidpad.blend_length_m` (8 m) around the crossing (entry ->
       right, right -> left, left -> exit). "centre" = the old middle line.
    8b. Drift compensation (`skidpad.drift_comp`, on): the controller settles outside a
       constant-radius path (0.46 m in the first skidpad run, enough to touch the outer cones).
       On each circle the car's radial offset from the line is averaged and the published circle is
       moved inward by an integrated amount (at most `drift_comp_max_m` 0.5 m, and never closer
       than `min_plan_clearance_m` 0.5 m to the inner cone centres), so the car itself ends up on
       the planned radius. Faded out around the crossings. /pp/mode: drift_m, comp_m per circle.
    9. Stop: the car has to come to rest in the stop area (last 5 m before the row of orange cones
       across the exit lane; the row is found in the cone map: orange, > 8 m after the crossing,
       inside the lane; else `skidpad.stop_end_m` 25 m). The target is the middle of the area.
       The controller only slows for a path that runs out (speed <= sqrt(2 * 2.5 * path_ahead)),
       drops a planner path with < 3 m ahead and then coasts at 1.2 m/s^2. So on the exit the
       published path is SHORTENED along a braking profile (`skidpad.stop_decel` 0.8 m/s^2) down to
       the ~2.8 m/s the controller holds while it has a path, and the path ends `skidpad.overrun_m`
       (3.2 m) before the target, the distance the car then rolls (calibrated on the 27 Nov Gazebo
       run: the controller model reproduces its stop at 24.0 m within 0.3 m). /pp/mode reports stop_end_m, stop_target_m, stopped_at_m and
       stopped_in_area; phase becomes "stopped".
    10. Teach & repeat (`skidpad.learn`, on): real cones are never exactly on the rule circles, so
       the line on each circle is built from the cones themselves; the rule geometry only gives the
       shape (two circles, entry, exit) and the layout fit.
       Only confirmed cones count, here and in the layout fit: seen >= `confirm_obs` (3) times
       (perception false positives are seen once or twice), every cone kept as the running mean of
       its observations.
       First lap of a circle (untimed, mapping): every 5 ticks the line is rebuilt from the cones
       mapped so far. Polar form about the circle centre:
         r(theta) = max(R_inner + lap2_clearance, max over inner cones i of
                        [r_i + lap2_clearance - a * (R * dtheta_i)^2])
       i.e. the tight circle, bent outward around every inner cone that sits further in (parabolic
       shoulder, curvature `bulge_curv`, a = bulge_curv / 2), capped `outer_clearance_m` inside
       every outer cone that sits further in (narrower track there); where both cannot hold, the
       middle. Until the circle is seen over >= 270 deg the base circle is the rule circle of the
       fitted layout; after that it is the robust fit (soft L1) of the mapped inner / outer cones.
       Second lap (timed): the line is built once from everything mapped on the first lap
       (>= 8 inner cones over >= 270 deg: real centre and radius of each boundary) and kept fixed.
       Drift compensation works against these lines. /pp/mode "learned": fitted radii, centre
       shift, cones used, displaced cones, largest bulge.
    11. Clearance guard (`skidpad.guard`, on, every phase): where a confirmed cone that lies within
       `guard_boundary_tol_m` (0.6) of a boundary of the fitted layout is closer than
       `guard_clearance_m` (0.95) to the published path, the points are pushed sideways away from
       it, with a smooth shoulder of +-`guard_spread_m` (1.5 m). On the entry and the untimed first
       laps the clearance is `guard_lap1_margin_m` (0.15) larger. /pp/mode guard_max_m.
       tools/make_skidpad_perturbed.py builds an EUFS skidpad with displaced cones for Gazebo.
"""
from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSHistoryPolicy, QoSReliabilityPolicy, QoSDurabilityPolicy
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped, Point
from eufs_msgs.msg import ConeArrayWithCovariance
from std_msgs.msg import String
try:
    from visualization_msgs.msg import Marker, MarkerArray
    _HAS_VIZ = True
except ImportError:                                    # pragma: no cover
    _HAS_VIZ = False


# ============================================================ pure geometry (no ROS)
@dataclass
class SkidpadConfig:
    path_radius: float = 9.125
    inner_radius: float = 7.625
    outer_radius: float = 10.625
    centre_distance: float = 18.25
    lane_half_width: float = 1.5        # entry/exit lane 3 m wide (EUFS places its orange cones at 1.64)
    gate_half_width: float = 1.78       # timing-line (big orange) cones, lateral offset at the crossing
    laps_per_side: int = 2
    first_side: str = "right"           # which circle is driven first
    start_to_centre: float = 15.0       # car's first pose -> crossing point [m]
    entry_length: float = 30.0
    exit_length: float = 40.0           # reference length after the crossing (the path is cut at the stop point)
    line: str = "inner"                 # "inner": drive close to the inner cones (smaller radius, faster) | "centre"
    inner_clearance: float = 1.0        # [m] inner cone centre -> car centre on the "inner" line (car half width ~0.75 + cone ~0.11 + cone placement +-0.12)
    blend_length: float = 8.0           # [m] cosine blend of the lateral offset around each crossing / turn-in
    stop_end: float = 25.0              # [m] after the crossing: end of the stop area if its end cones are not seen
    stop_target_back: float = 2.5       # [m] aim to stop this far before the end cones (middle of the 5 m area)
    stop_decel: float = 0.8             # [m/s^2] braking profile the published path length asks the controller for
    overrun: float = 4.0                # [m] (3.2 stopped at 19.3 m in Gazebo, target 18.5 m) the car rolls this far past the end of the published path: the
                                        # controller keeps >= ~2.8 m/s while it has a path (its cap sqrt(5 * path_ahead)
                                        # with path_ahead > 1.5 m), drops a path with < 3 m ahead, then coasts at 1.2 m/s^2
    ctrl_min_ahead: float = 3.0         # [m] controller drops a planner path with less than this ahead (path_reference.py)
    stop_area_length: float = 5.0       # [m] stop area = last 5 m before the end cones (FS DV skidpad, max 5 m)
    drift_comp: bool = True             # shift the circle line inward by the car's measured outward drift
    drift_comp_max: float = 0.7         # [m] at most this much (Gazebo run 27 Nov: car 0.8-1.0 m outside the line)
    min_plan_clearance: float = 0.3     # [m] the shifted line never comes closer than this to inner cone centres
    drift_gain: float = 0.03            # EMA weight per tick of the radial drift estimate
    exit_blend_shift: float = 4.0       # [m] the last circle -> exit blend is centred this far AFTER the crossing
    cone_aware: bool = True             # line radius from the mapped inner cones (real cones scatter +-0.12 m)
    drift_target_margin: float = 0.15   # [m] compensate towards line radius + this (the integral overshoots inward;
                                        # Gazebo 27 Nov: car at R 8.46 m touched an inner cone placed at R 7.49 m)
    # teach & repeat: the untimed first lap of each circle maps the real cones, the timed second
    # lap drives a line built from them (no assumption that the cones sit exactly on the rule circles)
    learn: bool = True
    learn_min_cones: int = 8            # inner cones needed on a circle to learn it
    learn_min_arc_deg: float = 270.0    # and their angular coverage
    lap2_clearance: float = 1.0         # [m] inner cone centre -> car centre on the learned line
    outer_clearance: float = 1.0        # [m] outer cone centre -> car centre (limits outward bulges)
    bulge_curv: float = 0.05            # [1/m] extra curvature allowed where the line bends around a displaced cone
    displaced_tol: float = 0.12         # [m] a cone further than this from its fitted circle counts as displaced
    # clearance guard on every published point (all phases): push the path away from any mapped cone
    guard: bool = True
    guard_clearance: float = 0.95       # [m] cone centre -> path, everywhere
    guard_lap1_margin: float = 0.15     # [m] extra guard clearance on the untimed first laps (and the entry):
                                        # time does not count there and the cones are not confirmed yet
    confirm_obs: int = 3                # a mapped cone counts for the line, the guard, learning and the stop row only once
                                        # seen this many times (perception false positives are seen once or twice)
    guard_boundary_tol: float = 0.6     # [m] and lie this close to a boundary of the fitted layout
    guard_spread: float = 1.5           # [m] half-length of the smooth shoulder around a guard push
    horizon: float = 20.0
    step: float = 0.5
    merge_radius: float = 0.5
    lock_min_cones: int = 12
    lock_rms: float = 0.25
    lock_min_per_circle: int = 4        # inliers on EACH circle
    lock_min_arc_deg: float = 60.0      # angular coverage of the inliers on EACH circle
    lock_sigma_xy: float = 0.05         # [m] 1-sigma position uncertainty from (J^T J)^-1
    lock_sigma_deg: float = 0.3         # [deg] 1-sigma yaw uncertainty
    lock_stable_fits: int = 3           # consecutive fits agreeing within 0.05 m / 0.3 deg
    provisional_sigma_xy: float = 0.15  # [m] weaker bound to use an unlocked fit for the path
    provisional_sigma_deg: float = 1.0
    colour_mode: str = "auto"           # auto | normal | swapped | off
    colour_penalty: float = 0.6         # [m] added to a boundary of the wrong colour (soft)
    fit_radius: float = 35.0            # only cones within this distance of the crossing


def _rot(th):
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s], [s, c]])


class SkidpadPlanner:
    """Layout frame: origin = crossing point, +x = driving direction entry -> exit, +y = left.
    The first circle is centred at (0, -h) when it is the right one (clockwise), h = D / 2."""

    def __init__(self, cfg: SkidpadConfig | None = None):
        self.cfg = c = cfg or SkidpadConfig()
        self.h = c.centre_distance / 2.0
        sgn = -1.0 if c.first_side == "right" else 1.0      # first circle's centre side
        self.centres = np.array([[0.0, sgn * self.h], [0.0, -sgn * self.h]])
        self.ref, self.ref_s, self.phase_bounds = self._build_reference()
        # memory: position, kind (0 unknown-colour circle cone, 1 orange, 2 blue, 3 yellow) and
        # colour votes (blue, yellow) so that one wrong colour does not flip a cone
        self.mem = np.zeros((0, 2)); self.mem_kind = np.zeros(0, int); self.mem_votes = np.zeros((0, 2))
        # expected colour per boundary [first inner, first outer, second inner, second outer] for
        # blue-left / yellow-right: on a clockwise circle the inner edge is on the car's right
        exp = []
        for ctr in self.centres:
            cw = ctr[1] < 0
            exp += [3, 2] if cw else [2, 3]
        self.exp_normal = np.array(exp)
        self.colour_conv = {"normal": 1, "swapped": -1}.get(self.cfg.colour_mode, 0)
        self.colour_frac = float("nan")
        self.history = []                # recent consistent fits (for the stability test)
        self.lock_checks = {}
        self.sigma = (float("nan"), float("nan"))
        self.arcs = (0.0, 0.0)
        self.pose = None                 # (tx, ty, th): layout -> map
        self.locked = False
        self.rms = float("nan")
        self.n_used = 0
        self.s = None
        self.prior = None
        self.consistent = False
        self.n_disagree = 0
        self.stop_end = c.stop_end           # [m after the crossing] end of the stop area (end cones)
        self.stop_end_seen = False
        self.stopped_at = None               # [m after the crossing] where the car came to rest
        self.speed = 0.0
        self._last = None                    # (x, y, t) for the speed estimate
        self._still = 0.0
        self.mem_n = np.zeros(0)             # observations merged into each memory cone (running mean)
        self.learned = [None, None]          # per circle: model built after its first lap (teach & repeat)
        self.learn_tried = [False, False]
        self.live = [None, None]               # first lap: line from the cones mapped so far (rebuilt every few ticks)
        self.live_tick = 0
        self.guard_max = 0.0                 # [m] largest push of the clearance guard in the last plan
        self.drift = [0.0, 0.0]              # [m] car's mean outward offset from the line, per circle (EMA)
        self.comp = [0.0, 0.0]               # [m] inward shift applied, per circle

    # ---------------------------------------------------------------- reference
    def _build_reference(self):
        c, R, ds = self.cfg, self.cfg.path_radius, 0.05
        parts, names = [], []
        x = np.arange(-c.entry_length, 0.0, ds)
        parts.append(np.c_[x, np.zeros_like(x)]); names.append("entry")
        for k, (cx, cy) in enumerate(self.centres):
            turn = -1.0 if cy < 0 else 1.0               # centre on the right -> clockwise
            phi = np.arange(0.0, 2 * math.pi * c.laps_per_side, ds / R)
            # start at the crossing heading +x: point = centre + R * (sin(phi), -turn*cos(phi)) * ...
            px = R * np.sin(phi)
            py = cy - turn * R * np.cos(phi)
            for lap in range(c.laps_per_side):
                m = (phi >= 2 * math.pi * lap) & (phi < 2 * math.pi * (lap + 1))
                parts.append(np.c_[px[m], py[m]])
                side = "right" if cy < 0 else "left"
                names.append(f"{side} {lap + 1}")
        x = np.arange(0.0, c.exit_length + ds, ds)
        parts.append(np.c_[x, np.zeros_like(x)]); names.append("exit")
        ref = np.vstack(parts)
        starts, i = [], 0
        for p in parts:
            starts.append(i); i += len(p)
        if c.line == "inner":
            ref = self._inner_line(ref, starts, names)
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(ref, axis=0), axis=1))]
        bounds = [(s[i0], n) for i0, n in zip(starts, names)]
        return ref, s, bounds

    def _inner_line(self, ref, starts, names):
        """Shift the centre line towards the inner cones: on a circle the car drives at radius
        inner_radius + inner_clearance instead of the track middle (lap time ~ sqrt(R) when grip
        limits the speed). The signed lateral offset (+ = left of the driving direction) is
        -d on the clockwise (right) circle and +d on the counter-clockwise (left) circle,
        d = path_radius - (inner_radius + inner_clearance); it changes with a cosine blend of
        blend_length centred on the crossing: entry 0 -> -d, right -> left -d -> +d, left -> exit
        +d -> 0 (for first_side "left" the signs swap)."""
        c = self.cfg
        d = c.path_radius - (c.inner_radius + c.inner_clearance)
        if d <= 0:
            return ref
        seg = np.linalg.norm(np.diff(ref, axis=0), axis=1)
        s = np.r_[0.0, np.cumsum(seg)]
        # offset value on each part
        val = []
        for n in names:
            if n in ("entry", "exit"):
                val.append(0.0)
            else:
                val.append(-d if n.startswith("right") else d)
        e = np.zeros(len(ref))
        for k, i0 in enumerate(starts):
            i1 = starts[k + 1] if k + 1 < len(starts) else len(ref)
            e[i0:i1] = val[k]
        # blends at every change of value (at the crossing, where both values meet)
        L = c.blend_length
        for k in range(1, len(starts)):
            a, b = val[k - 1], val[k]
            if a == b:
                continue
            s0 = s[starts[k]]
            if names[k] == "exit":
                # leaving the last circle the car drifts outward (to its right): keep the line on the
                # circle's side through the crossing and straighten it only after (Gazebo 27 Nov: the
                # right gate cone at the crossing was touched twice on the exit)
                s0 = s0 + c.exit_blend_shift
            m = np.abs(s - s0) < L / 2
            w = 0.5 * (1 - np.cos(np.pi * (s[m] - (s0 - L / 2)) / L))
            e[m] = a + (b - a) * w
        T = np.gradient(ref, axis=0)
        T /= np.maximum(np.linalg.norm(T, axis=1)[:, None], 1e-9)
        N = np.c_[-T[:, 1], T[:, 0]]
        return ref + e[:, None] * N

    def phase(self, s):
        name = self.phase_bounds[0][1]
        if s is None:
            return name
        for s0, n in self.phase_bounds:
            if s >= s0 - 1e-6:
                name = n
        return name

    # ---------------------------------------------------------------- memory
    def add_cones(self, blue=(), yellow=(), unknown=(), orange=()):
        for pts, kind in ((blue, 2), (yellow, 3), (unknown, 0), (orange, 1)):
            P = np.asarray(pts, float).reshape(-1, 2)
            if not len(P):
                continue
            if len(self.mem):
                d, i = cKDTree(self.mem).query(P)
                hit = d < self.cfg.merge_radius
                for j in np.unique(i[hit]):
                    # running mean of every observation (capped, so a moved cone is followed slowly):
                    # the map gets more precise each time the cone is seen, e.g. on the first lap
                    obs = P[hit & (i == j)]
                    self.mem_n[j] = min(self.mem_n[j] + len(obs), 200)
                    self.mem[j] += (obs.mean(0) - self.mem[j]) * len(obs) / self.mem_n[j]
                    if kind in (2, 3):
                        self.mem_votes[j, kind - 2] += 1
                    elif kind == 1:
                        self.mem_kind[j] = 1
                P = P[~hit]
            if len(P):
                self.mem = np.vstack([self.mem, P])
                self.mem_kind = np.r_[self.mem_kind, np.full(len(P), kind)]
                self.mem_n = np.r_[self.mem_n, np.ones(len(P))]
                v = np.zeros((len(P), 2))
                if kind in (2, 3):
                    v[:, kind - 2] = 1
                self.mem_votes = np.vstack([self.mem_votes, v])
        circ = self.mem_kind != 1
        col = np.where(self.mem_votes[:, 0] > self.mem_votes[:, 1], 2,
                       np.where(self.mem_votes[:, 1] > self.mem_votes[:, 0], 3, 0))
        self.mem_kind = np.where(circ, col, 1)

    # ---------------------------------------------------------------- fit
    def _boundary_dist(self, Q):
        """|distance| of layout-frame points to the 4 boundaries [1st inner, 1st outer, 2nd inner, 2nd outer]."""
        d1 = np.linalg.norm(Q - self.centres[0], axis=1)
        d2 = np.linalg.norm(Q - self.centres[1], axis=1)
        ri, ro = self.cfg.inner_radius, self.cfg.outer_radius
        return np.abs(np.c_[d1 - ri, d1 - ro, d2 - ri, d2 - ro])

    def _residuals(self, params, P, K, use_colour=True):
        tx, ty, th = params
        Q = (P - [tx, ty]) @ _rot(th)                     # map -> layout (R^T applied on the right)
        r = np.empty(len(Q))
        circ = K != 1
        if circ.any():
            B = self._boundary_dist(Q[circ])
            if use_colour and self.colour_conv != 0:
                # soft colour association: a boundary of the wrong colour costs colour_penalty
                k = K[circ]
                exp = self.exp_normal if self.colour_conv > 0 else 5 - self.exp_normal
                wrong = (k[:, None] >= 2) & (k[:, None] != exp[None, :])
                B = B + self.cfg.colour_penalty * wrong
            r[circ] = B.min(axis=1)
        orn = ~circ
        if orn.any():
            q = Q[orn]
            lane = np.abs(np.abs(q[:, 1]) - self.cfg.lane_half_width)
            gate = np.abs(np.abs(q[:, 1]) - self.cfg.gate_half_width)
            r[orn] = np.where(np.abs(q[:, 0]) < 4.0, np.minimum(lane, gate), lane)
        return r

    def _car_agrees(self, pose, car_xy, car_yaw):
        """Is the car where this layout pose says it can be? Before any progress: in the entry
        lane, behind the crossing, heading along it. Once a provisional pose is in use: within
        3 m of the reference near its current arc length, heading along the reference."""
        q = (np.asarray(car_xy, float) - pose[:2]) @ _rot(pose[2])
        if self.s is None:
            dh = abs((car_yaw - pose[2] + math.pi) % (2 * math.pi) - math.pi)
            return -self.cfg.entry_length <= q[0] <= -1.0 and abs(q[1]) <= 3.0 and dh <= math.radians(35)
        lo, hi = np.searchsorted(self.ref_s, [self.s - 3.0, self.s + 8.0])
        hi = max(hi, lo + 2)
        d = np.linalg.norm(self.ref[lo:hi] - q, axis=1)
        i = lo + int(np.argmin(d))
        if d.min() > 3.0:
            return False
        j = min(i + 1, len(self.ref) - 1); i0 = j - 1
        tang = math.atan2(self.ref[j, 1] - self.ref[i0, 1], self.ref[j, 0] - self.ref[i0, 0]) + pose[2]
        return abs((car_yaw - tang + math.pi) % (2 * math.pi) - math.pi) <= math.radians(35)

    def _colour_agreement(self, pose, P, K):
        """Share of coloured inlier cones whose colour matches blue-left/yellow-right at this pose."""
        col = K >= 2
        if col.sum() < 6:
            return float("nan")
        Q = (P[col] - pose[:2]) @ _rot(pose[2])
        B = self._boundary_dist(Q)
        b = B.argmin(axis=1)
        inl = B.min(axis=1) < 0.4
        if inl.sum() < 6:
            return float("nan")
        return float(np.mean(K[col][inl] == self.exp_normal[b[inl]]))

    def _quality(self, pose, P, K):
        """Lock checks: inliers and angular coverage per circle, and the pose covariance
        rms^2 (J^T J)^-1 from a numerical Jacobian of the inlier residuals."""
        c = self.cfg
        circ = K != 1
        Pc, Kc = P[circ], K[circ]
        r = self._residuals(pose, Pc, Kc)
        inl = r < 0.6
        Q = (Pc[inl] - pose[:2]) @ _rot(pose[2])
        B = self._boundary_dist(Q)
        which = B.argmin(axis=1) // 2                     # 0 first circle, 1 second circle
        n_c, arcs = [], []
        for k in (0, 1):
            q = Q[which == k] - self.centres[k]
            n_c.append(int(len(q)))
            if len(q) < 2:
                arcs.append(0.0); continue
            a = np.sort(np.degrees(np.arctan2(q[:, 1], q[:, 0])) % 360.0)
            gaps = np.diff(np.r_[a, a[0] + 360.0])
            arcs.append(float(360.0 - gaps.max()))
        rms = float(np.sqrt(np.mean(r[inl] ** 2))) if inl.any() else float("inf")
        sig_xy, sig_th = float("inf"), float("inf")
        if inl.sum() >= 3:
            J = np.empty((int(inl.sum()), 3))
            for j, e in enumerate((1e-4, 1e-4, 1e-5)):
                dp = np.zeros(3); dp[j] = e
                J[:, j] = (self._residuals(pose + dp, Pc[inl], Kc[inl]) -
                           self._residuals(pose - dp, Pc[inl], Kc[inl])) / (2 * e)
            H = J.T @ J
            if np.linalg.cond(H) < 1e10:
                C = max(rms, 0.05) ** 2 * np.linalg.inv(H)
                sig_xy = float(np.sqrt(np.linalg.eigvalsh(C[:2, :2]).max()))
                sig_th = float(np.degrees(np.sqrt(C[2, 2])))
        return dict(n_in=int(inl.sum()), rms=rms, n_circle=n_c, arcs=arcs, sigma_xy=sig_xy, sigma_deg=sig_th)

    def fit(self, car_xy, car_yaw):
        c = self.cfg
        if not self.locked and not self.consistent:
            # the prior follows the car until a fit agrees with it (the car waits at the start;
            # a stale first odometry message must not fix the prior). Afterwards the search is
            # centred on the provisional pose, not on a prior that moves with the car.
            o = np.asarray(car_xy) + c.start_to_centre * np.array([math.cos(car_yaw), math.sin(car_yaw)])
            self.prior = np.array([o[0], o[1], car_yaw])
        guess = self.pose if (self.locked or self.consistent) else self.prior
        if not len(self.mem):
            self.pose = self.pose if self.locked else self.prior.copy()
            return
        sel = (np.linalg.norm(self.mem - guess[:2], axis=1) < c.fit_radius) & (self.mem_n >= c.confirm_obs)
        P, K = self.mem[sel], self.mem_kind[sel]
        if (K != 1).sum() < 8:                            # too few cones: keep the prior
            self.pose = self.pose if self.locked else self.prior.copy()
            return
        loss = lambda p: np.sum(np.log1p((self._residuals(p, P, K) / 0.3) ** 2))
        if not self.locked:
            # coarse grid around the prior: along +-6 m, lateral +-2 m, yaw +-12 deg
            best, bp = np.inf, guess
            ctr = guess
            ux = np.array([math.cos(ctr[2]), math.sin(ctr[2])])
            uy = np.array([-ux[1], ux[0]])
            if self.consistent:
                best, bp = loss(ctr), ctr
            for da in np.arange(-6.0, 6.01, 1.0):
                for dl in np.arange(-2.0, 2.01, 1.0):
                    for dt in np.radians(np.arange(-12, 12.1, 3.0)):
                        p = np.r_[ctr[:2] + da * ux + dl * uy, ctr[2] + dt]
                        v = loss(p)
                        if v < best:
                            best, bp = v, p
            guess = bp
        res = least_squares(self._residuals, guess, args=(P, K), loss="soft_l1", f_scale=0.3)
        r = self._residuals(res.x, P, K)
        rc = r[K != 1]
        inl = rc < 0.6
        rms = float(np.sqrt(np.mean(rc[inl] ** 2))) if inl.any() else float("inf")
        n_in = int(inl.sum())
        if not self.locked:
            # the figure of eight looks the same rotated by 180 deg; the car decides: it must be
            # in the entry lane (behind the crossing, within 3 m of the line) heading along +x
            best = None
            for th in (res.x[2], res.x[2] + math.pi):
                cand = np.r_[res.x[:2], (th + math.pi) % (2 * math.pi) - math.pi]
                if self._car_agrees(cand, car_xy, car_yaw):
                    best = cand
            if best is None:
                self.n_disagree += 1
                if self.consistent and self.n_disagree > 20:
                    self.consistent, self.s = False, None  # provisional pose lost: start again
                if not self.consistent:
                    self.pose = self.prior.copy()         # fit disagrees with the car: keep waiting
                    self.history = []
                self.rms, self.n_used = rms, n_in         # (a provisional pose is kept)
                return
            self.n_disagree = 0
            if self.colour_conv == 0 or c.colour_mode == "auto":
                # colour convention from the orientation the car chose (blue may be on the right
                # in this stack's SLAM map); used as a soft term only once it is clear
                f = self._colour_agreement(best, P, K)
                self.colour_frac = f
                if c.colour_mode == "auto":
                    self.colour_conv = 1 if f >= 0.8 else (-1 if f <= 0.2 else 0) if f == f else 0
                if self.colour_conv != 0:                 # refine once more with the colour term
                    best = least_squares(self._residuals, best, args=(P, K), loss="soft_l1", f_scale=0.3).x
            qd = self._quality(best, P, K)
            if not (qd["n_in"] >= 8 and qd["sigma_xy"] <= c.provisional_sigma_xy
                    and qd["sigma_deg"] <= c.provisional_sigma_deg):
                # too weakly determined even for provisional use: keep what we had
                if not self.consistent:
                    self.pose = self.prior.copy()
                self.rms, self.n_used = qd["rms"], qd["n_in"]
                return
            self.consistent = True
            self.pose = best
            self.rms, self.n_used = qd["rms"], qd["n_in"]
            self.sigma, self.arcs = (qd["sigma_xy"], qd["sigma_deg"]), tuple(qd["arcs"])
            self.history = (self.history + [best.copy()])[-c.lock_stable_fits:]
            stable = len(self.history) >= c.lock_stable_fits and all(
                np.linalg.norm(h[:2] - best[:2]) <= 0.05 and
                abs((h[2] - best[2] + math.pi) % (2 * math.pi) - math.pi) <= math.radians(0.3)
                for h in self.history)
            self.lock_checks = dict(
                cones=qd["n_in"] >= c.lock_min_cones,
                rms=qd["rms"] <= c.lock_rms,
                both_circles=min(qd["n_circle"]) >= c.lock_min_per_circle,
                coverage=min(qd["arcs"]) >= c.lock_min_arc_deg,
                observable=qd["sigma_xy"] <= c.lock_sigma_xy and qd["sigma_deg"] <= c.lock_sigma_deg,
                stable=bool(stable))
            if all(self.lock_checks.values()):
                self.locked = True
        else:
            dpos = np.linalg.norm(res.x[:2] - self.pose[:2])
            dth = abs((res.x[2] - self.pose[2] + math.pi) % (2 * math.pi) - math.pi)
            if rms <= max(c.lock_rms, 1.2 * self.rms) and dpos < 0.5 and dth < math.radians(3):
                a = 0.2
                th = self.pose[2] + a * ((res.x[2] - self.pose[2] + math.pi) % (2 * math.pi) - math.pi)
                self.pose = np.r_[(1 - a) * self.pose[:2] + a * res.x[:2], th]
                self.rms, self.n_used = 0.8 * self.rms + 0.2 * rms, n_in

    # ---------------------------------------------------------------- stop area
    def update_stop_end(self):
        """End of the stop area = the row of orange cones across the exit lane (EUFS: 21 m after
        the crossing; FS figure: up to 25 m + a stop area of max 5 m). Cones counted: orange,
        more than 8 m after the crossing, inside the lane (|lateral| < lane half width - 0.4 m)."""
        if self.pose is None or not (self.locked or self.consistent) or not len(self.mem):
            return
        orn = (self.mem_kind == 1) & (self.mem_n >= self.cfg.confirm_obs)
        if not orn.any():
            return
        q = self.to_layout(self.mem[orn])
        m = (q[:, 0] > 8.0) & (q[:, 0] < self.cfg.exit_length) & (np.abs(q[:, 1]) < self.cfg.lane_half_width - 0.4)
        if m.any():
            self.stop_end = float(np.median(q[m, 0]))
            self.stop_end_seen = True

    def s_target(self):
        """arc length where the car should come to rest (middle of the stop area)"""
        return self.phase_bounds[-1][0] + max(self.stop_end - self.cfg.stop_target_back, 1.0)

    def s_stop(self):
        """arc length where the published path ends: overrun before the target"""
        return self.s_target() - self.cfg.overrun

    def brake_length(self):
        """Published path length on the exit that makes the controller follow a braking profile.
        The controller caps its speed at sqrt(2 * 2.5 * path_ahead), path_ahead = length minus its
        look-ahead (min(4 m, half the length)). Wanted speed at distance d to the target:
        v(d) = sqrt(v_end^2 + 2 * stop_decel * (d - overrun)), v_end = 2.8 m/s (the lowest speed the
        controller holds on a path), so the car reaches the end of the path at about that speed.
        Inverting the cap: length = 4 + v^2/5 (v^2/5 >= 4) else 0.4 v^2."""
        c = self.cfg
        d = self.s_target() - self.s
        v2 = 2.8 ** 2 + 2 * c.stop_decel * max(d - c.overrun, 0.0)
        L = 4.0 + v2 / 5.0 if v2 / 5.0 >= 4.0 else 0.4 * v2
        return max(L, c.ctrl_min_ahead + 0.05)

    def track_speed(self, car_xy, t):
        if self._last is not None:
            dt = t - self._last[2]
            if dt >= 0.2:
                self.speed = math.hypot(car_xy[0] - self._last[0], car_xy[1] - self._last[1]) / dt
                self._last = (car_xy[0], car_xy[1], t)
                if self.phase(self.s) == "exit" and self.speed < 0.15:
                    self._still += dt
                    if self._still >= 1.0 and self.stopped_at is None:
                        self.stopped_at = float(self.to_layout(np.asarray(car_xy, float)[None])[0][0])
                else:
                    self._still = 0.0
        else:
            self._last = (car_xy[0], car_xy[1], t)

    # ---------------------------------------------------------------- path
    def to_map(self, Q):
        tx, ty, th = self.pose
        return np.asarray(Q) @ _rot(th).T + [tx, ty]

    def to_layout(self, P):
        tx, ty, th = self.pose
        return (np.asarray(P) - [tx, ty]) @ _rot(th)

    def plan(self, car_xy, car_yaw):
        """Returns the path (N,2) in map frame starting after the car, or empty."""
        self.fit(car_xy, car_yaw)
        if not self.locked and not self.consistent:
            # no fit that agrees with the car yet: straight ahead along its heading (entry lane)
            self.s = None
            u = np.arange(self.cfg.step, self.cfg.horizon + 1e-9, self.cfg.step)
            return np.asarray(car_xy, float) + u[:, None] * np.array([math.cos(car_yaw), math.sin(car_yaw)])
        q = self.to_layout(np.asarray(car_xy, float)[None])[0]
        # (a consistent but not yet locked fit is used provisionally: on the entry line it only
        #  shifts the straight a little, and it keeps being refitted every tick until it locks)
        if self.s is None:
            d = np.linalg.norm(self.ref - q, axis=1)
            entry = self.ref_s <= self.phase_bounds[1][0]  # first pick: on the entry line
            i = int(np.argmin(np.where(entry, d, np.inf)))
            self.s = float(self.ref_s[i])
        lo, hi = np.searchsorted(self.ref_s, [self.s - 1.0, self.s + 6.0])
        hi = max(hi, lo + 2)
        i = lo + int(np.argmin(np.linalg.norm(self.ref[lo:hi] - q, axis=1)))
        self.s = max(self.s, float(self.ref_s[i]))
        self.update_stop_end()
        ph = self.phase(self.s)
        if self.cfg.learn:
            k = self._circle_of(ph)
            if k is not None and ph.endswith(" 2") and not self.learn_tried[k]:
                # timed lap starts: build the line once from everything mapped on the first lap and keep it
                self.learn_tried[k] = True
                self.learned[k] = self.learn_circle(k) or self.live[k]
            # first lap (and the entry / change-over just before it): follow the cones seen so far
            self.live_tick += 1
            if self.live_tick % 5 == 0:
                for kk in (0, 1):
                    if self.learned[kk] is None:
                        self.live[kk] = self.learn_circle(kk, live=True)
        s_end = min(self.s_stop(), self.ref_s[-1])
        if self.s >= self.phase_bounds[-1][0] - 2.0:             # exit: path length = braking profile
            s_end = min(s_end, self.s + self.brake_length())
        u = np.arange(self.s + self.cfg.step, min(self.s + self.cfg.horizon, s_end) + 1e-9, self.cfg.step)
        if len(u) and s_end - u[-1] > 1e-6 and s_end <= self.s + self.cfg.horizon:
            u = np.r_[u, s_end]                            # end exactly at the stop point
        if len(u) == 0:
            return np.zeros((0, 2))
        Q = np.c_[np.interp(u, self.ref_s, self.ref[:, 0]), np.interp(u, self.ref_s, self.ref[:, 1])]
        shift = None
        if self.cfg.drift_comp or self.cfg.cone_aware or self.cfg.learn:
            Q = self._compensate(q, u, Q)
            shift = self.comp_shift
        if self.cfg.guard:
            # the guard keeps the clearance of the LINE; the drift compensation is added afterwards on
            # purpose (the car drives that much outside the published path), bounded by min_plan_clearance
            Q = self._guard(Q)
        if shift is not None:
            Q = Q + shift
        return self.to_map(Q)

    # ---------------------------------------------------------------- teach & repeat
    @staticmethod
    def _fit_circle(P, c0, r0):
        """robust circle fit (centre, radius); soft-L1 so a few displaced cones do not pull it"""
        def res(p):
            return np.linalg.norm(P - p[:2], axis=1) - p[2]
        sol = least_squares(res, np.r_[c0, r0], loss="soft_l1", f_scale=0.05)
        return sol.x[:2], float(sol.x[2]), res(sol.x)

    def learn_circle(self, k, live=False):
        """After the first (untimed) lap of circle k: fit the inner and outer cones as they really are
        (centre and radius of each boundary, not the rule values) and build the timed-lap line in
        polar form about the fitted inner centre:
          r(theta) = max(r_inner_fit + lap2_clearance,
                         max over inner cones i of [r_i + lap2_clearance - a * (R * dtheta_i)^2])
        i.e. the tight circle, bent outward around every inner cone that sits further out, with a
        parabolic shoulder whose curvature is bulge_curv (a = bulge_curv / 2). Outer cones cap it
        the same way (r <= r_j - outer_clearance + a * (...)^2); where both cannot hold the line
        takes the middle. Returns None (keep the lap-1 line) if the circle is not mapped well."""
        c = self.cfg
        if self.pose is None or not len(self.mem):
            return None
        P = self.to_layout(self.mem[(self.mem_kind != 1) & (self.mem_n >= c.confirm_obs)])
        d = np.linalg.norm(P - self.centres[k], axis=1)
        Pin = P[np.abs(d - c.inner_radius) < 0.6]
        Pout = P[np.abs(d - c.outer_radius) < 0.6]
        if len(Pin):
            a_in = np.sort(np.degrees(np.arctan2(*(Pin - self.centres[k]).T[::-1])) % 360)
            cover = 360.0 - np.max(np.diff(np.r_[a_in, a_in[0] + 360])) if len(a_in) > 1 else 0.0
        else:
            cover = 0.0
        if len(Pin) >= c.learn_min_cones and cover >= c.learn_min_arc_deg:
            ci, ri, res_in = self._fit_circle(Pin, self.centres[k], c.inner_radius)
            fitted = True
        elif live:
            # first lap, circle not fully seen yet: base circle = the rule circle of the fitted layout,
            # every cone mapped so far still bends (inner) or caps (outer) the line locally
            ci, ri = self.centres[k].copy(), c.inner_radius
            res_in = np.linalg.norm(Pin - ci, axis=1) - ri
            fitted = False
        else:
            return None
        if fitted and len(Pout) >= 6:
            co, ro, res_out = self._fit_circle(Pout, self.centres[k], c.outer_radius)
        else:
            co, ro = ci, c.outer_radius + (ri - c.inner_radius)
            res_out = np.linalg.norm(Pout - co, axis=1) - ro if len(Pout) else np.zeros(0)
        th = np.linspace(-math.pi, math.pi, 721)[:-1]
        R0 = ri + c.lap2_clearance
        a = c.bulge_curv / 2.0
        vin = Pin - ci
        t_in, r_in = np.arctan2(vin[:, 1], vin[:, 0]), np.linalg.norm(vin, axis=1)
        dth = np.abs((th[:, None] - t_in[None, :] + math.pi) % (2 * math.pi) - math.pi)
        lo = np.maximum(R0, np.max(r_in[None, :] + c.lap2_clearance - a * (R0 * dth) ** 2, axis=1))
        hi = np.full_like(th, np.inf)
        if len(Pout):
            vo = Pout - ci
            t_o, r_o = np.arctan2(vo[:, 1], vo[:, 0]), np.linalg.norm(vo, axis=1)
            dto = np.abs((th[:, None] - t_o[None, :] + math.pi) % (2 * math.pi) - math.pi)
            hi = np.min(r_o[None, :] - c.outer_clearance + a * (R0 * dto) ** 2, axis=1)
        r = np.where(lo <= hi, lo, 0.5 * (lo + hi))
        n_disp_in = int(np.sum(np.abs(res_in) > c.displaced_tol))
        n_disp_out = int(np.sum(np.abs(res_out) > c.displaced_tol)) if len(res_out) else 0
        return dict(centre=ci, r_inner=ri, centre_out=co, r_outer=ro, theta=th, r=r,
                    n_inner=int(len(Pin)), n_outer=int(len(Pout)), displaced=n_disp_in + n_disp_out,
                    centre_shift=float(np.linalg.norm(ci - self.centres[k])), fitted=fitted, cover_deg=float(cover),
                    bulge_max=float(r.max() - R0), squeezed=int(np.sum(lo > hi)))

    def _learned_radius(self, L, theta):
        return float(np.interp((theta + math.pi) % (2 * math.pi) - math.pi, L["theta"], L["r"], period=2 * math.pi))

    def _guard(self, Q):
        """Clearance guard on the published points: where a mapped cone (any colour, any phase) is
        closer than guard_clearance, move the points sideways (along the path normal) away from it,
        spread smoothly over ~3 m so the path stays drivable. Catches single displaced cones that
        the circle model does not, e.g. at the crossing, in the entry and the exit lane."""
        c = self.cfg
        self.guard_max = 0.0
        if len(Q) < 3 or not len(self.mem):
            return Q
        ph = self.phase(self.s) if self.s is not None else "entry"
        gc = c.guard_clearance + (c.guard_lap1_margin if (ph == "entry" or ph.endswith(" 1")) else 0.0)
        # only cones that are real and belong to the layout: seen >= confirm_obs times and within
        # guard_boundary_tol of a boundary of the fitted layout (a cone a little out of place is;
        # perception false positives and doubled SLAM cones elsewhere in the area are not)
        ok = self.mem_n >= c.confirm_obs
        if self.pose is not None:
            ok &= self._residuals(self.pose, self.mem, self.mem_kind, use_colour=False) < c.guard_boundary_tol
        if not ok.any():
            return Q
        C = self.to_layout(self.mem[ok])
        tree = cKDTree(C)
        out = Q.copy()
        T = np.gradient(Q, axis=0)                      # directions of the unguarded line, kept for both
        T /= np.maximum(np.linalg.norm(T, axis=1)[:, None], 1e-9)   # passes (no feedback from its own pushes)
        N = np.c_[-T[:, 1], T[:, 0]]
        n = max(int(round(c.guard_spread / c.step)), 1)          # +-guard_spread raised-cosine shoulder
        ker = 0.5 * (1 + np.cos(np.linspace(-math.pi, math.pi, 2 * n + 1)))
        spread = lambda x: np.maximum(np.convolve(x, ker, "full")[n:n + len(x)], x)   # same length, also for short paths
        total = np.zeros(len(out))
        for _ in range(2):
            ep, en = np.zeros(len(out)), np.zeros(len(out))       # push to the left / right: the largest need
            for j, idx in enumerate(tree.query_ball_point(out, gc)):
                for i in idx:
                    v = out[j] - C[i]
                    side = float(v @ N[j])
                    need = math.sqrt(max(gc ** 2 - float(v @ T[j]) ** 2, 0.0)) - abs(side)
                    if need <= 0.0:
                        continue
                    if side >= 0.0:
                        ep[j] = max(ep[j], need)
                    else:
                        en[j] = max(en[j], need)
            if not (ep.any() or en.any()):
                break
            pos = np.minimum(spread(ep), ep.max()) if ep.any() else ep
            neg = np.minimum(spread(en), en.max()) if en.any() else en
            step = pos - neg                                      # cones on both sides: the pushes cancel
            total = np.clip(total + step, -gc, gc)
            out = Q + total[:, None] * N
        self.guard_max = float(np.max(np.abs(total)))
        d = np.diff(out, axis=0)
        turn = np.abs((np.diff(np.arctan2(d[:, 1], d[:, 0])) + math.pi) % (2 * math.pi) - math.pi)
        if len(turn) and np.degrees(turn.max()) > 30.0:   # never publish a kinked path: keep the line as it was
            self.guard_max = -self.guard_max                # reported negative = guard result rejected
            return Q
        return out

    def _circle_of(self, name):
        """index of the circle a phase name drives (0 = first, 1 = second), or None"""
        if name in ("entry", "exit"):
            return None
        first = self.cfg.first_side
        return 0 if name.startswith(first) else 1

    def _inner_cones(self, k):
        """(angle, radius) about circle k's centre of the mapped cones on its inner boundary"""
        if self.pose is None or not len(self.mem):
            return np.zeros(0), np.zeros(0)
        P = self.to_layout(self.mem[(self.mem_kind != 1) & (self.mem_n >= self.cfg.confirm_obs)])
        v = P - self.centres[k]
        r = np.linalg.norm(v, axis=1)
        m = np.abs(r - self.cfg.inner_radius) < 0.45
        return np.arctan2(v[m, 1], v[m, 0]), r[m]

    def _line_radius(self, k, theta, R_line, ang, rad):
        """wanted radius at angle theta: the nominal line, raised where a mapped inner cone within
        +-15 deg sits further out than inner_radius (keeps inner_clearance to the REAL cones)"""
        if not len(rad):
            return R_line
        dth = np.abs((ang - theta + np.pi) % (2 * np.pi) - np.pi)
        near = dth < np.radians(15)
        if not near.any():
            return R_line
        return max(R_line, float(rad[near].max()) + self.cfg.inner_clearance)

    def _compensate(self, q, u, Q):
        """1. Cone-aware radius: on each circle the line keeps inner_clearance to the mapped inner cones
        (the EUFS skidpad's inner cones sit at R 7.49-7.74 m, not exactly 7.625 m).
        2. Drift compensation: the controller settles outside a constant-radius path (0.8-1.0 m in the
        27 Nov Gazebo runs). Measure the car's radial offset from that line on each circle (EMA) and
        publish the circle shifted inward by an integrated amount, so the CAR ends up on the line.
        Bounded by drift_comp_max and by min_plan_clearance to the inner cone centres. Both are faded
        out near the crossings so entry, change-over and exit stay as planned."""
        c = self.cfg
        R_line = c.inner_radius + c.inner_clearance if c.line == "inner" else c.path_radius
        k = self._circle_of(self.phase(self.s))
        crossings = np.array([b[0] for b in self.phase_bounds[1:]])
        cones = {kk: self._inner_cones(kk) if c.cone_aware else (np.zeros(0), np.zeros(0)) for kk in (0, 1)}
        if c.drift_comp and k is not None:
            if self.comp[k] == 0.0 and self.comp[1 - k] > 0.0:
                self.comp[k] = self.comp[1 - k]       # same controller, same drift: start from the other circle's shift
            if np.min(np.abs(crossings - self.s)) > 1.5 * c.blend_length:
                Lk = self.learned[k] or self.live[k]
                if Lk is not None:                     # measure against the line built from the cones
                    v = q - Lk["centre"]
                    R_here = self._learned_radius(Lk, math.atan2(v[1], v[0]))
                else:
                    v = q - self.centres[k]
                    R_here = self._line_radius(k, math.atan2(v[1], v[0]), R_line, *cones[k])
                err = float(np.linalg.norm(v) - R_here - c.drift_target_margin)   # + = car outside
                if abs(err) < 2.0:
                    self.drift[k] += c.drift_gain * (err - self.drift[k])
                    cap = min(c.drift_comp_max, max(R_line - c.inner_radius - c.min_plan_clearance, 0.0))
                    # integral action: the shift grows while the car is still outside the line
                    self.comp[k] = float(np.clip(self.comp[k] + 0.02 * self.drift[k], 0.0, cap))
        out = Q.copy()
        self.comp_shift = np.zeros_like(Q)        # the drift-compensation part, added after the guard
        for j, sj in enumerate(u):
            kj = self._circle_of(self.phase(sj))
            if kj is None:
                continue
            # fade: none within 0.75 blend of a crossing, full beyond 1.5 blend (the car needs time to move out)
            w = float(np.clip((np.min(np.abs(crossings - sj)) - 0.75 * c.blend_length) / (0.75 * c.blend_length), 0.0, 1.0))
            if w <= 0:
                continue
            comp = self.comp[kj] if c.drift_comp else 0.0
            Lk = self.learned[kj] or self.live[kj]
            if Lk is not None:
                # the line built from the mapped cones (timed lap: frozen from the first lap), blended in from the template
                v = Q[j] - Lk["centre"]
                r = max(np.linalg.norm(v), 1e-9)
                target = Lk["centre"] + v / r * self._learned_radius(Lk, math.atan2(v[1], v[0]))
                out[j] = Q[j] + w * (target - Q[j])
                self.comp_shift[j] = -w * comp * v / r
                continue
            v = Q[j] - self.centres[kj]
            r = max(np.linalg.norm(v), 1e-9)
            R_here = self._line_radius(kj, math.atan2(v[1], v[0]), R_line, *cones[kj])
            out[j] = self.centres[kj] + v / r * (r + w * (R_here - R_line))
            self.comp_shift[j] = -w * comp * v / r
        return out

    def info(self):
        ph = self.phase(self.s) if self.s is not None else "entry"
        names = [n for _, n in self.phase_bounds]
        if ph == "exit" and self.stopped_at is not None:
            ph_out = "stopped"
        else:
            ph_out = ph
        return dict(mode="SKIDPAD", phase=ph_out, lap=names.index(ph) if ph in names else 0,
                    locked=bool(self.locked), layout=("locked" if self.locked else
                                                      "provisional" if self.consistent else "none (straight ahead)"), fit_rms_m=round(float(self.rms), 3) if np.isfinite(self.rms) else None,
                    cones_used=int(self.n_used), cones_in_memory=int(len(self.mem)),
                    s_m=round(float(self.s or 0.0), 2), total_m=round(float(self.ref_s[-1]), 1),
                    pose=[round(float(v), 3) for v in self.pose] if self.pose is not None else None,
                    sigma_xy_m=round(self.sigma[0], 4) if np.isfinite(self.sigma[0]) else None,
                    sigma_yaw_deg=round(self.sigma[1], 3) if np.isfinite(self.sigma[1]) else None,
                    arc_deg=[round(a) for a in self.arcs],
                    colour={1: "normal", -1: "swapped", 0: "unused"}[self.colour_conv],
                    line=self.cfg.line, line_radius_m=round(self.cfg.inner_radius + self.cfg.inner_clearance
                                                            if self.cfg.line == "inner" else self.cfg.path_radius, 3),
                    stop_end_m=round(self.stop_end, 2), stop_end_seen=bool(self.stop_end_seen),
                    stop_target_m=round(self.stop_end - self.cfg.stop_target_back, 2),
                    speed_mps=round(float(self.speed), 2),
                    drift_m=[round(float(d), 3) for d in self.drift], comp_m=[round(float(v), 3) for v in self.comp],
                    learned=[None if L is None else dict(r_inner=round(L["r_inner"], 3), r_outer=round(L["r_outer"], 3),
                                                         centre_shift_m=round(L["centre_shift"], 3), cones=L["n_inner"] + L["n_outer"],
                                                         displaced=L["displaced"], bulge_max_m=round(L["bulge_max"], 3))
                             for L in self.learned],
                    guard_max_m=round(self.guard_max, 3),
                    stopped_at_m=None if self.stopped_at is None else round(self.stopped_at, 2),
                    stopped_in_area=None if self.stopped_at is None else bool(
                        self.stop_end - self.cfg.stop_area_length <= self.stopped_at <= self.stop_end),
                    reason="" if self.locked else ("fitting the layout"
                                                   + ("" if self.consistent else " (fit does not match the car's pose yet)")
                                                   + ("; waiting for: " + ", ".join(k for k, v in self.lock_checks.items() if not v)
                                                      if self.lock_checks else "")))

    def circles_map(self, n=90):
        out = []
        for ctr in self.centres:
            for r in (self.cfg.inner_radius, self.cfg.outer_radius):
                a = np.linspace(0, 2 * math.pi, n)
                out.append(self.to_map(ctr + r * np.c_[np.cos(a), np.sin(a)]))
        return out


# ============================================================ ROS node
def _yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class SkidpadNode(Node):
    def __init__(self):
        super().__init__("pp_skidpad_tels")
        dp = self.declare_parameter
        dp("topics.odom_in", "/slam/odom")
        dp("topics.map_in", "/slam/map_cones")
        dp("topics.path_out", "/path_points")
        dp("qos.best_effort", True)
        dp("qos.depth", 50)
        dp("publish.rate_hz", 20.0)
        d = SkidpadConfig()
        for k, v in (("path_radius_m", d.path_radius), ("inner_radius_m", d.inner_radius),
                     ("outer_radius_m", d.outer_radius), ("centre_distance_m", d.centre_distance),
                     ("lane_half_width_m", d.lane_half_width), ("laps_per_side", d.laps_per_side),
                     ("first_side", d.first_side), ("start_to_centre_m", d.start_to_centre),
                     ("entry_length_m", d.entry_length), ("exit_length_m", d.exit_length),
                     ("horizon_m", d.horizon), ("lock_min_cones", d.lock_min_cones),
                     ("lock_rms_m", d.lock_rms), ("gate_half_width_m", d.gate_half_width),
                     ("lock_min_per_circle", d.lock_min_per_circle), ("lock_min_arc_deg", d.lock_min_arc_deg),
                     ("lock_sigma_xy_m", d.lock_sigma_xy), ("lock_sigma_deg", d.lock_sigma_deg),
                     ("lock_stable_fits", d.lock_stable_fits), ("colour_mode", d.colour_mode),
                     ("colour_penalty_m", d.colour_penalty), ("line", d.line),
                     ("inner_clearance_m", d.inner_clearance), ("blend_length_m", d.blend_length),
                     ("stop_end_m", d.stop_end), ("stop_target_back_m", d.stop_target_back),
                     ("stop_decel", d.stop_decel), ("ctrl_min_ahead_m", d.ctrl_min_ahead),
                     ("overrun_m", d.overrun),
                     ("stop_area_length_m", d.stop_area_length), ("drift_comp", d.drift_comp),
                     ("drift_comp_max_m", d.drift_comp_max), ("min_plan_clearance_m", d.min_plan_clearance),
                     ("cone_aware", d.cone_aware), ("exit_blend_shift_m", d.exit_blend_shift),
                     ("learn", d.learn), ("learn_min_cones", d.learn_min_cones),
                     ("learn_min_arc_deg", d.learn_min_arc_deg), ("lap2_clearance_m", d.lap2_clearance),
                     ("outer_clearance_m", d.outer_clearance), ("bulge_curv", d.bulge_curv),
                     ("guard", d.guard), ("guard_clearance_m", d.guard_clearance),
                     ("guard_lap1_margin_m", d.guard_lap1_margin), ("guard_spread_m", d.guard_spread),
                     ("confirm_obs", d.confirm_obs), ("guard_boundary_tol_m", d.guard_boundary_tol)):
            dp("skidpad." + k, v)
        dp("skidpad.use_unknown", True)
        dp("debug.publish", True)
        g = lambda k: self.get_parameter(k).value
        self.cfg = SkidpadConfig(
            path_radius=float(g("skidpad.path_radius_m")), inner_radius=float(g("skidpad.inner_radius_m")),
            outer_radius=float(g("skidpad.outer_radius_m")), centre_distance=float(g("skidpad.centre_distance_m")),
            lane_half_width=float(g("skidpad.lane_half_width_m")), laps_per_side=int(g("skidpad.laps_per_side")),
            first_side=str(g("skidpad.first_side")).strip().lower(),
            start_to_centre=float(g("skidpad.start_to_centre_m")), entry_length=float(g("skidpad.entry_length_m")),
            exit_length=float(g("skidpad.exit_length_m")), horizon=float(g("skidpad.horizon_m")),
            lock_min_cones=int(g("skidpad.lock_min_cones")), lock_rms=float(g("skidpad.lock_rms_m")),
            gate_half_width=float(g("skidpad.gate_half_width_m")),
            lock_min_per_circle=int(g("skidpad.lock_min_per_circle")),
            lock_min_arc_deg=float(g("skidpad.lock_min_arc_deg")),
            lock_sigma_xy=float(g("skidpad.lock_sigma_xy_m")), lock_sigma_deg=float(g("skidpad.lock_sigma_deg")),
            lock_stable_fits=int(g("skidpad.lock_stable_fits")),
            colour_mode=str(g("skidpad.colour_mode")).strip().lower(),
            colour_penalty=float(g("skidpad.colour_penalty_m")),
            line=str(g("skidpad.line")).strip().lower(), inner_clearance=float(g("skidpad.inner_clearance_m")),
            blend_length=float(g("skidpad.blend_length_m")), stop_end=float(g("skidpad.stop_end_m")),
            stop_target_back=float(g("skidpad.stop_target_back_m")), stop_decel=float(g("skidpad.stop_decel")),
            ctrl_min_ahead=float(g("skidpad.ctrl_min_ahead_m")), overrun=float(g("skidpad.overrun_m")),
            stop_area_length=float(g("skidpad.stop_area_length_m")),
            drift_comp=bool(g("skidpad.drift_comp")), drift_comp_max=float(g("skidpad.drift_comp_max_m")),
            min_plan_clearance=float(g("skidpad.min_plan_clearance_m")),
            cone_aware=bool(g("skidpad.cone_aware")), exit_blend_shift=float(g("skidpad.exit_blend_shift_m")),
            learn=bool(g("skidpad.learn")), learn_min_cones=int(g("skidpad.learn_min_cones")),
            learn_min_arc_deg=float(g("skidpad.learn_min_arc_deg")),
            lap2_clearance=float(g("skidpad.lap2_clearance_m")), outer_clearance=float(g("skidpad.outer_clearance_m")),
            bulge_curv=float(g("skidpad.bulge_curv")), guard=bool(g("skidpad.guard")),
            guard_clearance=float(g("skidpad.guard_clearance_m")),
            guard_lap1_margin=float(g("skidpad.guard_lap1_margin_m")), guard_spread=float(g("skidpad.guard_spread_m")),
            confirm_obs=int(g("skidpad.confirm_obs")), guard_boundary_tol=float(g("skidpad.guard_boundary_tol_m")))
        self.use_unknown = bool(g("skidpad.use_unknown"))
        self.planner = SkidpadPlanner(self.cfg)
        qos = QoSProfile(history=QoSHistoryPolicy.KEEP_LAST, depth=int(g("qos.depth")),
                         reliability=QoSReliabilityPolicy.BEST_EFFORT if bool(g("qos.best_effort"))
                         else QoSReliabilityPolicy.RELIABLE, durability=QoSDurabilityPolicy.VOLATILE)
        pub_qos = QoSProfile(history=QoSHistoryPolicy.KEEP_LAST, depth=int(g("qos.depth")),
                             reliability=QoSReliabilityPolicy.BEST_EFFORT, durability=QoSDurabilityPolicy.VOLATILE)
        self.create_subscription(Odometry, str(g("topics.odom_in")), self.cb_odom, qos)
        self.create_subscription(ConeArrayWithCovariance, str(g("topics.map_in")), self.cb_map, qos)
        self.path_pub = self.create_publisher(Path, str(g("topics.path_out")), pub_qos)
        self.dbg = bool(g("debug.publish"))
        if self.dbg:
            dq = QoSProfile(history=QoSHistoryPolicy.KEEP_LAST, depth=5,
                            reliability=QoSReliabilityPolicy.BEST_EFFORT, durability=QoSDurabilityPolicy.VOLATILE)
            self.mode_pub = self.create_publisher(String, "/pp/mode", dq)
            self.marker_pub = self.create_publisher(MarkerArray, "/pp/debug_markers", dq) if _HAS_VIZ else None
        self.lock = threading.Lock()
        self.car = None
        self.new = {"blue": [], "yellow": [], "unknown": [], "orange": []}
        self.n_tick = 0
        self.create_timer(1.0 / max(float(g("publish.rate_hz")), 1e-6), self._tick)
        self.get_logger().info(
            f"skidpad planner: R path {self.cfg.path_radius} m, circles {self.cfg.centre_distance} m apart, "
            f"{self.cfg.laps_per_side} laps per side, {self.cfg.first_side} first, "
            f"crossing assumed {self.cfg.start_to_centre} m ahead of the start pose; line {self.cfg.line}"
            + (f" (R {self.cfg.inner_radius + self.cfg.inner_clearance:.3f} m)" if self.cfg.line == "inner" else "")
            + f"; stop target {self.cfg.stop_target_back} m before the stop-area end cones, braking {self.cfg.stop_decel} m/s^2")
        self._said = set()

    def cb_odom(self, m):
        p = m.pose.pose
        with self.lock:
            self.car = (float(p.position.x), float(p.position.y), _yaw(p.orientation))

    def cb_map(self, m):
        xy = lambda arr: [(c.point.x, c.point.y) for c in arr]
        unk = xy(getattr(m, "unknown_color_cones", [])) if self.use_unknown else []
        with self.lock:
            self.new["blue"] += xy(m.blue_cones)
            self.new["yellow"] += xy(m.yellow_cones)
            self.new["unknown"] += unk
            self.new["orange"] += xy(m.orange_cones) + xy(getattr(m, "big_orange_cones", []))

    def _tick(self):
        with self.lock:
            car = self.car
            new = self.new
            self.new = {"blue": [], "yellow": [], "unknown": [], "orange": []}
        if car is None:
            return
        self.planner.add_cones(**new)
        path = self.planner.plan(car[:2], car[2])
        self.planner.track_speed(car[:2], self.get_clock().now().nanoseconds * 1e-9)
        pl = self.planner
        if pl.stop_end_seen and "end" not in self._said:
            self._said.add("end")
            self.get_logger().info(f"skidpad: stop-area end cones at {pl.stop_end:.2f} m after the crossing; "
                                   f"stop target {pl.stop_end - self.cfg.stop_target_back:.2f} m")
        if pl.stopped_at is not None and "stop" not in self._said:
            self._said.add("stop")
            lo = pl.stop_end - self.cfg.stop_area_length
            ok = lo <= pl.stopped_at <= pl.stop_end
            self.get_logger().info(f"skidpad: stopped at {pl.stopped_at:.2f} m after the crossing "
                                   f"(stop area {lo:.1f}-{pl.stop_end:.1f} m): {'INSIDE' if ok else 'OUTSIDE'} the stop area")
        self._publish(car, path)
        self.n_tick += 1
        if self.dbg and self.n_tick % 2 == 0:
            self._publish_debug()

    def _publish(self, car, path):
        msg = Path()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "map"
        for x, y in [car[:2]] + [tuple(p) for p in path]:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = float(x), float(y), 0.0
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self.path_pub.publish(msg)

    def _publish_debug(self):
        info = self.planner.info()
        s = String(); s.data = json.dumps(info); self.mode_pub.publish(s)
        if self.marker_pub is None:
            return
        stamp = self.get_clock().now().to_msg()
        arr = MarkerArray()
        clr = Marker(); clr.header.frame_id = "map"; clr.header.stamp = stamp; clr.action = Marker.DELETEALL
        arr.markers.append(clr)
        k = Marker(); k.header.frame_id = "map"; k.header.stamp = stamp; k.ns = "edges"; k.id = 5
        k.type = Marker.LINE_LIST; k.action = Marker.ADD; k.pose.orientation.w = 1.0
        k.scale.x = 0.05; k.color.r = k.color.g = k.color.b = 0.85; k.color.a = 0.6
        for C in self.planner.circles_map():
            for a, b in zip(C[:-1], C[1:]):
                for x, y in (a, b):
                    q = Point(); q.x, q.y = float(x), float(y); k.points.append(q)
        arr.markers.append(k)
        self.marker_pub.publish(arr)


def main():
    rclpy.init()
    node = SkidpadNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
