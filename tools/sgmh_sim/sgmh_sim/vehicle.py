"""Ground-truth vehicle motion.

`BicycleDriver`: kinematic bicycle (wheelbase L) following the track centreline with pure pursuit and a
curvature-limited speed profile. Optional sideslip: body velocity direction differs from heading by
beta = k_beta * a_lat (crude understeer/drift model for stress tests).
`LegacyOvalMotion`: the exact constant-speed centreline kinematics of test_esekf_sim.py, for parity.

Both expose `state(t)` -> TruthState. Truth is used ONLY by sensors and the evaluator.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import wrap
from .tracks import Track


@dataclass
class TruthState:
    t: float
    x: float
    y: float
    yaw: float
    v: float          # speed along the velocity vector (m/s)
    yaw_rate: float   # rad/s
    beta: float       # sideslip angle (rad): velocity direction = yaw + beta
    s: float          # arc length progress (evaluation only)

    @property
    def pose(self):
        return np.array([self.x, self.y, self.yaw])


class BicycleDriver:
    def __init__(self, track: Track, dt=0.002, wheelbase=1.55, v_max=12.0, a_lat_max=8.0,
                 a_long_max=4.0, a_brake_max=8.0, lookahead_min=3.0, lookahead_gain=0.35,
                 k_beta=0.0, laps=2.0, start_speed=0.0, speed_scale=1.0):
        self.track, self.dt, self.Lw = track, dt, wheelbase
        self.lookahead_min, self.lookahead_gain, self.k_beta = lookahead_min, lookahead_gain, k_beta
        # speed profile on the centreline: forward/backward passes with accel limits
        s = np.arange(0.0, track.length, 0.5)
        k = np.abs(track.curvature(s))
        v = np.minimum(v_max, np.sqrt(a_lat_max / np.maximum(k, 1e-4))) * speed_scale
        for _ in range(2):
            for i in range(1, len(v)):
                v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2 * a_long_max * 0.5))
            for i in range(len(v) - 2, -1, -1):
                v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * a_brake_max * 0.5))
        self._prof_s, self._prof_v = s, v
        self.a_long_max, self.a_brake_max = a_long_max, a_brake_max
        p0 = track.point(0.0)[0]
        self.x, self.y, self.yaw = float(p0[0]), float(p0[1]), float(track.heading(0.0)[0])
        self.v, self.beta, self.yaw_rate = float(start_speed), 0.0, 0.0
        self.s_prog, self.t = 0.0, 0.0
        self.total = laps * track.length
        self.done = False

    def _target_speed(self, s):
        return float(np.interp(s % self.track.length, self._prof_s, self._prof_v, period=self.track.length))

    def _nearest_s(self):
        # local search around current progress on the dense centreline
        tr = self.track
        cand = self.s_prog + np.linspace(-3.0, 6.0, 37)
        pts = tr.point(cand)
        d = np.hypot(pts[:, 0] - self.x, pts[:, 1] - self.y)
        return float(cand[int(np.argmin(d))])

    def step(self) -> TruthState:
        dt = self.dt
        self.s_prog = max(self.s_prog, self._nearest_s())
        ld = self.lookahead_min + self.lookahead_gain * self.v
        tgt = self.track.point(self.s_prog + ld)[0]
        alpha = wrap(np.arctan2(tgt[1] - self.y, tgt[0] - self.x) - self.yaw)
        delta = np.arctan2(2.0 * self.Lw * np.sin(alpha), ld)
        delta = float(np.clip(delta, -0.45, 0.45))
        v_tgt = self._target_speed(self.s_prog + 0.5 * self.v)
        a = np.clip((v_tgt - self.v) / 0.3, -self.a_brake_max, self.a_long_max)
        self.v = max(0.0, self.v + a * dt)
        self.yaw_rate = self.v * np.tan(delta) / self.Lw
        a_lat = self.v * self.yaw_rate
        self.beta = self.k_beta * a_lat
        hv = self.yaw + self.beta
        self.x += self.v * np.cos(hv) * dt
        self.y += self.v * np.sin(hv) * dt
        self.yaw = float(wrap(self.yaw + self.yaw_rate * dt))
        self.t += dt
        if self.s_prog >= self.total:
            self.done = True
        return TruthState(self.t, self.x, self.y, self.yaw, self.v, self.yaw_rate, self.beta, self.s_prog)

    def initial(self) -> TruthState:
        return TruthState(0.0, self.x, self.y, self.yaw, self.v, 0.0, 0.0, 0.0)


class LegacyOvalMotion:
    """pose_at(t) from test_esekf_sim.py: speed 8 m/s, heading from centre(sd + 0.5)."""

    def __init__(self, track: Track, dt=0.01, speed=8.0, duration=75.0):
        self.track, self.dt, self.speed, self.duration = track, dt, speed, duration
        self.t, self.done = 0.0, False
        self._k = 0

    def pose_at(self, t):
        sd = self.speed * t
        p, q = self.track.point(sd)[0], self.track.point(sd + 0.5)[0]
        return np.array([p[0], p[1], np.arctan2(q[1] - p[1], q[0] - p[0])])

    def initial(self):
        p = self.pose_at(0.0)
        return TruthState(0.0, p[0], p[1], p[2], self.speed, 0.0, 0.0, 0.0)

    def step(self):
        self._k += 1
        self.t = self._k * self.dt
        p = self.pose_at(self.t)
        if self.t >= self.duration - 1e-9:
            self.done = True
        return TruthState(self.t, p[0], p[1], p[2], self.speed, 0.0, 0.0, self.speed * self.t)
