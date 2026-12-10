"""Synthetic operational sensors. They read truth; their outputs are the ONLY thing estimators see.

MotionSensor  -> (t, v_wheel, omega_gyro) at motion_rate Hz
                 wheel: v_long*(1+scale) + noise, slip spikes; gyro: omega + bias(random walk) + noise.
                 v_long is the body-x component of the velocity (sideslip-aware), not a pose difference.
LegacyOdometry-> identical maths to esekf_core.NoisyOdometrySim (pose differencing), for parity.
ConeSensor    -> body-frame (x, y, class) with FOV/range, range-dependent noise, misses, false
                 positives, colour confusion, latency. Output carries no ids.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .geometry import rot, wrap
from .tracks import Track


@dataclass
class MotionSample:
    t: float
    v: float
    w: float


@dataclass
class ConeObservation:
    t_acq: float          # acquisition (measurement) time
    t_arrival: float      # when the estimator receives it
    xy: np.ndarray        # (N,2) body frame
    cls: np.ndarray       # (N,) observed class, -1 unknown


@dataclass
class MotionSensorConfig:
    rate_hz: float = 100.0
    sigma_v: float = 0.05
    wheel_scale: float = 0.02
    sigma_w: float = 0.01
    gyro_bias0: float = 0.01
    gyro_bias_walk: float = 0.001        # rad/s/sqrt(s)
    slip_prob_per_s: float = 0.0         # rate of wheel-slip events
    slip_duration_s: float = 0.3
    slip_gain: float = 0.15              # wheel over-reads by this fraction during slip
    drop_prob: float = 0.0


class MotionSensor:
    def __init__(self, cfg: MotionSensorConfig, seed: int):
        self.cfg, self.rng = cfg, np.random.default_rng(seed)
        self.bias = cfg.gyro_bias0
        self._slip_until = -1.0
        self.true_bias_log = []

    def measure(self, truth, dt) -> MotionSample | None:
        c = self.cfg
        self.bias += self.rng.normal(0.0, c.gyro_bias_walk * math.sqrt(dt))
        self.true_bias_log.append((truth.t, self.bias))
        if c.slip_prob_per_s > 0 and self.rng.random() < c.slip_prob_per_s * dt:
            self._slip_until = truth.t + c.slip_duration_s
        if c.drop_prob > 0 and self.rng.random() < c.drop_prob:
            return None
        v_long = truth.v * math.cos(truth.beta)
        slip = c.slip_gain if truth.t < self._slip_until else 0.0
        v_m = v_long * (1.0 + c.wheel_scale + slip) + self.rng.normal(0.0, c.sigma_v)
        w_m = truth.yaw_rate + self.bias + self.rng.normal(0.0, c.sigma_w)
        return MotionSample(truth.t, float(v_m), float(w_m))


class LegacyOdometry:
    """Bit-compatible with esekf_core.NoisyOdometrySim(seed=...) when called with the same sequence."""

    def __init__(self, seed, sigma_v=0.05, sigma_omega=0.01, v_scale_error=0.02, gyro_bias=0.01, bias_walk=0.001):
        import sys
        from sgmh_slam.esekf_core import NoisyOdometrySim  # the operational code's own model
        self._sim = NoisyOdometrySim(seed=seed, sigma_v=sigma_v, sigma_omega=sigma_omega,
                                     v_scale_error=v_scale_error, gyro_bias=gyro_bias, bias_walk=bias_walk)
        self._prev = None

    def measure(self, truth, dt):
        p = truth.pose
        if self._prev is None:
            self._prev = p
        v, w = self._sim.measure(self._prev, p, dt)
        self._prev = p
        return MotionSample(truth.t, float(v), float(w))


@dataclass
class ConeSensorConfig:
    rate_hz: float = 10.0
    view: str = "rect"                  # "rect" (SLAM's x/y box) or "fov" (angle + range)
    x_min: float = 0.2
    x_max: float = 15.0
    y_abs_max: float = 8.0
    fov_deg: float = 180.0
    range_max: float = 20.0
    sigma_r0: float = 0.03               # range sigma = sigma_r0 + sigma_r1 * r
    sigma_r1: float = 0.005
    sigma_bearing: float = 0.005         # rad
    p_detect_near: float = 0.95
    p_detect_far: float = 0.75           # at max range, linear in between
    fp_rate: float = 0.3                 # mean false positives per frame (Poisson)
    colour_flip: float = 0.03            # prob. blue<->yellow swap
    colour_unknown: float = 0.02         # prob. class reported -1
    latency_s: float = 0.05
    legacy: bool = False                 # test_esekf_sim.py perception (10 % miss, 5 cm iid, 30 % one FP)


class ConeSensor:
    def __init__(self, track: Track, cfg: ConeSensorConfig, seed: int):
        self.track, self.cfg, self.rng = track, cfg, np.random.default_rng(seed)

    def _visible(self, loc):
        c = self.cfg
        if c.view == "rect":
            return (loc[:, 0] > c.x_min) & (loc[:, 0] < c.x_max) & (np.abs(loc[:, 1]) < c.y_abs_max)
        r = np.hypot(loc[:, 0], loc[:, 1])
        b = np.abs(np.arctan2(loc[:, 1], loc[:, 0]))
        return (r > 0.3) & (r < c.range_max) & (b <= np.radians(c.fov_deg) / 2)

    def observe(self, truth) -> ConeObservation:
        c, rng = self.cfg, self.rng
        loc = (self.track.cones_xy - truth.pose[:2]) @ rot(truth.yaw)
        vis = self._visible(loc)
        loc, cls = loc[vis], self.track.cones_class[vis].copy()
        if c.legacy:
            keep = rng.random(len(loc)) > 0.1
            loc, cls = loc[keep], cls[keep]
            loc = loc + rng.normal(0, 0.05, loc.shape)
            if rng.random() < 0.3:
                loc = np.vstack([loc, [rng.uniform(3, 12), rng.uniform(-6, 6)]])
                cls = np.append(cls, -1)
            return ConeObservation(truth.t, truth.t + c.latency_s, loc, cls)
        r = np.hypot(loc[:, 0], loc[:, 1])
        rmax = c.x_max if c.view == "rect" else c.range_max
        pdet = c.p_detect_near + (c.p_detect_far - c.p_detect_near) * np.clip(r / rmax, 0, 1)
        keep = rng.random(len(loc)) < pdet
        loc, cls, r = loc[keep], cls[keep], r[keep]
        b = np.arctan2(loc[:, 1], loc[:, 0])
        r = r + rng.normal(0, 1, len(r)) * (c.sigma_r0 + c.sigma_r1 * r)
        b = b + rng.normal(0, c.sigma_bearing, len(b))
        loc = np.column_stack([r * np.cos(b), r * np.sin(b)])
        flip = rng.random(len(cls)) < c.colour_flip
        cls[flip & (cls == 0)], cls[flip & (cls == 1)] = 1, 0
        cls[rng.random(len(cls)) < c.colour_unknown] = -1
        n_fp = rng.poisson(c.fp_rate)
        if n_fp:
            if c.view == "rect":
                fp = np.column_stack([rng.uniform(c.x_min, c.x_max, n_fp), rng.uniform(-c.y_abs_max, c.y_abs_max, n_fp)])
            else:
                rr = rng.uniform(1.0, c.range_max, n_fp)
                bb = rng.uniform(-np.radians(c.fov_deg) / 2, np.radians(c.fov_deg) / 2, n_fp)
                fp = np.column_stack([rr * np.cos(bb), rr * np.sin(bb)])
            loc = np.vstack([loc, fp])
            cls = np.concatenate([cls, rng.choice([0, 1, -1], n_fp)])
        perm = rng.permutation(len(loc))   # detection order carries no information
        return ConeObservation(truth.t, truth.t + c.latency_s, loc[perm], cls[perm])
