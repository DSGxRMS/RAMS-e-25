"""
esekf_core.py  —  planar Error-State Extended Kalman Filter (no ROS dependency)

Nominal state   x = [px, py, theta, b_w, s]
    px, py, theta : pose in the map frame
    b_w           : gyro bias            [rad/s]
    s             : wheel-speed scale error (v_true = (1 + s) * v_meas)

Error state     dx = [dpx, dpy, dtheta, db_w, ds]       (theta error is additive)

Inputs (high rate)    u = (v_meas, omega_meas)   forward speed + yaw rate
Updates (slow, late)  z = [x, y, theta] pose measurement from scan matching,
                      with 3x3 covariance R, stamped with the *sensor* time.

Because the scan matcher is slow, a measurement arrives long after the time it
describes.  The filter therefore keeps a short history of (state, covariance,
input) and applies each measurement *at its own timestamp*, then replays the
stored inputs up to "now".  This is the standard way to fuse delayed updates
without approximating them as if they were fresh.
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

CHI2_3DOF_99 = 11.345  # 99 % gate for a 3-dof innovation

N_ERR = 5


def wrap_angle(angle):
    """Wrap to [-pi, pi). Works for floats and numpy arrays."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def cov3_to_ros6(P3) -> list:
    """[x, y, yaw] 3x3 -> ROS 6x6 row-major covariance (x,y,z,roll,pitch,yaw)."""
    c = [0.0] * 36
    idx = (0, 1, 5)
    for a in range(3):
        for b in range(3):
            c[idx[a] * 6 + idx[b]] = float(P3[a][b])
    for k in (2, 3, 4):
        c[k * 6 + k] = 1e-6
    return c


def ros6_to_cov3(c) -> np.ndarray:
    idx = (0, 1, 5)
    return np.array([[c[idx[a] * 6 + idx[b]] for b in range(3)] for a in range(3)], dtype=float)


@dataclass
class EsekfConfig:
    # process / input noise (per-sample std for the rate inputs)
    sigma_v: float = 0.08            # m/s     wheel-speed noise
    sigma_omega: float = 0.02        # rad/s   gyro noise
    sigma_lat: float = 0.05          # m/s     lateral slip (non-holonomic slack)
    sigma_bias_walk: float = 0.003   # rad/s/sqrt(s)
    sigma_scale_walk: float = 0.003  # 1/sqrt(s)
    # initial uncertainty
    init_sigma_xy: float = 0.05
    init_sigma_theta: float = 0.02
    init_sigma_bias: float = 0.02
    init_sigma_scale: float = 0.03
    # measurement handling
    gate_chi2: float = CHI2_3DOF_99
    recover_after_rejects: int = 4   # soft-inflate R after this many consecutive rejects
    history_seconds: float = 10.0


@dataclass
class _Node:
    t: float
    x: np.ndarray        # (5,)
    P: np.ndarray        # (5,5)
    v: float             # input that produced this node from the previous one
    w: float


def propagate_nominal(x: np.ndarray, dt: float, v_m: float, w_m: float) -> np.ndarray:
    """Mid-point arc integration of the nominal state."""
    th, bw, s = x[2], x[3], x[4]
    w = w_m - bw
    v = (1.0 + s) * v_m
    thm = th + 0.5 * w * dt
    out = x.copy()
    out[0] += v * dt * math.cos(thm)
    out[1] += v * dt * math.sin(thm)
    out[2] = wrap_angle(th + w * dt)
    return out


def error_jacobians(x: np.ndarray, dt: float, v_m: float, w_m: float):
    """F = d(err')/d(err),  G = d(err')/d(noise)  for noise = [n_v, n_w, n_lat, n_bw, n_s]."""
    th, bw, s = x[2], x[3], x[4]
    w = w_m - bw
    v = (1.0 + s) * v_m
    thm = th + 0.5 * w * dt
    c, sn = math.cos(thm), math.sin(thm)

    F = np.eye(N_ERR)
    F[0, 2] = -v * dt * sn
    F[1, 2] = v * dt * c
    F[0, 3] = 0.5 * v * dt * dt * sn
    F[1, 3] = -0.5 * v * dt * dt * c
    F[0, 4] = v_m * dt * c
    F[1, 4] = v_m * dt * sn
    F[2, 3] = -dt

    G = np.zeros((N_ERR, N_ERR))
    G[0, 0] = (1.0 + s) * dt * c
    G[1, 0] = (1.0 + s) * dt * sn
    G[0, 1] = -0.5 * v * dt * dt * sn
    G[1, 1] = 0.5 * v * dt * dt * c
    G[2, 1] = dt
    G[0, 2] = -dt * sn
    G[1, 2] = dt * c
    G[3, 3] = 1.0
    G[4, 4] = 1.0
    return F, G


class Esekf:
    def __init__(self, config: Optional[EsekfConfig] = None):
        self.cfg = config or EsekfConfig()
        self._hist: list[_Node] = []
        self._times: list[float] = []
        self._last_update_t = -math.inf
        self._consecutive_rejects = 0
        self.stats = {"accepted": 0, "rejected": 0, "too_old": 0, "stale": 0, "soft": 0}

    # ------------------------------------------------------------------ basics
    @property
    def initialized(self) -> bool:
        return bool(self._hist)

    @property
    def t(self) -> float:
        return self._hist[-1].t

    @property
    def x(self) -> np.ndarray:
        return self._hist[-1].x

    @property
    def P(self) -> np.ndarray:
        return self._hist[-1].P

    def initialize(self, t: float, pose, P0: Optional[np.ndarray] = None) -> None:
        c = self.cfg
        x = np.array([pose[0], pose[1], wrap_angle(pose[2]), 0.0, 0.0], dtype=float)
        if P0 is None:
            P0 = np.diag([c.init_sigma_xy ** 2, c.init_sigma_xy ** 2, c.init_sigma_theta ** 2,
                          c.init_sigma_bias ** 2, c.init_sigma_scale ** 2])
        self._hist = [_Node(t, x, np.asarray(P0, dtype=float).copy(), 0.0, 0.0)]
        self._times = [t]
        self._last_update_t = -math.inf
        self._consecutive_rejects = 0

    # --------------------------------------------------------------- predict
    def _noise_matrix(self, dt: float) -> np.ndarray:
        c = self.cfg
        return np.diag([c.sigma_v ** 2, c.sigma_omega ** 2, c.sigma_lat ** 2,
                        c.sigma_bias_walk ** 2 * dt, c.sigma_scale_walk ** 2 * dt])

    def _step(self, x, P, dt, v, w):
        F, G = error_jacobians(x, dt, v, w)
        P_new = F @ P @ F.T + G @ self._noise_matrix(dt) @ G.T
        P_new = 0.5 * (P_new + P_new.T)
        return propagate_nominal(x, dt, v, w), P_new

    def predict(self, t: float, v_meas: float, omega_meas: float) -> bool:
        """High-rate step. (v_meas, omega_meas) are the interval-average inputs for (self.t, t]."""
        last = self._hist[-1]
        dt = t - last.t
        if dt <= 0.0:
            return False
        x, P = self._step(last.x, last.P, dt, v_meas, omega_meas)
        self._hist.append(_Node(t, x, P, float(v_meas), float(omega_meas)))
        self._times.append(t)
        self._prune()
        return True

    def _prune(self) -> None:
        horizon = self._times[-1] - self.cfg.history_seconds
        cut = bisect.bisect_left(self._times, horizon)
        cut = min(cut, len(self._hist) - 2)  # always keep >= 2 nodes
        if cut > 0:
            del self._hist[:cut]
            del self._times[:cut]

    # ---------------------------------------------------- delayed pose update
    def update_pose(self, t_meas: float, z, R, gate: bool = True) -> dict:
        """
        Fuse a pose measurement z=[x,y,theta] (covariance R, 3x3) that was taken at
        time t_meas <= self.t.  The measurement is applied at t_meas and the stored
        inputs are replayed forward so the *current* state includes it.
        """
        info = {"accepted": False, "reason": "", "d2": None, "innovation": None, "dx": None}
        if not self._hist:
            info["reason"] = "uninitialized"
            return info
        if t_meas < self._times[0]:
            self.stats["too_old"] += 1
            info["reason"] = "too_old"
            return info
        if t_meas <= self._last_update_t:
            self.stats["stale"] += 1
            info["reason"] = "stale"
            return info
        t_meas = min(t_meas, self._times[-1])

        i = bisect.bisect_right(self._times, t_meas) - 1
        base = self._hist[i]
        split = t_meas > base.t + 1e-9 and i + 1 < len(self._hist)
        if split:
            nxt = self._hist[i + 1]
            xk, Pk = self._step(base.x, base.P, t_meas - base.t, nxt.v, nxt.w)
        else:
            xk, Pk = base.x.copy(), base.P.copy()

        z = np.asarray(z, dtype=float).reshape(3)
        R = 0.5 * (np.asarray(R, dtype=float).reshape(3, 3) + np.asarray(R, dtype=float).reshape(3, 3).T)
        y = np.array([z[0] - xk[0], z[1] - xk[1], float(wrap_angle(z[2] - xk[2]))])
        H = np.zeros((3, N_ERR))
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0
        S = H @ Pk @ H.T + R
        d2 = float(y @ np.linalg.solve(S, y))
        info["d2"] = d2
        info["innovation"] = y.tolist()

        R_eff = R
        if gate and d2 > self.cfg.gate_chi2:
            self._consecutive_rejects += 1
            if self._consecutive_rejects < self.cfg.recover_after_rejects:
                self.stats["rejected"] += 1
                info["reason"] = "gated"
                return info
            # Persistent disagreement: don't lock out forever; accept with inflated R.
            R_eff = R * (d2 / self.cfg.gate_chi2)
            S = H @ Pk @ H.T + R_eff
            self.stats["soft"] += 1
            info["reason"] = "soft_accepted"
        self._consecutive_rejects = 0

        K = Pk @ H.T @ np.linalg.inv(S)
        dx = K @ y
        I_KH = np.eye(N_ERR) - K @ H
        P_post = I_KH @ Pk @ I_KH.T + K @ R_eff @ K.T
        P_post = 0.5 * (P_post + P_post.T)
        x_post = xk.copy()
        x_post[0] += dx[0]
        x_post[1] += dx[1]
        x_post[2] = wrap_angle(x_post[2] + dx[2])
        x_post[3] += dx[3]
        x_post[4] += dx[4]
        # Error-state reset: the planar error is additive, so G_reset = I (nothing to do).

        # ---- replay -----------------------------------------------------
        if split:
            new_nodes = [_Node(t_meas, x_post, P_post, nxt.v, nxt.w)]
            tail = self._hist[i + 1:]
            keep = self._hist[: i + 1]
        else:
            new_nodes = [_Node(base.t, x_post, P_post, base.v, base.w)]
            tail = self._hist[i + 1:]
            keep = self._hist[:i]
        prev = new_nodes[-1]
        for node in tail:
            dt = node.t - prev.t
            x, P = self._step(prev.x, prev.P, dt, node.v, node.w)
            prev = _Node(node.t, x, P, node.v, node.w)
            new_nodes.append(prev)
        self._hist = keep + new_nodes
        self._times = [n.t for n in self._hist]
        self._last_update_t = t_meas

        self.stats["accepted"] += 1
        info["accepted"] = True
        info["dx"] = dx.tolist()
        info["pose_post"] = x_post[:3].tolist()      # fused pose AT t_meas (odometry + scan match)
        info["cov_post"] = P_post[:3, :3].tolist()
        if not info["reason"]:
            info["reason"] = "accepted"
        return info

    # ------------------------------------------------------------- queries
    def state_at(self, t: float):
        """Interpolated (pose[3], P3x3) at time t, or None if t is outside the history."""
        if not self._hist or t < self._times[0]:
            return None
        if t >= self._times[-1]:
            n = self._hist[-1]
            return n.x[:3].copy(), n.P[:3, :3].copy()
        j = bisect.bisect_right(self._times, t)
        a, b = self._hist[j - 1], self._hist[j]
        alpha = (t - a.t) / max(b.t - a.t, 1e-12)
        pose = np.array([
            (1 - alpha) * a.x[0] + alpha * b.x[0],
            (1 - alpha) * a.x[1] + alpha * b.x[1],
            wrap_angle(a.x[2] + alpha * wrap_angle(b.x[2] - a.x[2])),
        ])
        P = (1 - alpha) * a.P[:3, :3] + alpha * b.P[:3, :3]
        return pose, P


class NoisyOdometrySim:
    """
    Turns ground-truth poses into realistic wheel-speed / gyro readings.
    The ESEKF only ever sees these noisy numbers, never the raw ground truth.
    """

    def __init__(self, sigma_v=0.05, sigma_omega=0.01, v_scale_error=0.02,
                 gyro_bias=0.01, bias_walk=0.001, seed=None, enabled=True):
        self.sigma_v = sigma_v
        self.sigma_omega = sigma_omega
        self.v_scale_error = v_scale_error
        self.bias = gyro_bias
        self.bias_walk = bias_walk
        self.enabled = enabled
        self._rng = np.random.default_rng(seed)

    @staticmethod
    def true_rates(prev, curr, dt):
        dth = float(wrap_angle(curr[2] - prev[2]))
        thm = prev[2] + 0.5 * dth
        fwd = (curr[0] - prev[0]) * math.cos(thm) + (curr[1] - prev[1]) * math.sin(thm)
        return fwd / dt, dth / dt

    def measure(self, prev, curr, dt):
        v, w = self.true_rates(prev, curr, dt)
        if not self.enabled:
            return v, w
        self.bias += self._rng.normal(0.0, self.bias_walk * math.sqrt(dt))
        v_m = v * (1.0 + self.v_scale_error) + self._rng.normal(0.0, self.sigma_v)
        w_m = w + self.bias + self._rng.normal(0.0, self.sigma_omega)
        return v_m, w_m
