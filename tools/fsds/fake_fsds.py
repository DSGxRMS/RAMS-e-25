"""Offline stand-in for the FSDS RPC client, for debugging the runner without launching the simulator.

Same method names and FSDS wire conventions as fsds_rpc.FsdsClient:
  car_state / imu in FSDS's vehicle frame (x forward, y LEFT, z up, yaw CCW), quaternions {w_val,x_val,y_val,z_val};
  referee cones in Unreal centimetres with `initial_position` = car start (cm), colour 0 yellow, 1 blue, 2 large orange.
Each imu() call advances simulated time by dt. The car is a kinematic bicycle driven by set_controls().
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sgmh_sim"))
from sgmh_sim.tracks import make_track  # noqa: E402


class FakeFsds:
    def __init__(self, family="gentle", seed=0, dt=0.01, wheelbase=1.55, max_steer=0.42, gyro_bias=0.004,
                 gyro_sigma=0.005, speed_sigma=0.03, speed_scale=0.01, noise_seed=7):
        tr = make_track(family, seed)
        self.track, self.dt, self.L, self.max_steer = tr, dt, wheelbase, max_steer
        self.rng = np.random.default_rng(noise_seed)
        self.gyro_bias, self.gyro_sigma, self.speed_sigma, self.speed_scale = gyro_bias, gyro_sigma, speed_sigma, speed_scale
        p0, h0 = tr.point(0.0)[0], float(tr.heading(0.0)[0])
        self.start = np.array([p0[0], p0[1], h0])
        # sim tracks: class 0 = blue (left), 1 = yellow (right); FSDS: 0 yellow, 1 blue, 2 large orange
        self._cones_world = tr.cones_xy
        self._fsds_col = np.array([{0: 1, 1: 0, 3: 2, 2: 3}.get(int(c), 0) for c in tr.cones_class])
        self.x = self.y = self.yaw = 0.0          # relative to start, SGMH convention (y left, yaw CCW)
        self.v, self.yaw_rate, self.t = 0.0, 0.0, 0.0
        self.ctrl = (0.0, 0.0, 0.0)

    # -------- helpers
    def _world_from_start(self, xy):
        c, s = math.cos(self.start[2]), math.sin(self.start[2])
        d = np.asarray(xy, float) - self.start[:2]
        return np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]])

    def _step(self):
        th, st, br = self.ctrl
        a = 4.0 * th - 6.0 * br - 0.05 * self.v
        self.v = max(0.0, self.v + a * self.dt)
        delta = -st * self.max_steer                       # FSDS steering +1 = right
        self.yaw_rate = self.v * math.tan(delta) / self.L
        self.x += self.v * math.cos(self.yaw) * self.dt
        self.y += self.v * math.sin(self.yaw) * self.dt
        self.yaw = (self.yaw + self.yaw_rate * self.dt + math.pi) % (2 * math.pi) - math.pi
        self.t += self.dt

    # -------- API (FSDS conventions)
    def ping(self):
        return True

    def enable_api_control(self, on=True):
        return True

    def referee(self):
        rel = self._world_from_start(self._cones_world)     # SGMH frame relative to start
        init = {"x": 1234.0, "y": -567.0}                    # arbitrary start offset in cm (exercises the conversion)
        cones = [{"x": init["x"] + 100.0 * p[0], "y": init["y"] - 100.0 * p[1], "color": int(c)}
                 for p, c in zip(rel, self._fsds_col)]
        return {"cones": cones, "initial_position": init, "laps": [], "doo_counter": 0}

    def car_state(self):
        q = {"w_val": math.cos(self.yaw / 2), "x_val": 0.0, "y_val": 0.0, "z_val": math.sin(self.yaw / 2)}
        return {"speed": self.v, "kinematics_estimated": {
            "position": {"x_val": self.x, "y_val": self.y, "z_val": 0.0}, "orientation": q}}

    def imu(self):
        self._step()
        return {"time_stamp": int(round(self.t * 1e9)),
                "angular_velocity": {"x_val": 0.0, "y_val": 0.0,
                                     "z_val": self.yaw_rate + self.gyro_bias + self.rng.normal(0, self.gyro_sigma)}}

    def gss(self):
        v = self.v * (1 + self.speed_scale) + self.rng.normal(0, self.speed_sigma)
        return {"linear_velocity": {"x_val": v * math.cos(self.yaw), "y_val": v * math.sin(self.yaw), "z_val": 0.0}}

    def set_controls(self, throttle, steering, brake=0.0):
        self.ctrl = (float(throttle), float(steering), float(brake))

    def close(self):
        pass
