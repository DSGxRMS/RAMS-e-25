"""Closed-loop run of SGMH-SLAM (+ planner + controller) in FSDS, ROS-free, localhost only.

Sensors:   FSDS IMU (yaw rate) + ground-speed sensor (speed) -> AsyncEsekf.predict()   [the fast loop]
Cones:     ground-truth referee cones, put in the car frame with the TRUE pose, FOV-cropped, noised, with misses
           (a perception proxy; real perception is out of scope for this run)
SLAM:      sgmh_core.SgmhLocaliser (no registration) -> corrections into AsyncEsekf
Planning:  from the SLAM map + SLAM pose (planner plug-in; default = midline pure pursuit)
Control:   controller plug-in -> setCarControls
Truth (getCarState) is used ONLY for the perception proxy and for evaluation logging.

Usage: python tools/fsds/run_fsds.py [seconds=120] [v_target=5] [out=tools/fsds/runs/<stamp>]
"""
from __future__ import annotations

import csv
import threading
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))   # repo root (this file is tools/fsds/run_fsds.py)
PKG = os.environ.get("SGMH_SLAM_PKG", os.path.join(ROOT, "src", "sgmh_slam"))
sys.path.insert(0, PKG)
sys.path.insert(0, HERE)

from fsds_rpc import FsdsClient, pose_from_state  # noqa: E402
from sgmh_slam.async_esekf import AsyncEsekf, Measurement  # noqa: E402
from sgmh_slam.esekf_core import EsekfConfig, propagate_nominal, wrap_angle  # noqa: E402
from sgmh_slam.mapping import rot  # noqa: E402
from sgmh_slam.sgmh_core import SgmhLocaliser  # noqa: E402

# FSDS referee colours -> perception class ids used by the stack (0 yellow, 1 blue, 2 orange, 3 large orange)
FSDS_TO_CLASS = {0: 0, 1: 1, 2: 3, 3: 2}


def arg(name, default):
    return next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith(name + "=")), default)


def referee_cones(ref, origin_cm):
    """Referee cones (Unreal cm, map frame) -> metres in the SGMH world frame (x forward, y LEFT) relative to the
    car's start. Unreal y points right, so it is negated."""
    xs, cls = [], []
    for c in ref.get("cones", []):
        xs.append([(c["x"] - origin_cm[0]) / 100.0, -(c["y"] - origin_cm[1]) / 100.0])
        cls.append(FSDS_TO_CLASS.get(int(c.get("color", -1)), -1))
    return np.asarray(xs, float).reshape(-1, 2), np.asarray(cls, int)


class PerceptionProxy:
    def __init__(self, cones_xy, cones_cls, seed=0, sigma=0.05, p_miss=0.05, fp_rate=0.1, x_max=15.0, y_abs=8.0):
        self.xy, self.cls, self.rng = cones_xy, cones_cls, np.random.default_rng(seed)
        self.sigma, self.p_miss, self.fp_rate, self.x_max, self.y_abs = sigma, p_miss, fp_rate, x_max, y_abs

    def observe(self, pose):
        loc = (self.xy - pose[:2]) @ rot(pose[2])
        m = (loc[:, 0] > 0.2) & (loc[:, 0] < self.x_max) & (np.abs(loc[:, 1]) < self.y_abs)
        m &= self.rng.random(len(loc)) > self.p_miss
        obs = loc[m] + self.rng.normal(0, self.sigma, (int(m.sum()), 2))
        cls = self.cls[m].copy()
        if self.rng.random() < self.fp_rate:
            obs = np.vstack([obs, [self.rng.uniform(3, 12), self.rng.uniform(-6, 6)]]); cls = np.append(cls, -1)
        return obs, cls


INTEGRATION = os.environ.get("RMS_INTEGRATION", ROOT)   # a checkout that has src/pathplanning (tel_soum_integration)


class LaplineDrive:
    """tel_soum_integration's pp_lapline planner core (LaplinePlanner) on the SGMH map + pose, followed by the
    pure-pursuit / PI controller below (the branch's MPPI needs a GPU-class budget; see README)."""
    def __init__(self, v_target=5.0):
        sys.path.insert(0, os.path.join(INTEGRATION, "src", "pathplanning"))
        from pathplanning.lapline_core import LaplineConfig, LaplinePlanner
        self.planner = LaplinePlanner(LaplineConfig())
        self.pp = MidlinePursuit(v_target=v_target)
        self.last_path = None

    def plan(self, pose, map_xy, map_cls):
        blue, yellow = map_xy[map_cls == 1], map_xy[map_cls == 0]       # FS: blue = left, yellow = right
        out = self.planner.plan(blue, yellow, pose[:2], (math.cos(pose[2]), math.sin(pose[2])))
        path = out[0] if isinstance(out, tuple) else out
        path = np.asarray(path, float).reshape(-1, 2)
        if len(path) < 2:
            if self.last_path is None:
                return self.pp.plan(pose, map_xy, map_cls)
            path = self.last_path
        self.last_path = path
        loc = (path - pose[:2]) @ rot(pose[2])
        ahead = loc[loc[:, 0] > 0.3]
        return ahead if len(ahead) else np.array([[self.pp.ld, 0.0]])

    def control(self, path_local, speed, dt):
        return self.pp.control(path_local, speed, dt)


class MidlinePursuit:
    """Fallback planner + controller: midpoints of blue/yellow map cones ahead of the car, pure pursuit on the
    SLAM pose, PI speed control. Used only if the branch's planner/controller cannot run here."""
    def __init__(self, v_target=5.0, wheelbase=1.55, max_steer=0.42, lookahead=5.0):
        self.v_target, self.L, self.max_steer, self.ld = v_target, wheelbase, max_steer, lookahead
        self.i_err = 0.0

    def plan(self, pose, map_xy, map_cls):
        loc = (map_xy - pose[:2]) @ rot(pose[2])
        ahead = (loc[:, 0] > 0.5) & (loc[:, 0] < 20) & (np.abs(loc[:, 1]) < 10)
        b, y = loc[ahead & (map_cls == 1)], loc[ahead & (map_cls == 0)]
        if len(b) == 0 or len(y) == 0:
            return np.array([[self.ld, 0.0]])
        pts = []
        for p in b:
            q = y[np.argmin(np.linalg.norm(y - p, axis=1))]
            if np.linalg.norm(q - p) < 7.0:
                pts.append(0.5 * (p + q))
        if not pts:
            return np.array([[self.ld, 0.0]])
        pts = np.asarray(pts)
        return pts[np.argsort(pts[:, 0])]

    def control(self, path_local, speed, dt):
        d = np.linalg.norm(path_local, axis=1)
        tgt = path_local[np.argmin(np.abs(d - self.ld))]
        alpha = math.atan2(tgt[1], tgt[0])
        steer = math.atan2(2.0 * self.L * math.sin(alpha), max(np.linalg.norm(tgt), 1e-3))
        e = self.v_target - speed
        self.i_err = float(np.clip(self.i_err + e * dt, -5, 5))
        u = 0.3 * e + 0.05 * self.i_err
        throttle, brake = (float(np.clip(u, 0, 1)), 0.0) if u >= 0 else (0.0, float(np.clip(-u, 0, 1)))
        # FSDS steering: +1 = right (NED); our steer > 0 = left
        return throttle, float(np.clip(-steer / self.max_steer, -1, 1)), brake


def main():
    seconds = float(arg("seconds", "120"))
    out = arg("out", os.path.join(HERE, "runs", time.strftime("%Y%m%d-%H%M%S")))
    os.makedirs(out, exist_ok=True)
    if arg("fake", "0") == "1":
        from fake_fsds import FakeFsds
        cli = FakeFsds(family=arg("track", "gentle"), seed=int(arg("track_seed", "0")))
    else:
        cli = FsdsClient()
    assert cli.ping(), "FSDS not answering"
    if arg("reset", "1") == "1" and hasattr(cli, "reset"):
        cli.reset(); time.sleep(1.0)                 # car back to the start line
    cli.enable_api_control(True)
    cli.set_controls(0.0, 0.0, 0.0)
    ref = cli.referee()
    st = cli.car_state()
    origin = (ref["initial_position"]["x"], ref["initial_position"]["y"])
    cones_xy, cones_cls = referee_cones(ref, origin)
    gx, gy, gyaw = pose_from_state(st)
    print(f"connected: {len(cones_xy)} referee cones, car GT start ({gx:.2f}, {gy:.2f}, {math.degrees(gyaw):.1f} deg)")
    json.dump({"cones": cones_xy.tolist(), "cls": cones_cls.tolist(), "origin_cm": origin}, open(os.path.join(out, "track.json"), "w"))

    proxy = PerceptionProxy(cones_xy, cones_cls)
    core_over = {a.split("=", 1)[0][5:]: a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("core.")}
    if arg("scorer", "colour_nn") == "gnn":           # the trained fsmatch GNN as the hypothesis ranker
        import torch
        torch.set_num_threads(int(arg("torch_threads", "2")))
        core_over.update({"scoring_backend": "gnn",
                          "gnn_checkpoint": os.environ.get("SGMH_GNN_CHECKPOINT", "model.pt"),
                          "gnn_src": os.path.join(os.environ.get("FSMATCH_ROOT", "fs-constellation-match"), "src")})
    for k, v in list(core_over.items()):            # core.<param>=<value> on the command line
        try:
            core_over[k] = int(v) if v.lstrip("-").isdigit() else float(v)
        except ValueError:
            core_over[k] = {"true": True, "false": False}.get(v.lower(), v)
    loc = SgmhLocaliser({"seed": 0, "freeze_map": arg("map", "online") == "known", **core_over})
    if core_over:
        print("core overrides:", core_over)
    if arg("map", "online") == "known":          # localisation-only test (trackdrive lap 2+): referee cones as the map
        loc.map.add(cones_xy, 0, confirmed=True, colours=cones_cls)
    f = AsyncEsekf(EsekfConfig(sigma_v=0.05, sigma_omega=0.01, sigma_lat=0.10, sigma_bias_walk=0.001,
                               sigma_scale_walk=0.001), forced_policy="shift")
    cap = {}
    _plan, _score = loc.mgr.plan, loc.scorer.score
    def plan_cap(pose, P3, *a, **k):
        out_ = _plan(pose, P3, *a, **k); cap["poses"] = np.asarray(out_.poses, float).tolist(); return out_
    def score_cap(req):
        r_ = _score(req)
        cap["cost"] = [float(x.backend_data["cost"]) for x in r_.scores]
        cap["ok"] = [bool(x.quality.accepted) for x in r_.scores]
        return r_
    loc.mgr.plan, loc.scorer.score = plan_cap, score_cap
    dbg = open(os.path.join(out, "debug.jsonl"), "w")
    vt = float(arg("v_target", "5"))
    drive = LaplineDrive(vt) if arg("planner", "lapline") == "lapline" else MidlinePursuit(vt)
    t0 = None
    log = open(os.path.join(out, "log.csv"), "w", newline="")
    w = csv.writer(log)
    w.writerow(["t", "gt_x", "gt_y", "gt_yaw", "est_x", "est_y", "est_yaw", "Pxx", "Pyy", "dr_x", "dr_y", "v", "yaw_rate",
                "throttle", "steer", "brake", "map_n"])
    noise = arg("noise", "0") == "1"                 # real-car-level errors on top of FSDS's near-perfect sensors
    nrng = np.random.default_rng(11)
    gyro_bias = 0.01
    next_percep, next_plan, last_t, dr = 0.0, 0.0, None, None
    path_world = np.zeros((0, 2)); th = steer = br = 0.0
    trail = {"gt": [], "est": [], "dr": []}
    pending, shared = {}, {"map": (np.zeros((0, 2)), np.zeros(0, int)), "ctrl": (0.0, 0.0, 0.0, 0.0), "dropped": 0,
                           "dr": np.zeros(3), "path_world": np.zeros((0, 2))}
    plock, mlock, wake, stop = threading.Lock(), threading.Lock(), threading.Event(), threading.Event()
    lat = []

    def slow_loop():
        while not stop.is_set():
            wake.wait(0.1); wake.clear()
            with plock:
                item = pending.pop("frame", None)
                pending["_busy"] = item is not None
            if item is None:
                continue
            tr_, gt_, obs_, ocls_ = item
            st_ = f.state_at(tr_)
            if st_ is None:
                continue
            prior, P3 = st_
            w0 = time.perf_counter()
            cap.clear()
            res = loc.process(tr_, obs_, ocls_, prior, P3)
            acc = None
            if res.z is not None:
                o = f.process(Measurement(res.t, res.z, res.R))
                acc = bool(o.accepted)
                if o.accepted:
                    loc.on_posterior(res.ctx, o.pose_post, np.asarray(o.cov_post), soft=o.reason == "soft_accepted")
                else:
                    loc.on_rejected(res.ctx)
            mx, mc, _ = loc.confirmed_landmarks()
            with mlock:
                shared["map"] = (mx.copy(), mc.copy())
            lat.append(time.perf_counter() - w0)
            sx = f.latest()
            with plock:
                th_, st2, br_, v_ = shared["ctrl"]; dr_ = shared["dr"]; pw = shared["path_world"]
                pending["_busy"] = False
            rec = {"t": round(tr_, 3), "gt": gt_.round(4).tolist(), "prior": np.asarray(prior).round(4).tolist(),
                   "P_prior": np.sqrt(np.diag(P3)).round(4).tolist(), "reason": res.reason,
                   "z": None if res.z is None else res.z.round(4).tolist(),
                   "R": None if res.R is None else np.sqrt(np.diag(res.R)).round(4).tolist(), "accepted": acc,
                   "obs": np.round(obs_, 3).tolist(), "obs_cls": np.asarray(ocls_).tolist(), "hyp": cap.get("poses"),
                   "cost": cap.get("cost"), "ok": cap.get("ok"), "mode": res.ctx.get("mode"),
                   "margin": res.ctx.get("ranking_margin"), "level": res.ctx.get("level"),
                   "counters": dict(loc.counters), "slow_loop_ms": round(1000 * lat[-1], 1),
                   "est": sx.x[:3].round(4).tolist(), "P": np.sqrt(np.diag(sx.P[:3, :3])).round(4).tolist(),
                   "dr": np.asarray(dr_).round(4).tolist(), "v": round(v_, 3), "throttle": round(th_, 3),
                   "steer": round(st2, 3), "brake": round(br_, 3), "map": np.round(mx, 3).tolist(),
                   "map_cls": np.asarray(mc).tolist(), "path_world": np.round(pw, 3).tolist(),
                   "bias": round(float(sx.x[3]), 5), "scale": round(float(sx.x[4]), 5)}
            dbg.write(json.dumps(rec) + chr(10)); dbg.flush()

    worker = threading.Thread(target=slow_loop, name="sgmh-slow-loop", daemon=True)
    worker.start()
    try:
        while True:
            imu, gss, st = cli.imu(), cli.gss(), cli.car_state()
            t = imu["time_stamp"] * 1e-9
            if t0 is None:
                t0 = t
                gt = np.array(pose_from_state(st))
                f.initialize(0.0, gt)                    # start pose known (FS: map frame = start pose)
                dr = np.array([gt[0], gt[1], gt[2], 0.0, 0.0])
                last_t = 0.0
                continue
            tr = t - t0
            if tr <= last_t + 1e-4:
                continue
            v = math.hypot(gss["linear_velocity"]["x_val"], gss["linear_velocity"]["y_val"])
            yaw_rate = imu["angular_velocity"]["z_val"]            # FSDS IMU: z up, CCW positive
            if noise and last_t is not None:
                gyro_bias += nrng.normal(0, 0.001 * math.sqrt(max(tr - last_t, 1e-3)))
                v = v * 1.02 + nrng.normal(0, 0.05)
                yaw_rate = yaw_rate + gyro_bias + nrng.normal(0, 0.01)
            f.predict(tr, v, yaw_rate)
            dr = propagate_nominal(dr, tr - last_t, v, yaw_rate)
            dt, last_t = tr - last_t, tr
            gt = np.array(pose_from_state(st))
            if tr >= next_percep:                                  # hand the newest frame to the slow loop
                next_percep = tr + 0.1
                obs, ocls = proxy.observe(gt)
                with plock:
                    pending["frame"] = (tr, gt.copy(), obs, ocls)
                    shared["dropped"] += int("frame" in pending and pending.get("_busy", False))
                wake.set()
            s = f.latest()
            with mlock:
                map_xy, map_cls = shared["map"]
            if len(map_xy) < 4:                                    # bootstrap: plan on what is seen right now
                obs, ocls = proxy.observe(gt)
                map_xy = (obs @ rot(s.x[2]).T) + s.x[:2]; map_cls = ocls
            if tr >= next_plan:                                    # planner at 20 Hz, like the pp node
                next_plan = tr + 0.05
                loc_path = drive.plan(s.x[:3], map_xy, map_cls)
                path_world = loc_path @ rot(s.x[2]).T + s.x[:2]
            path = (path_world - s.x[:2]) @ rot(s.x[2])
            path = path[path[:, 0] > 0.3] if len(path) else path
            if len(path) == 0:
                path = np.array([[5.0, 0.0]])
            th, steer, br = drive.control(path, v, dt)
            cli.set_controls(th, steer, br)
            with plock:
                shared.update({"ctrl": (th, steer, br, v), "dr": dr[:3].copy(), "path_world": path_world.copy()})
            w.writerow([f"{tr:.3f}", *np.round(gt, 4), *np.round(s.x[:3], 4), f"{s.P[0, 0]:.5f}", f"{s.P[1, 1]:.5f}",
                        f"{dr[0]:.3f}", f"{dr[1]:.3f}", f"{v:.3f}", f"{yaw_rate:.4f}", f"{th:.3f}", f"{steer:.3f}",
                        f"{br:.3f}", len(map_xy)])
            if tr > seconds:
                break
    finally:
        try:
            cli.set_controls(0.0, 0.0, 1.0)
        finally:
            stop.set(); wake.set(); worker.join(timeout=5.0)
            log.close(); dbg.close()
            if lat:
                a = np.asarray(lat) * 1000
                print(f"slow loop: {len(a)} frames, latency median {np.median(a):.0f} ms, p95 {np.percentile(a, 95):.0f} ms, "
                      f"max {a.max():.0f} ms (wall clock, this machine)")
            json.dump({"esekf": f.stats, "core": loc.counters}, open(os.path.join(out, "stats.json"), "w"), indent=1)
            print("stats:", f.stats, loc.counters)
            cli.close()


if __name__ == "__main__":
    main()
