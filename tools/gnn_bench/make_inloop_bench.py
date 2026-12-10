"""Record the exact ranking problems the SGMH slow loop solves, as a benchmark for hypothesis rankers (GNN or not).

Runs the shipped sgmh_core.SgmhLocaliser + AsyncEsekf in the headless simulator (tools/sgmh_sim) on generated tracks.
At every perception frame it records what the scorer receives: the observation (car frame, cone classes) and the map
cones predicted from each of the first 5 candidate poses, then attaches each candidate's TRUE error afterwards.
Output format = tools/gnn_bench/score_bench.py format (ref / pred / targets), so any ranker can be scored on it.

  python tools/gnn_bench/make_inloop_bench.py            -> tools/gnn_bench/data_inloop/rect_inloopknown.json (+ online)
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "tools", "sgmh_sim"))
sys.path.insert(0, os.path.join(REPO, "src", "sgmh_slam"))
from sgmh_sim.geometry import world_to_body, wrap  # noqa: E402
from sgmh_sim.sensors import ConeSensor, ConeSensorConfig, MotionSensor, MotionSensorConfig  # noqa: E402
from sgmh_sim.tracks import make_track  # noqa: E402
from sgmh_sim.vehicle import BicycleDriver  # noqa: E402
from sgmh_slam.async_esekf import AsyncEsekf, Measurement  # noqa: E402
from sgmh_slam.esekf_core import EsekfConfig  # noqa: E402
from sgmh_slam.sgmh_core import SgmhLocaliser  # noqa: E402

# simulator classes (0 blue, 1 yellow, 3 large orange) -> perception ids used by the stack (1 blue, 0 yellow, 3 large orange)
SIM_TO_PERCEPTION = {0: 1, 1: 0, 2: 2, 3: 3, -1: -1}


def d_obs(cones, truth, cand):
    lt = world_to_body(cones, truth)
    m = (lt[:, 0] > 0.2) & (lt[:, 0] < 15) & (np.abs(lt[:, 1]) < 8)
    if not m.any():
        return float("nan")
    lc = world_to_body(cones[m], cand)
    return float(np.sqrt(np.mean(np.sum((lt[m] - lc) ** 2, axis=1))))


def record(fam, seed, known):
    tr = make_track(fam, seed)
    cls_all = np.array([SIM_TO_PERCEPTION.get(int(c), -1) for c in tr.cones_class])
    drv = BicycleDriver(tr, laps=1.0, v_max=10.0)
    ms = MotionSensor(MotionSensorConfig(), 100 + seed)
    cs = ConeSensor(tr, ConeSensorConfig(view="rect", latency_s=0.0), 200 + seed)
    loc = SgmhLocaliser({"seed": seed, "freeze_map": known})
    if known:
        loc.map.add(tr.cones_xy, 0, confirmed=True, colours=cls_all)
    f = AsyncEsekf(EsekfConfig(sigma_v=0.05, sigma_omega=0.01, sigma_lat=0.10, sigma_bias_walk=0.001,
                               sigma_scale_walk=0.001), forced_policy="shift")
    s0 = drv.initial()
    f.initialize(0.0, s0.pose)
    rec, cap = [], {}
    score = loc.scorer.score

    def capture(req):
        if len(req.candidates) >= 5 and "frame" not in cap:
            cap["frame"] = (np.asarray(req.reference.points), np.asarray(req.reference.colours),
                            [(np.asarray(c.predicted_points), np.asarray(c.predicted_colours), np.asarray(c.pose))
                             for c in list(req.candidates)[:5]])
        return score(req)
    loc.scorer.score = capture
    t_prev, next_m, next_p = 0.0, 0.01, 0.5
    while not drv.done:
        s = drv.step()
        if s.t + 1e-9 >= next_m:
            m = ms.measure(s, s.t - t_prev); t_prev = s.t; next_m += 0.01
            if m is not None:
                f.predict(m.t, m.v, m.w)
        if s.t + 1e-9 >= next_p:
            next_p += 0.2
            o = cs.observe(s)
            ocls = np.array([SIM_TO_PERCEPTION.get(int(c), -1) for c in o.cls])
            st = f.state_at(s.t)
            if st is None:
                continue
            cap.clear()
            res = loc.process(s.t, o.xy, ocls, *st)
            if "frame" in cap:
                obs, ocl, cands = cap["frame"]
                rec.append({"track": tr.name, "level": "inloop_known" if known else "inloop_online", "view": "rect",
                            "truth": s.pose.tolist(), "prior": np.asarray(st[0]).tolist(), "cands": [c[2].tolist() for c in cands],
                            "ref": {"xy": obs.tolist(), "cls": ocl.tolist()},
                            "pred": [{"xy": c[0].tolist(), "cls": c[1].tolist()} for c in cands],
                            "reobs": [{"xy": c[0].tolist(), "cls": c[1].tolist()} for c in cands],  # same frames; score_bench reads both
                            "targets": [{"dt_m": float(math.hypot(*(c[2][:2] - s.pose[:2]))),
                                         "dyaw_rad": float(abs(wrap(c[2][2] - s.pose[2]))),
                                         "d_obs_m": d_obs(tr.cones_xy, s.pose, c[2])} for c in cands]})
            if res.z is not None:
                out = f.process(Measurement(res.t, res.z, res.R))
                if out.accepted:
                    loc.on_posterior(res.ctx, out.pose_post, np.asarray(out.cov_post))
                else:
                    loc.on_rejected(res.ctx)
    return rec


if __name__ == "__main__":
    out_dir = os.path.join(HERE, "data_inloop")
    os.makedirs(out_dir, exist_ok=True)
    for known in (True, False):
        scenes = []
        for fam in ("gentle", "technical"):
            for seed in (0, 1):
                r = record(fam, seed, known)
                scenes += r
                print(f"{'known' if known else 'online'} {fam}-{seed}: {len(r)} frames", flush=True)
        fn = os.path.join(out_dir, f"rect_inloop{'known' if known else 'online'}.json")
        json.dump(scenes, open(fn, "w"))
        print("wrote", fn, len(scenes))
