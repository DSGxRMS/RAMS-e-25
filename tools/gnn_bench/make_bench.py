"""Realistic hypothesis-ranking benchmark (numpy only).

Scene: random pose on a track (never forced to the start line), one noisy observation (reference).
Five candidates: the prior is truth ⊕ N(0, Σ_prior), candidates are prior ⊕ N(0, Σ_cand). So no candidate is
guaranteed to be good and none is guaranteed to be obviously best. Candidate frames come in two semantics:
  pred  - deployment: ground-truth map cones predicted (noise-free) from the candidate pose
  reobs - fsmatch training style: the track re-observed from the candidate pose with fresh sensor noise
Levels (σxy m, σθ rad), physically separate units:
  easy      prior (1.0, 0.10)  cand (1.0, 0.10)
  moderate  prior (0.3, 0.03)  cand (0.3, 0.03)
  hard      prior (0.1, 0.01)  cand (0.1, 0.01)
  novalid   prior shifted 3–6 m along track (all candidates bad)     cand (0.3, 0.03)
  ambiguous repetitive tracks, prior shifted one chicane period along the straight, cands span both modes
Views: rect (SLAM: x 0.2–15, |y|<8) and ring360 (fsmatch training: 360°, 20 m).
Targets (evaluation only): translation error, yaw error, and observation-aware displacement
  d_obs = RMS over truly visible cones of |p_true_body - p_cand_body| (how wrong the predicted scene is).

Usage: python tools/gnn_bench/make_bench.py [n_per_level=150] [out=tools/gnn_bench/data]
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "sgmh_sim"))
from sgmh_sim.geometry import compose, rot, wrap, world_to_body  # noqa: E402
from sgmh_sim.sensors import ConeSensor, ConeSensorConfig  # noqa: E402
from sgmh_sim.tracks import make_track  # noqa: E402

LEVELS = {"easy": ((1.0, 0.10), (1.0, 0.10)), "moderate": ((0.3, 0.03), (0.3, 0.03)),
          "hard": ((0.1, 0.01), (0.1, 0.01)), "novalid": (None, (0.3, 0.03)), "ambiguous": (None, (0.3, 0.03)),
          "periodic": (None, (0.02, 0.002))}
VIEWS = {"rect": dict(view="rect", x_min=0.2, x_max=15.0, y_abs_max=8.0),
         "ring360": dict(view="fov", fov_deg=360.0, range_max=20.0)}


class _T:  # minimal truth carrier for ConeSensor.observe
    def __init__(self, pose, t=0.0):
        self.pose, self.yaw, self.t = np.asarray(pose, float), float(pose[2]), t


def visible_mask(loc, view):
    v = VIEWS[view]
    if v["view"] == "rect":
        return (loc[:, 0] > v["x_min"]) & (loc[:, 0] < v["x_max"]) & (np.abs(loc[:, 1]) < v["y_abs_max"])
    r = np.hypot(*loc.T)
    return (r > 0.3) & (r < v["range_max"])


def predict_frame(track, pose, view):
    loc = world_to_body(track.cones_xy, pose)
    m = visible_mask(loc, view)
    return loc[m], track.cones_class[m]


def d_obs(track, truth, cand, view):
    loc_t = world_to_body(track.cones_xy, truth)
    m = visible_mask(loc_t, view)
    if not m.any():
        return float("nan")
    loc_c = world_to_body(track.cones_xy[m], cand)
    return float(np.sqrt(np.mean(np.sum((loc_t[m] - loc_c) ** 2, axis=1))))


def along_track_shift(track, s, ds):
    p = track.point(s + ds)[0]
    return np.array([p[0], p[1], track.heading(s + ds)[0]])


def make_scene(rng, level, view, track_pool):
    fams = ["repetitive"] if level == "ambiguous" else ["gentle", "technical", "repetitive", "adjacent"]
    if level == "periodic":
        fams = ["periodic"]
    track = track_pool[(fams[rng.integers(len(fams))], int(rng.integers(6)))]
    if level == "periodic":     # middle of a straight, far from the bends (view 15-20 m)
        s = float(rng.uniform(0.5, 0.5) * 0 + track.length * rng.choice([0.25, 0.75]) + rng.uniform(-8, 8))
    else:
        s = float(rng.uniform(10.0, track.length - 10.0))
    p = track.point(s)[0]
    lat = float(rng.uniform(-0.6, 0.6))
    h = float(track.heading(s)[0])
    truth = np.array([p[0] - lat * np.sin(h), p[1] + lat * np.cos(h), wrap(h + rng.normal(0, 0.05))])
    psig, csig = LEVELS[level]
    if level == "periodic":
        # candidates: truth shifted along the straight by k * 4 m (k = 0..4, k=0 is the truth): identical views
        # except at the sensor's range limits
        ks = rng.permutation(5)
        cands = [along_track_shift(track, s, 4.0 * float(k)) for k in ks]
        cands = [np.array([c[0] - lat * np.sin(c[2]), c[1] + lat * np.cos(c[2]), truth[2]]) for c in cands]
        prior = cands[int(np.where(ks == 0)[0][0])]
    elif level == "novalid":
        prior = along_track_shift(track, s, float(rng.choice([-1, 1]) * rng.uniform(3.0, 6.0)))
    elif level == "ambiguous":
        per = 20.0  # repetitive family period ~18–24 m; shift by roughly one period
        prior = along_track_shift(track, s, float(rng.choice([-1, 1]) * per * rng.uniform(0.9, 1.1)))
    else:
        prior = compose(truth, np.array([rng.normal(0, psig[0]), rng.normal(0, psig[0]), rng.normal(0, psig[1])]))
    if level != "periodic":
        cands = [compose(prior, np.array([rng.normal(0, csig[0]), rng.normal(0, csig[0]), rng.normal(0, csig[1])]))
                 for _ in range(5)]
    if level == "ambiguous":       # make sure the true mode is represented among the candidates
        k = int(rng.integers(5))
        cands[k] = compose(truth, np.array([rng.normal(0, 0.3), rng.normal(0, 0.3), rng.normal(0, 0.03)]))
    cfg = ConeSensorConfig(**VIEWS[view], latency_s=0.0, fp_rate=0.3, colour_flip=0.03, colour_unknown=0.02)
    sensor_seed = int(rng.integers(2 ** 31))
    ref = ConeSensor(track, cfg, sensor_seed).observe(_T(truth))
    pred = [predict_frame(track, c, view) for c in cands]
    reobs = [ConeSensor(track, cfg, int(rng.integers(2 ** 31))).observe(_T(c)) for c in cands]
    tgt = [{"dt_m": float(np.hypot(*(c[:2] - truth[:2]))), "dyaw_rad": float(abs(wrap(c[2] - truth[2]))),
            "d_obs_m": d_obs(track, truth, c, view)} for c in cands]
    return {"track": track.name, "level": level, "view": view, "truth": truth.tolist(),
            "prior": prior.tolist(), "cands": [c.tolist() for c in cands],
            "ref": {"xy": ref.xy.tolist(), "cls": ref.cls.tolist()},
            "pred": [{"xy": x.tolist(), "cls": k.tolist()} for x, k in pred],
            "reobs": [{"xy": o.xy.tolist(), "cls": o.cls.tolist()} for o in reobs],
            "targets": tgt}


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "data")
    os.makedirs(out, exist_ok=True)
    pool = {(f, s): make_track(f, 1000 + s) for f in ("gentle", "technical", "repetitive", "adjacent", "periodic") for s in range(6)}
    rng = np.random.default_rng(2026)
    for view in VIEWS:
        for level in [l for l in LEVELS if (len(sys.argv) < 4 or l in sys.argv[3].split(","))]:
            scenes = [make_scene(rng, level, view, pool) for _ in range(n)]
            with open(os.path.join(out, f"{view}_{level}.json"), "w") as f:
                json.dump(scenes, f)
            best = [min(t["d_obs_m"] for t in sc["targets"]) for sc in scenes]
            second = [sorted(t["d_obs_m"] for t in sc["targets"])[1] for sc in scenes]
            print(f"{view:8s} {level:9s} n={n} best d_obs median {np.nanmedian(best):.2f} m | "
                  f"2nd/best ratio median {np.nanmedian(np.array(second) / np.maximum(best, 1e-6)):.2f}", flush=True)
