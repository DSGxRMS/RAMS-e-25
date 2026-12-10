"""Closed loop through the real slow-loop core (SgmhLocaliser) and the async ESEKF, no ROS (numpy only).

Synthetic oval, cones every 3 m on both sides (blue left, yellow right), wheel/gyro readings with noise, scale
error and gyro bias (esekf_core.NoisyOdometrySim), cone observations in a 15 m x 16 m forward box with noise,
10 % misses and occasional false positives, perception every 0.2 s, corrections applied 0.15 s late.
"""
import math

import numpy as np

from sgmh_slam.async_esekf import AsyncEsekf, Measurement
from sgmh_slam.esekf_core import EsekfConfig, NoisyOdometrySim, propagate_nominal
from sgmh_slam.mapping import rot
from sgmh_slam.sgmh_core import SgmhLocaliser
from sgmh_slam.hypothesis_scoring import ColourNNScoringBackend, ReferenceConstellation, ScoringRequest, predict_candidates


def _oval():
    a, b = 40.0, 25.0
    th = np.linspace(0, 2 * np.pi, 4000)
    cx, cy = a * np.cos(th), b * np.sin(th)
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(cx), np.diff(cy)))])
    L = s[-1]
    cen = lambda d: np.array([np.interp(d % L, s, cx), np.interp(d % L, s, cy)])
    cones, cols = [], []
    for d in np.arange(0, L, 3.0):
        p, q = cen(d), cen(d + 0.3)
        tv = (q - p) / np.linalg.norm(q - p)
        nv = np.array([-tv[1], tv[0]])
        cones += [p + 1.7 * nv, p - 1.7 * nv]
        cols += [1, 0]                                   # perception ids: 1 blue (left), 0 yellow (right)
    return cen, np.array(cones), np.array(cols)


def run_loop(known_map=True, T=30.0, seed=3):
    rng = np.random.default_rng(seed)
    cen, cones, cols = _oval()

    def pose_at(t):
        p, q = cen(8.0 * t), cen(8.0 * t + 0.5)
        return np.array([p[0], p[1], math.atan2(q[1] - p[1], q[0] - p[0])])

    loc = SgmhLocaliser({"seed": seed})
    if known_map:
        loc.map.add(cones, 0, confirmed=True, colours=cols)
    f = AsyncEsekf(EsekfConfig(sigma_v=0.05, sigma_omega=0.01, sigma_lat=0.10, sigma_bias_walk=0.001,
                               sigma_scale_walk=0.001), forced_policy="shift")
    sim = NoisyOdometrySim(seed=seed, sigma_v=0.05, sigma_omega=0.01, v_scale_error=0.02, gyro_bias=0.01, bias_walk=0.001)
    p0 = pose_at(0.0)
    f.initialize(0.0, p0)
    dr = np.array([p0[0], p0[1], p0[2], 0.0, 0.0])
    prev, pending, errs, errs_dr = p0, [], [], []
    for k in range(1, int(T / 0.01) + 1):
        t = k * 0.01
        gt = pose_at(t)
        v, w = sim.measure(prev, gt, 0.01)
        prev = gt
        f.predict(t, v, w)
        dr = propagate_nominal(dr, 0.01, v, w)
        if k % 20 == 0:                                  # perception at 5 Hz
            loc_xy = (cones - gt[:2]) @ rot(gt[2])
            m = (loc_xy[:, 0] > 0.2) & (loc_xy[:, 0] < 15) & (np.abs(loc_xy[:, 1]) < 8) & (rng.random(len(cones)) > 0.1)
            obs = loc_xy[m] + rng.normal(0, 0.05, (int(m.sum()), 2))
            oc = cols[m].copy()
            if rng.random() < 0.3:
                obs = np.vstack([obs, [rng.uniform(3, 12), rng.uniform(-6, 6)]]); oc = np.append(oc, -1)
            prior, P3 = f.state_at(t)
            res = loc.process(t, obs, oc, prior, P3)
            if res.z is not None:
                pending.append((t + 0.15, res))
        while pending and pending[0][0] <= t + 1e-9:
            _, res = pending.pop(0)
            out = f.process(Measurement(res.t, res.z, res.R))
            if out.accepted:
                loc.on_posterior(res.ctx, out.pose_post, np.asarray(out.cov_post), soft=out.reason == "soft_accepted")
            else:
                loc.on_rejected(res.ctx)
        if k % 10 == 0:
            s = f.latest()
            errs.append(float(np.hypot(*(s.x[:2] - gt[:2]))))
            errs_dr.append(float(np.hypot(*(dr[:2] - gt[:2]))))
    return np.array(errs), np.array(errs_dr), loc


def test_scorer_prefers_the_true_pose():
    _, cones, cols = _oval()
    truth = np.array([30.0, -14.0, 0.6])
    obs = (cones - truth[:2]) @ rot(truth[2])
    m = (obs[:, 0] > 0.2) & (obs[:, 0] < 15) & (np.abs(obs[:, 1]) < 8)
    poses = [truth, truth + [0.4, 0, 0], truth + [0, -0.4, 0], truth + [0, 0, 0.05], truth + [0.3, 0.3, -0.04]]
    cands = predict_candidates(cones, cols, poses, 0.0, 1)
    req = ScoringRequest(ReferenceConstellation(obs[m], 0.0, 1, cols[m]), cands, frame_info={"kernel_xy": 0.15})
    res = ColourNNScoringBackend(pred_recall_min=0.6).score(req)
    assert res.ranked_hypotheses[0] == 0
    assert res.scores[0].quality.accepted


def test_known_map_closed_loop():
    e, e_dr, loc = run_loop(known_map=True)
    assert loc.counters["submitted"] > 100
    # measured (seed 3): mean 0.43 m, max 0.90 m, dead reckoning 5.2 m
    assert e.mean() < 0.6 and e.max() < 1.5, (e.mean(), e.max())
    assert e.mean() < 0.15 * e_dr.mean()


def test_online_map_beats_dead_reckoning():
    e, e_dr, loc = run_loop(known_map=False)
    assert loc.map.confirmed()[1].shape[0] > 20       # the map grows from scratch
    # measured (seed 3): mean 2.1 m vs dead reckoning 5.2 m (no loop closure yet)
    assert e.mean() < 0.5 * e_dr.mean(), (e.mean(), e_dr.mean())
