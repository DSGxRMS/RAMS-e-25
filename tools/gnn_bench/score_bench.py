"""Score hypothesis rankers on tools/gnn_bench/data. Lower score = better candidate.

Metrics per (view, level, semantics): top-1/top-2 vs the candidate with the smallest d_obs, mean rank of
the best, Spearman(score, d_obs), selected d_obs, regret = selected - best (median, p95), and
catastrophic rate = P(selected d_obs > 1.0 m while best < 0.5 m).

Scorers: random, prior_closest (no perception), nn_colour (ref->cand truncated NN, colour aware),
chamfer_colour (symmetric), and optional 'gnn' (fsmatch checkpoint; needs torch, run separately).
Usage: python tools/gnn_bench/score_bench.py [data_dir] [scorers=random,prior_closest,nn_colour,chamfer_colour]
"""
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr


def _nn(a_xy, a_c, b_xy, b_c, trunc, colour):
    if len(a_xy) == 0:
        return trunc
    if len(b_xy) == 0:
        return trunc
    d = np.full(len(a_xy), trunc)
    if not colour:
        dd, _ = cKDTree(b_xy).query(a_xy)
        return float(np.mean(np.minimum(dd, trunc)))
    for g in np.unique(a_c):
        am = a_c == g
        bm = (b_c == g) | (b_c < 0) if g >= 0 else np.ones(len(b_xy), bool)
        if bm.sum() == 0:
            continue
        dd, _ = cKDTree(b_xy[bm]).query(a_xy[am])
        d[am] = np.minimum(dd, trunc)
    return float(np.mean(d))


def frames(scene, sem):
    ref = (np.asarray(scene["ref"]["xy"], float).reshape(-1, 2), np.asarray(scene["ref"]["cls"], int))
    c = [(np.asarray(f["xy"], float).reshape(-1, 2), np.asarray(f["cls"], int)) for f in scene[sem]]
    return ref, c


SCORERS = {
    "random": lambda sc, sem, rng: rng.random(5),
    "prior_closest": lambda sc, sem, rng: [np.hypot(*(np.asarray(c[:2]) - np.asarray(sc["prior"][:2]))) for c in sc["cands"]],
    "nn_colour": lambda sc, sem, rng: [_nn(*frames(sc, sem)[0], *f, 1.0, True) for f in frames(sc, sem)[1]],
    "chamfer_colour": lambda sc, sem, rng: [0.5 * (_nn(*frames(sc, sem)[0], *f, 1.0, True) + _nn(*f, *frames(sc, sem)[0], 1.0, True))
                                            for f in frames(sc, sem)[1]],
}


def evaluate(scenes, scores):
    t1 = t2 = 0; ranks, rhos, sel, reg, cat = [], [], [], [], []
    for sc, s in zip(scenes, scores):
        d = np.array([t["d_obs_m"] for t in sc["targets"]])
        s = np.asarray(s, float)
        b, k = int(np.nanargmin(d)), int(np.argmin(s))
        order = np.argsort(s)
        t1 += k == b; t2 += b in order[:2]
        ranks.append(int(np.where(order == b)[0][0]) + 1)
        if np.ptp(s) > 0:
            rhos.append(spearmanr(s, d).correlation)
        sel.append(d[k]); reg.append(d[k] - d[b]); cat.append(d[k] > 1.0 and d[b] < 0.5)
    n = len(scenes)
    return {"n": n, "top1": t1 / n, "top2": t2 / n, "mean_rank": float(np.mean(ranks)),
            "spearman": float(np.nanmean(rhos)) if rhos else float("nan"),
            "sel_dobs_median": float(np.median(sel)), "regret_median": float(np.median(reg)),
            "regret_p95": float(np.percentile(reg, 95)), "catastrophic_rate": float(np.mean(cat))}


def rejection_auc(scores_valid, scores_invalid):
    """AUC for 'best score in scene' separating scenes with a good candidate from scenes with none."""
    a = np.asarray([np.min(s) for s in scores_valid]); b = np.asarray([np.min(s) for s in scores_invalid])
    return float(np.mean(a[:, None] < b[None, :]) + 0.5 * np.mean(a[:, None] == b[None, :]))


def ambiguity_margin(scores):
    """Relative gap between best and second-best score (small = the scorer reports a near-tie)."""
    out = []
    for s in scores:
        q = np.sort(np.asarray(s, float))
        out.append((q[1] - q[0]) / max(abs(q[0]), abs(q[1]), 1e-9))
    return np.asarray(out)


if __name__ == "__main__":
    data = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("scorers=") else os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    names = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("scorers=")), "random,prior_closest,nn_colour,chamfer_colour").split(",")
    rows = []
    for fn in sorted(os.listdir(data)):
        if not fn.endswith(".json"):
            continue
        scenes = json.load(open(os.path.join(data, fn)))
        view, level = fn[:-5].split("_", 1)
        for sem in ("pred", "reobs"):
            for name in names:
                rng = np.random.default_rng(0)
                sc = [SCORERS[name](s, sem, rng) for s in scenes]
                r = {"view": view, "level": level, "sem": sem, "scorer": name, **evaluate(scenes, sc)}
                rows.append(r)
                print(f"{view:8s} {level:9s} {sem:5s} {name:15s} top1={r['top1']*100:5.1f}% top2={r['top2']*100:5.1f}% "
                      f"rank={r['mean_rank']:.2f} rho={r['spearman']:.2f} regret med/p95={r['regret_median']:.3f}/{r['regret_p95']:.3f} m "
                      f"catastrophic={r['catastrophic_rate']*100:.1f}%", flush=True)
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"), exist_ok=True)
    json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "baselines.json"), "w"), indent=1)
