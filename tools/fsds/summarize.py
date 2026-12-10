"""Summarise FSDS runs: python tools/fsds/summarize.py tools/fsds/runs/<run> [more runs...]"""
import collections
import json
import os
import sys

import numpy as np

print(f"{'run':34s} {'dist':>5s} {'SLAM mean/p95/max [m]':>22s} {'DR mean':>8s} {'yaw p95':>8s} {'min cone':>8s} {'map':>5s}  frame results")
for run in sys.argv[1:]:
    R = [json.loads(l) for l in open(os.path.join(run, "debug.jsonl")) if l.strip()]
    if not R:
        continue
    gt = np.array([r["gt"] for r in R]); est = np.array([r["est"] for r in R]); dr = np.array([r["dr"] for r in R])
    e = np.hypot(*(est[:, :2] - gt[:, :2]).T); d = np.hypot(*(dr[:, :2] - gt[:, :2]).T)
    yaw = np.degrees(np.abs((est[:, 2] - gt[:, 2] + np.pi) % (2 * np.pi) - np.pi))
    cones = np.asarray(json.load(open(os.path.join(run, "track.json")))["cones"])
    dmin = min(np.min(np.hypot(*(cones - p[:2]).T)) for p in gt)
    dist = np.sum(np.hypot(*np.diff(gt[:, :2], axis=0).T))
    res = collections.Counter(r["reason"] for r in R)
    print(f"{os.path.basename(run):34s} {dist:5.0f} {e.mean():8.2f}/{np.percentile(e, 95):5.2f}/{e.max():5.2f} {d.mean():8.2f} "
          f"{np.percentile(yaw, 95):7.1f}° {dmin:8.2f} {len(R[-1]['map']):5d}  {dict(res)}")
