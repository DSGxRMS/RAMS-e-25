#!/usr/bin/env python3
"""
make_skidpad_perturbed.py  -  the EUFS skidpad with a few cones out of place (to test pp_skidpad_tels)

    source the EUFS workspace (rams_abh does it), then:
    python3 tools/make_skidpad_perturbed.py                    # seed 1: 6 cones, sigma 0.15 m -> track skidpad_p1
    python3 tools/make_skidpad_perturbed.py --seed 7 --n 4 --sigma 0.2
    python3 tools/make_skidpad_perturbed.py --seed 3 --shift 0.3   # also move one whole circle 0.3 m

Real skidpads are never laid out perfectly. This copies the installed EUFS skidpad (launch, world,
model, csv) to a new track `skidpad_p<seed>` (or --name) and moves `--n` randomly chosen blue/yellow
cones (half on each circle, inner or outer boundary) by a Gaussian offset N(0, sigma^2) in x and in y (clipped to --max-move). Everything else stays
as in EUFS: car start, orange cones, the big orange cones. The seed makes it repeatable.
  --shift D   also moves every cone of one circle (--shift-side right|left) by D m, i.e. a circle
              laid out a bit off the rule position (tests the planner's circle fit)
  --keep-duplicates   EUFS's skidpad model lists one blue and one yellow cone twice (same pose);
              by default the copy is dropped so the moved cone is not doubled
The moved cones are printed and written to <name>_moved.txt next to the csv. Then pick the new track
in the EUFS launcher and run the skidpad stack as usual.
"""
import argparse
import math
import os
import re
import shutil
import sys

import numpy as np

URI_TAG = {"blue_cone": "blue", "yellow_cone": "yellow", "orange_cone": "orange", "big_cone": "big_orange"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n", type=int, default=6, help="number of blue/yellow cones to move (default 6)")
    ap.add_argument("--sigma", type=float, default=0.15, help="std dev of the offset in x and in y [m] (default 0.15)")
    ap.add_argument("--max-move", type=float, default=0.5, help="largest offset of one cone [m] (default 0.5)")
    ap.add_argument("--shift", type=float, default=0.0, help="also move one whole circle by this much [m]")
    ap.add_argument("--shift-side", choices=("right", "left"), default="right")
    ap.add_argument("--keep-duplicates", action="store_true")
    ap.add_argument("--name", default=None, help="track name (default skidpad_p<seed>)")
    ap.add_argument("--eufs-src", default=None, help="EUFS eufs_tracks source folder (default $EUFS_MASTER/eufs_tracks)")
    a = ap.parse_args()
    name = a.name or f"skidpad_p{a.seed}"

    try:
        from ament_index_python.packages import get_package_share_directory
        share = get_package_share_directory("eufs_tracks")
    except Exception as exc:
        sys.exit(f"EUFS not found ({exc}). Source the EUFS workspace (rams_abh) first.")
    src_files = [os.path.join(share, *p) for p in (("launch", "skidpad.launch"), ("worlds", "skidpad.world"),
                                                    ("models", "skidpad", "model.sdf"), ("models", "skidpad", "model.config"))]
    miss = [f for f in src_files if not os.path.exists(f)]
    if miss:
        sys.exit(f"EUFS skidpad files not found: {miss}")

    sdf = open(src_files[2]).read()
    incs = list(re.finditer(r"<include>.*?</include>", sdf, re.S))
    cones = []                     # [tag, x, y, rest-of-pose, include text]
    for m in incs:
        t = m.group(0)
        uri = re.search(r"model://(\w+)", t).group(1)
        pose = re.search(r"<pose>(.*?)</pose>", t).group(1).split()
        cones.append([URI_TAG.get(uri, uri), float(pose[0]), float(pose[1]), pose[2:], t])
    if not a.keep_duplicates:
        seen, keep = set(), []
        for c in cones:
            k = (c[0], round(c[1], 3), round(c[2], 3))
            if k not in seen:
                seen.add(k)
                keep.append(c)
        dropped = len(cones) - len(keep)
        cones = keep
    else:
        dropped = 0

    # the two circles: blue/yellow cones split by the side of the car's start line (EUFS: start at
    # x = 0 heading +y, the crossing at the origin, the right circle at x > 0)
    launch = open(src_files[0]).read()
    getarg = lambda n, d: float(re.search(r'<arg name="%s" default="([^"]*)"' % n, launch).group(1)) if re.search(r'<arg name="%s" default="' % n, launch) else d
    sx, sy, syaw = getarg("x", 0.0), getarg("y", -14.4), getarg("yaw", math.pi / 2)
    hx, hy = math.cos(syaw), math.sin(syaw)
    lat = lambda c: -(c[1] - sx) * hy + (c[2] - sy) * hx          # > 0: left of the start heading
    rng = np.random.default_rng(a.seed)
    moved = []
    if a.shift:
        for c in cones:
            if c[0] in ("blue", "yellow") and ((lat(c) < -2.5) if a.shift_side == "right" else (lat(c) > 2.5)):
                c[1] += a.shift
                c[2] += a.shift
        moved.append(f"whole {a.shift_side} circle shifted by ({a.shift:+.2f}, {a.shift:+.2f}) m")
    # the moved cones are split between the two circles (right / left of the entry line), so both
    # circles get some; within a circle any blue or yellow cone (inner or outer boundary) can move
    pool_r = [i for i, c in enumerate(cones) if c[0] in ("blue", "yellow") and lat(c) < 0]
    pool_l = [i for i, c in enumerate(cones) if c[0] in ("blue", "yellow") and lat(c) >= 0]
    n_r = (a.n + 1) // 2
    pick = list(rng.choice(pool_r, min(n_r, len(pool_r)), replace=False)) + \
        list(rng.choice(pool_l, min(a.n - n_r, len(pool_l)), replace=False))
    for i in pick:
        d = rng.normal(0.0, a.sigma, 2)
        nd = float(np.hypot(*d))
        if nd > a.max_move:
            d *= a.max_move / nd
        c = cones[i]
        moved.append(f"{'right' if lat(c) < 0 else 'left ':<5} circle {c[0]:<6} cone at ({c[1]:7.3f}, {c[2]:7.3f}) moved by ({d[0]:+.3f}, {d[1]:+.3f}) = {np.hypot(*d):.2f} m")
        c[1] += float(d[0])
        c[2] += float(d[1])

    # ---- write the track
    head = sdf[:incs[0].start()]
    tail = sdf[incs[-1].end():]
    body = []
    for k, c in enumerate(cones):
        t = re.sub(r"<pose>.*?</pose>", "<pose>%.4f %.4f %s</pose>" % (c[1], c[2], " ".join(c[3])), c[4], count=1)
        body.append("\n\n    " + t)
    out = {
        ("launch", name + ".launch"): launch.replace("worlds/skidpad.world", f"worlds/{name}.world"),
        ("worlds", name + ".world"): open(src_files[1]).read().replace("<world name='skidpad'>", f"<world name='{name}'>")
                                                          .replace("model://skidpad<", f"model://{name}<"),
        ("models", name, "model.sdf"): head.rstrip() + "".join(body) + "\n" + tail.lstrip("\n"),
        ("models", name, "model.config"): open(src_files[3]).read().replace("<name>skidpad</name>", f"<name>{name}</name>")
                                                          .replace("Model for the skidpad event at Formula Student",
                                                                   f"EUFS skidpad with displaced cones (seed {a.seed})"),
    }
    rows = ["tag,x,y,direction,x_variance,y_variance,xy_covariance"]
    rows += [f"{c[0]},{c[1]:.4f},{c[2]:.4f},0,0.01,0.01,0.0" for c in cones if c[0] in URI_TAG.values()]
    rows.append(f"car_start,{sx},{sy},{syaw},0.0,0.0,0.0")
    out[("csv", name + ".csv")] = "\n".join(rows) + "\n"
    out[("csv", name + "_moved.txt")] = (f"{name}: seed {a.seed}, n {a.n}, sigma {a.sigma} m, max {a.max_move} m"
                                         f"{', duplicates dropped: %d' % dropped if dropped else ''}\n" + "\n".join(moved) + "\n")
    for rel, text in out.items():
        p = os.path.join(share, *rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w").write(text)
    src = a.eufs_src or (os.path.join(os.environ["EUFS_MASTER"], "eufs_tracks") if os.environ.get("EUFS_MASTER") else None)
    if src and os.path.isdir(os.path.join(src, "launch")):
        for rel in out:
            os.makedirs(os.path.dirname(os.path.join(src, *rel)), exist_ok=True)
            shutil.copyfile(os.path.join(share, *rel), os.path.join(src, *rel))
    else:
        src = None
    print(out[("csv", name + "_moved.txt")].rstrip())
    print(f"-> track '{name}' in {share}" + (f" and {src}" if src else "") + ". Restart the EUFS launcher and pick it.")


if __name__ == "__main__":
    main()
