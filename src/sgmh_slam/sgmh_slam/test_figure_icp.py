"""
Smoke test for the constellation-figure architecture (does it RUN end to end; accuracy is checked later).

Same oval / cones / noise as test_nodes_stub.py, but both slow-loop workers are emulated in-process with
their real functions:   sampler_worker.*  ->  connector_worker.build_constellations / write_frame_outputs
and the SLAM node runs with use_figure_icp=True.
"""
import math
import shutil
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, "/home/claude/tests")
sys.path.insert(0, "/home/claude")
import ros_stubs  # noqa: F401  (installs fake rclpy / msgs)
from ros_stubs import Msg

import sgmh_slam.connector_worker as cw
import sgmh_slam.esekf_node as en
import sgmh_slam.hypothesis_node as hn
import sgmh_slam.sampler_worker as sw
import sgmh_slam.slam_core as sc
from sgmh_slam.scan_matching import rot

USE_FIGURE = (sys.argv[1] != "off") if len(sys.argv) > 1 else True

if sc.RUNTIME_DIR.exists():
    shutil.rmtree(sc.RUNTIME_DIR)
sc.RUNTIME_DIR.mkdir(exist_ok=True)

E = en.EsekfNode()
S = hn.SlamNode()
S.params["wait_for_workers"] = False
S.params["use_figure_icp"] = USE_FIGURE

# ---- synthetic oval -------------------------------------------------------------------------
a, b = 40.0, 25.0
th = np.linspace(0, 2 * np.pi, 4000)
cx, cy = a * np.cos(th), b * np.sin(th)
s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(cx), np.diff(cy)))])
L = s[-1]
cen = lambda sd: np.array([np.interp(sd % L, s, cx), np.interp(sd % L, s, cy)])


def pose_at(t):
    p, q = cen(8 * t), cen(8 * t + 0.5)
    return p[0], p[1], math.atan2(q[1] - p[1], q[0] - p[0])


cones = []
for sd in np.arange(0, L, 3.0):
    p, q = cen(sd), cen(sd + 0.3)
    tv = (q - p) / np.linalg.norm(q - p)
    nv = np.array([-tv[1], tv[0]])
    cones += [p + 1.7 * nv, p - 1.7 * nv]
cones = np.array(cones)
rng = np.random.default_rng(0)


def stamp(m, t):
    m.header.stamp.sec = int(t)
    m.header.stamp.nanosec = int(round((t % 1) * 1e9))


# ---- in-process sampler + connector ---------------------------------------------------------
base_block = sc.build_base_block()
tracks, next_id = [], 0
learned_edges = set()


def run_workers(frame):
    global next_id
    state = sc.read_state()
    hyp_frame, hyps = sc.read_hypotheses()
    raw_frame, raw = sc.read_raw_cones()
    assert state.frame == hyp_frame == raw_frame == frame, (state.frame, hyp_frame, raw_frame, frame)
    _, next_id = sw.assign_persistent_cone_ids(raw, state, tracks, next_id)
    local_df = sw.tracked_cones_in_local_frame(tracks, state)
    visible = sc.cones_in_view(local_df)
    grid = sw.downsample_points(sc.world_to_local(sc.rolling_world_grid(state, base_block), state), sw.MAX_LOCAL_GRID_SAMPLES)
    circle = sw.downsample_points(
        sc.magnetic_field_samples(visible[["x", "y"]].to_numpy(), num_rays=10, samples_per_ray=5, seed=42),
        sw.MAX_CIRCLE_SAMPLES)
    all_samples = np.vstack([grid, circle]) if len(circle) else grid
    data = dict(
        frame=np.array([frame]),
        state_pose=np.array([state.car_x, state.car_y, state.heading]),
        hypotheses=hyps,
        all_samples=all_samples,
        tracked_cones=local_df[["cone_id", "x", "y"]].to_numpy(dtype=float),
        visible_cones=visible[["cone_id", "x", "y"]].to_numpy(dtype=float),
    )
    out = cw.build_constellations(data, learned_edges)
    cw.write_frame_outputs(out)
    return out


# ---- drive ----------------------------------------------------------------------------------
nmeas = nupd = 0
last_out = None
import os
NTICKS = int(os.environ.get("NTICKS", "1000"))
for k in range(0, NTICKS + 1):
    t = k * 0.01
    x, y, yaw = pose_at(t)
    g = Msg(); stamp(g, t)
    g.pose.pose.position.x = x; g.pose.pose.position.y = y
    g.pose.pose.orientation.z = math.sin(yaw / 2); g.pose.pose.orientation.w = math.cos(yaw / 2)
    E._odom_cb(g)
    for m in E.pubs["/esekf/odom"][-1:]:
        S._esekf_cb(m)
    E.pubs["/esekf/odom"].clear()
    if k > 0 and k % 25 == 0:
        loc = (cones - [x, y]) @ rot(yaw)
        mk = (loc[:, 0] > 0.2) & (loc[:, 0] < 15) & (abs(loc[:, 1]) < 8)
        loc = loc[mk] + rng.normal(0, 0.05, (mk.sum(), 2))
        c = Msg(); stamp(c, t); c.pts = [tuple(r) for r in loc]
        S._cones_cb(c)
        if USE_FIGURE and S._frame in S._pending:
            last_out = run_workers(S._frame)
            S._trigger_cb(Msg(data=S._frame))
        for m in S.pubs["/slam/pose_measurement"]:
            E._meas_cb(m); nmeas += 1
        S.pubs["/slam/pose_measurement"].clear()
        for m in E.pubs["/esekf/update_result"]:
            S._update_result_cb(m); nupd += 1
        E.pubs["/esekf/update_result"].clear()

print(f"use_figure_icp={USE_FIGURE}")
print("measurements", nmeas, "posterior updates", nupd, S._counters, "map", S._map.size)
E._log_cb(); print(E.log[-1])
print([l for l in S.log if "[ICP]" in l][-1])

if USE_FIGURE:
    n_post = sum(f.posterior for f in S._figs._figs.values())
    print(f"figures stored={len(S._figs)} posterior={n_post}")
    r_pts, r_nrm, frm = S._figs.route_target(exclude_frame=S._frame + 1, last_n=12)
    print(f"route target points={len(r_pts)} from frames {sorted(set(frm.tolist()))[:6]}...")
    summ = S._icp_summary
    print("last frame per-hypothesis route_matches:", [h["route_matches"] for h in summ],
          "route_source_points:", [h["route_source_points"] for h in summ],
          "route_target_points:", summ[0]["route_target_points"])
    # birth guard: every landmark must sit near a real cone (route points never enter the map)
    d, _ = cKDTree(cones).query(S._map.pos)
    print(f"map landmarks={S._map.size}  >0.5 m from any real cone: {(d > 0.5).sum()}")
    assert last_out is not None and len(last_out["hypothesis_outputs"]) > 0
    files = sorted(p.name for p in sc.FIGURES_DIR.iterdir())
    print(f"figure snapshots on disk={len(files)} (newest {files[-1]})")

if USE_FIGURE and os.environ.get("INSPECT"):
    fig = S._figs.get(S._frame)
    print("variants:", sorted(fig.variants), "main route pts:", len(fig.route_pts),
          {k: len(v[0]) for k, v in fig.variants.items()})
    payload = sc.read_figure(S._frame)
    print("payload main routes:", len(payload["routes"]), "hyp routes:",
          [(h["index"], len(h["routes"]), len(h["cones"])) for h in payload["hypotheses"]], "main cones", len(payload["cones"]))
