"""
hypothesis_node.py — SLOW loop (scan-to-map data association). Never touches ground truth.

  /esekf/odom ──► pose history (pose + covariance, interpolated at the cone timestamp)
  /perception/cones ─► frame k:  ESEKF pose @ stamp → seed N hypotheses ~ N(pose, P)
                       write raw_cones / hypotheses / state (frame k) for sampler + connector workers
  /slam/constellations_ready (connector only) ─► frame k ready
                       gated one-to-one ICP per hypothesis (all against the SAME frame-k data)
                       weight (truncated-Gaussian likelihood) → fuse → /slam/pose_measurement (stamp = cone stamp)
  /esekf/update_result ─► fused pose at the cone stamp → landmark map update

Differences from the old node:
  * no GT, no stabilize_hypotheses() leash, no particle resampling: hypotheses are re-seeded from the
    ESEKF posterior every frame, so they are multi-start ICP initialisations, not a second filter
  * obs / pose / hypotheses / routes all belong to the same frame; stale frames are dropped
  * the ESEKF's prior is used exactly once (inside the ESEKF); PF weights are likelihood-only
"""
from __future__ import annotations

import bisect
import json
import math
import time

import numpy as np
import rclpy
import sensor_msgs_py.point_cloud2 as pc2
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from scipy.spatial import cKDTree
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Int32
from std_msgs.msg import Header

from sgmh_slam.constellation_store import FigureStore, figure_from_payload
from sgmh_slam.esekf_core import cov3_to_ros6, ros6_to_cov3
from sgmh_slam.scan_matching import (  # wrap_angle: array-safe
    LandmarkMap, evaluate_pose, evaluate_pose_figure, fuse_hypotheses, gated_icp, gated_icp_figure, transform, wrap_angle,
)
from sgmh_slam.slam_core import (
    ICP_MAX_ASSOCIATION_DISTANCE,
    ICP_MAX_ITERATIONS,
    ICP_SUMMARY_PATH,
    ICP_TOLERANCE,
    SLAM_N_PARTICLES,
    Hypothesis,
    VehicleState,
    atomic_write_text,
    build_constellation_icp_target,
    pose_matrix,
    read_figure,
    read_routed_constellations,
    write_data_associations,
    write_esekf_proxy_correction,
    write_hypotheses,
    write_pf_state,
    write_raw_cones,
    write_state,
)


def _stamp_sec(stamp) -> float:
    return float(stamp.sec) + 1e-9 * float(stamp.nanosec)


def _stamp_key(stamp):
    return (int(stamp.sec), int(stamp.nanosec))


def _yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class SlamNode(Node):
    def __init__(self):
        super().__init__("hypothesis_node")
        p = self.declare_parameter
        p("cones_topic", "/perception/cones")
        p("esekf_prediction_topic", "/esekf/odom")
        p("update_result_topic", "/esekf/update_result")
        p("measurement_topic", "/slam/pose_measurement")
        p("proxy_state_topic", "/slam/proxy_state")
        p("publish_particles", True)
        p("n_hypotheses", SLAM_N_PARTICLES)
        p("min_cycle_period", 0.2)          # s of cone-stamp time between processed frames (slow loop rate cap)
        p("max_pending_frames", 3)
        p("wait_for_workers", False)        # True = hold each frame until the connector publishes its trigger.
        # Default False: ICP does not use the routes (use_constellation_icp is off), and the connector can
        # lag many frames, which starved the ICP + map when it was on.
        p("icp_enabled", True)
        p("obs_sigma", 0.35)
        p("icp_max_association_distance", ICP_MAX_ASSOCIATION_DISTANCE)
        p("icp_final_gate", 0.6)
        p("icp_max_iterations", ICP_MAX_ITERATIONS)
        p("icp_tolerance", ICP_TOLERANCE)
        p("icp_min_correspondences", 4)
        p("icp_min_fitness", 0.3)
        p("icp_max_rmse", 0.5)
        p("icp_ratio_test", 0.8)
        p("outlier_cost", 4.0)
        # constellation cones as extra ICP targets. OFF by default: they are built from the same
        # ESEKF pose + the same scan, so they pull the result back to the prior (self-matching).
        p("use_constellation_icp", False)
        # ---- constellation-figure ICP (two classes: cones + route points) ------------------------------
        # ON (default) = every frame waits for the connector's snapshot, the current frame's constellation is the
        # ICP source (cones + route points) and route points of EARLIER, posterior-placed frames are
        # extra ICP targets. Route points are never integrated into the landmark map.
        p("use_figure_icp", True)
        p("figure_route_spacing", 0.2)      # [m] arc-length spacing of route points
        p("figure_history_frames", 12)      # how many earlier figures form the target
        p("figure_only_posterior", True)    # only figures already corrected by the ESEKF posterior
        p("figure_dedupe", 0.08)            # [m] voxel size used to merge duplicate route points
        p("figure_target_radius", 30.0)     # [m] crop of the route target around the prior
        p("figure_max_target_points", 4000)
        p("figure_route_weight", 0.1)       # per-point weight in the normal equations (cones = 1)
        p("figure_route_gate", 0.4)         # [m] route association gate
        p("figure_route_huber", 0.1)        # [m]
        p("figure_route_sigma", 0.12)       # [m] noise used in the route cost term
        p("figure_route_cost_weight", 0.1)  # per-point weight of the route term in the hypothesis cost
        p("figure_route_info_weight", 0.0)  # 0 = covariance from cone matches only
        p("seed_inflation", 1.5)
        p("seed_floor_xy", 0.10)
        p("seed_floor_theta", 0.02)
        p("seed_max_xy", 1.0)
        # persistent weighted hypotheses (kept apart on purpose)
        p("diffusion_xy", 0.05)             # per-frame random walk of each hypothesis [m]
        p("diffusion_theta", 0.01)         # [rad]
        p("icp_pull", 0.3)                  # 0..1: how far a hypothesis moves toward ITS OWN ICP result.
        #                                     1.0 = old behaviour (all collapse onto the same minimum)
        p("weight_sigma", 0.12)             # [m] noise used to SCORE hypotheses at their own pose (tight on purpose)
        p("weight_gate", 1.0)               # [m] association gate for that scoring
        p("weight_temperature", 0.3)        # <1 flattens the likelihood so the weights do not degenerate to one hypothesis
        p("weight_forgetting", 0.05)        # mixes weights with uniform so none ever reaches 0
        p("replace_cost_margin", 25.0)      # pose-fit cost above the best by this much => replace
        p("replace_noise_xy", 0.2)         # replacement = best hypothesis + this noise [m]
        p("replace_noise_theta", 0.04)      # [rad]
        p("min_spread_xy", 0.15)            # spread floor of the cloud, enforced every frame [m]
        p("min_spread_theta", 0.03)        # [rad]
        p("estimate_from", "refined")       # weighted average of "refined" ICP poses or of the "particles"
        p("meas_cov_scale", 50.0)           # ICP uses a map built from our own estimates => errors are
        p("meas_floor_xy", 0.05)            # correlated with the prior; inflate R so the ESEKF is not
        p("meas_floor_theta", 0.01)         # over-confident. Tune on real data.
        p("ambiguity_reject_xy", 1.0)
        p("landmark_merge_radius", 0.45)
        p("landmark_confirm_count", 2)
        p("seed", 0)

        g = lambda n: self.get_parameter(n).value
        self._g = g
        self._n = int(g("n_hypotheses"))
        self._rng = np.random.default_rng(int(g("seed")) or None)
        self._map = LandmarkMap(merge_radius=g("landmark_merge_radius"), confirm_count=int(g("landmark_confirm_count")))
        self._figs = FigureStore(max_frames=max(int(g("figure_history_frames")) * 3, 12), dedupe=float(g("figure_dedupe")))

        self._hist_t: list[float] = []
        self._hist: list[tuple[np.ndarray, np.ndarray]] = []
        self._frame = 0
        self._offsets = None             # (N,3) persistent hypothesis offsets from the ESEKF pose (weighted mean = 0)
        self._w = np.full(self._n, 1.0 / self._n)
        self._map_tick = 0               # map life-cycle clock: counts map updates, NOT cone frames
        self._last_frame_t = None
        self._pending: dict[int, dict] = {}
        self._awaiting_update: dict[tuple, dict] = {}
        self._icp_summary: list[dict] = []
        self._counters = {"cone_msgs": 0, "frames": 0, "dropped_frames": 0, "icp_runs": 0,
                          "measurements": 0, "icp_failed": 0, "no_pose": 0}

        best_effort = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)
        self.create_subscription(Odometry, g("esekf_prediction_topic"), self._esekf_cb, 50)
        self.create_subscription(PointCloud2, g("cones_topic"), self._cones_cb, best_effort)
        self.create_subscription(Int32, "/slam/constellations_ready", self._trigger_cb, 10)
        self.create_subscription(PoseWithCovarianceStamped, g("update_result_topic"), self._update_result_cb, 10)
        self._meas_pub = self.create_publisher(PoseWithCovarianceStamped, g("measurement_topic"), 10)
        self._proxy_pub = self.create_publisher(Odometry, g("proxy_state_topic"), 10)
        self._part_pub = self.create_publisher(PointCloud2, "/slam/particles", 10) if g("publish_particles") else None
        self.create_timer(2.0, self._diagnostics_cb)
        self.get_logger().info(f"SlamNode (slow loop) ready — {self._n} multi-start hypotheses")

    # ---------------------------------------------------------- ESEKF history
    def _esekf_cb(self, msg: Odometry):
        t = _stamp_sec(msg.header.stamp)
        if self._hist_t and t < self._hist_t[-1] - 1.0:          # sim-time reset
            self._hist_t.clear(); self._hist.clear()
        pose = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y, _yaw(msg.pose.pose.orientation)])
        self._hist_t.append(t)
        self._hist.append((pose, ros6_to_cov3(msg.pose.covariance)))
        if len(self._hist_t) > 6000:
            del self._hist_t[:3000]; del self._hist[:3000]

    def _pose_at(self, t: float):
        if not self._hist_t:
            return None
        if t <= 0.0 or t >= self._hist_t[-1]:
            return self._hist[-1][0].copy(), self._hist[-1][1].copy(), self._hist_t[-1]
        if t < self._hist_t[0]:
            return None
        j = bisect.bisect_right(self._hist_t, t)
        (pa, Pa), (pb, Pb) = self._hist[j - 1], self._hist[j]
        a = (t - self._hist_t[j - 1]) / max(self._hist_t[j] - self._hist_t[j - 1], 1e-12)
        pose = np.array([(1 - a) * pa[0] + a * pb[0], (1 - a) * pa[1] + a * pb[1],
                         wrap_angle(pa[2] + a * wrap_angle(pb[2] - pa[2]))])
        return pose, (1 - a) * Pa + a * Pb, t

    # ------------------------------------------------------------ cones → frame
    def _cones_cb(self, msg: PointCloud2):
        self._counters["cone_msgs"] += 1
        t_msg = _stamp_sec(msg.header.stamp)
        if self._last_frame_t is not None:
            if t_msg < self._last_frame_t - 1.0:
                self._last_frame_t = None
            elif t_msg - self._last_frame_t < float(self._g("min_cycle_period")):
                return
        try:
            pts = pc2.read_points(msg, field_names=("x", "y"), skip_nans=True)
            obs = np.array([[float(q[0]), float(q[1])] for q in pts], dtype=float).reshape(-1, 2)
        except Exception as exc:                                  # noqa: BLE001
            self.get_logger().warn(f"cone decode failed: {exc}")
            return
        if len(obs) == 0:
            return
        found = self._pose_at(t_msg)
        if found is None:
            self._counters["no_pose"] += 1
            return
        pose, P3, t_used = found
        if t_msg <= 0.0:
            t_msg = t_used

        self._frame += 1
        self._last_frame_t = t_msg
        self._counters["frames"] += 1
        frame = self._frame
        seeds = self._seed_hypotheses(pose, P3)

        # order matters: the sampler triggers on state.json and checks the other two for the same frame
        write_raw_cones(frame, obs)
        write_hypotheses(frame, seeds)
        write_state(VehicleState(frame=frame, car_x=float(pose[0]), car_y=float(pose[1]), heading=float(pose[2])))

        ctx = {"frame": frame, "stamp": msg.header.stamp, "t": t_msg, "obs": obs, "prior": pose, "P": P3,
               "seeds": seeds, "wall": time.perf_counter()}
        if self._map.size == 0:
            self._init_map(ctx)
            return
        if not self._g("wait_for_workers") and not self._g("use_figure_icp"):
            self._process_frame(ctx)
            return
        self._pending[frame] = ctx
        while len(self._pending) > int(self._g("max_pending_frames")):
            self._extend_from_prior(self._pending.pop(min(self._pending)), "dropped frame")
            self._counters["dropped_frames"] += 1

    def _enforce_spread(self, off, w, fxy, fth):
        """Keep the cloud from collapsing: top up the weighted std to (fxy, fth) with jitter, re-centre."""
        dev = off - w @ off
        sx = math.sqrt(max(float(w @ (dev[:, 0] ** 2 + dev[:, 1] ** 2)) / 2.0, 0.0))
        st = math.sqrt(max(float(w @ dev[:, 2] ** 2), 0.0))
        if sx < fxy:
            dev[:, :2] += self._rng.normal(size=(len(dev), 2)) * math.sqrt(fxy ** 2 - sx ** 2)
        if st < fth:
            dev[:, 2] += self._rng.normal(size=len(dev)) * math.sqrt(fth ** 2 - st ** 2)
        return dev - w @ dev

    def _seed_hypotheses(self, pose, P3):
        """Hypotheses = ESEKF pose + persistent offsets (+ small diffusion). Weights persist across frames."""
        n = self._n
        fxy = max(float(self._g("min_spread_xy")), 0.5 * math.sqrt(max(P3[0, 0], P3[1, 1], 0.0)))
        fth = max(float(self._g("min_spread_theta")), 0.5 * math.sqrt(max(P3[2, 2], 0.0)))
        if self._offsets is None:
            scale = float(self._g("seed_inflation"))
            self._offsets = self._rng.normal(size=(n, 3)) * np.array(
                [self._g("seed_floor_xy"), self._g("seed_floor_xy"), self._g("seed_floor_theta")]) * scale
            self._offsets -= self._w @ self._offsets
        off = self._offsets + self._rng.normal(size=(n, 3)) * np.array(
            [self._g("diffusion_xy"), self._g("diffusion_xy"), self._g("diffusion_theta")])
        off = self._enforce_spread(off, self._w, fxy, fth)
        cap = float(self._g("seed_max_xy"))
        norms = np.hypot(off[:, 0], off[:, 1])
        scale = np.where(norms > cap, cap / np.maximum(norms, 1e-9), 1.0)
        off[:, :2] *= scale[:, None]
        return [Hypothesis(float(pose[0] + o[0]), float(pose[1] + o[1]), float(wrap_angle(pose[2] + o[2])), float(wi))
                for o, wi in zip(off, self._w)]

    def _init_map(self, ctx):
        self._map.add(transform(ctx["obs"], ctx["prior"]), self._map_tick, confirmed=True)
        self.get_logger().info(f"[map] initialised with {self._map.size} cones at frame {ctx['frame']}")

    # ------------------------------------------------------------- trigger → ICP
    def _trigger_cb(self, msg: Int32):
        ctx = self._pending.pop(int(msg.data), None)
        if ctx is None:
            return
        stale = [k for k in self._pending if k < ctx["frame"]]
        for k in stale:
            self._extend_from_prior(self._pending.pop(k), "skipped frame")
        self._counters["dropped_frames"] += len(stale)
        if self._g("use_figure_icp"):
            ctx["figure"] = self._ingest_figure(ctx)
        self._process_frame(ctx)

    def _ingest_figure(self, ctx):
        """Load this frame's constellation snapshot (keyed by frame, so it can never be another frame's)."""
        payload = read_figure(ctx["frame"])
        fig = figure_from_payload(payload, spacing=float(self._g("figure_route_spacing")), t=ctx["t"]) if payload else None
        if fig is None:
            self._counters["no_figure"] = self._counters.get("no_figure", 0) + 1
            return None
        self._figs.add(fig)
        return fig

    def _target_for(self, index, ctx, ids, base_pts, routes):
        """Map landmarks (+ optional constellation cones; never route points)."""
        meta = [{"landmark_id": int(i), "kind": "map_landmark", "edge": None} for i in ids]
        pts = base_pts
        if self._g("use_constellation_icp") and index in routes:
            seed = ctx["seeds"][index]
            extra, extra_meta = build_constellation_icp_target(
                np.empty((0, 2)), {"cones": routes[index].get("cones", []), "routes": []}, seed, max_route_points=0)
            if len(extra):
                pts = np.vstack([pts, extra])
                meta = meta + extra_meta
        return pts, meta

    def _process_frame(self, ctx):
        if not self._g("icp_enabled"):
            return
        t0 = time.perf_counter()
        frame, obs = ctx["frame"], ctx["obs"]
        ids, base_pts = self._map.confirmed()
        min_m = int(self._g("icp_min_correspondences"))
        if len(base_pts) < min_m:
            self.get_logger().info(f"[ICP] frame {frame}: only {len(base_pts)} confirmed landmarks")
            self._extend_from_prior(ctx, "few landmarks")
            return
        routes = read_routed_constellations(frame) if self._g("use_constellation_icp") else {}
        shared_tree = cKDTree(base_pts)
        sigma = float(self._g("obs_sigma"))

        # two-class ICP inputs: this frame's constellation (source) vs earlier frames' route points (target)
        fig = ctx.get("figure")
        r_pts = r_nrm = r_tree = None
        if fig is not None:
            r_pts, r_nrm, _ = self._figs.route_target(
                exclude_frame=frame, last_n=int(self._g("figure_history_frames")),
                only_posterior=bool(self._g("figure_only_posterior")),
                near=ctx["prior"][:2], radius=float(self._g("figure_target_radius")),
                max_points=int(self._g("figure_max_target_points")))
            if len(r_pts):
                r_tree = cKDTree(r_pts)
        use_fig = fig is not None and r_tree is not None
        fig_kw = dict(
            route_weight=float(self._g("figure_route_weight")), route_gate=float(self._g("figure_route_gate")),
            route_huber=float(self._g("figure_route_huber")), route_sigma=float(self._g("figure_route_sigma")),
            route_cost_weight=float(self._g("figure_route_cost_weight")),
        )

        results, summaries, assoc_out, seed_costs = [], [], [], []
        for i, seed in enumerate(ctx["seeds"]):
            tgt, meta = self._target_for(i, ctx, ids, base_pts, routes)
            tree = shared_tree if len(tgt) == len(base_pts) else cKDTree(tgt)
            icp_kw = dict(
                max_iterations=int(self._g("icp_max_iterations")),
                gate_start=float(self._g("icp_max_association_distance")),
                gate_end=float(self._g("icp_final_gate")),
                ratio=float(self._g("icp_ratio_test")), sigma=sigma,
                outlier_cost=float(self._g("outlier_cost")), min_matches=min_m,
                tol=float(self._g("icp_tolerance")),
            )
            eval_kw = dict(gate=float(self._g("weight_gate")), sigma=float(self._g("weight_sigma")),
                           outlier_cost=float(self._g("outlier_cost")), ratio=float(self._g("icp_ratio_test")))
            seed_pose = (seed.x, seed.y, seed.theta)
            if use_fig:
                # hypothesis i's own constellation (falls back to the main graph's) as the route source
                s_pts, _ = fig.route_body(i)
                res = gated_icp_figure(
                    obs, tgt, seed_pose, source_route=s_pts, target_route=r_pts, target_route_normals=r_nrm,
                    tree=tree, route_tree=r_tree,
                    route_info_weight=float(self._g("figure_route_info_weight")), **fig_kw, **icp_kw)
                seed_cost, seed_matches = evaluate_pose_figure(
                    obs, tgt, seed_pose, tree, source_route=s_pts, target_route=r_pts,
                    target_route_normals=r_nrm, route_tree=r_tree, route_gate=fig_kw["route_gate"],
                    route_sigma=fig_kw["route_sigma"], route_cost_weight=fig_kw["route_cost_weight"], **eval_kw)
            else:
                res = gated_icp(obs, tgt, seed_pose, tree=tree, **icp_kw)
                seed_cost, seed_matches = evaluate_pose(obs, tgt, seed_pose, tree, **eval_kw)
            seed_costs.append(seed_cost)
            good = (res.ok and res.fitness >= float(self._g("icp_min_fitness"))
                    and res.rmse <= float(self._g("icp_max_rmse")))
            results.append((res, good))
            Rm, Tm = pose_matrix(*res.pose)
            summaries.append({
                "index": i, "seed": [seed.x, seed.y, seed.theta], "pose": res.pose.tolist(),
                "R": Rm.tolist(), "T": Tm.tolist(),
                "rmse": res.rmse if np.isfinite(res.rmse) else None, "fitness": res.fitness,
                "matches": int(res.matches), "iterations": int(res.iterations),
                "converged": bool(res.converged), "target_points": int(len(tgt)),
                "accepted": bool(good), "cost": res.cost if np.isfinite(res.cost) else None,
                "seed_cost": float(seed_cost),
                "route_source_points": int(getattr(res, "route_points", 0)),
                "route_matches": int(getattr(res, "route_matches", 0)),
                "route_target_points": int(0 if r_pts is None else len(r_pts)),
                # names read by slam_tracker's title
                "constellation_points": int(getattr(res, "route_points", 0)),
                "constellation_matches": int(getattr(res, "route_matches", 0)),
                "constellation_target_points": int(0 if r_pts is None else len(r_pts)),
            })
            assoc_out.append({"index": i, "associations": [
                {"observation_index": int(o), "landmark_id": meta[int(t)]["landmark_id"], "target_index": int(t),
                 "target_kind": meta[int(t)]["kind"], "edge": meta[int(t)]["edge"], "distance": float(d),
                 "observed_local": obs[int(o)].tolist(),
                 "observed_world": transform(obs[int(o):int(o) + 1], res.pose)[0].tolist(),
                 "landmark_world": tgt[int(t)].tolist()}
                for o, t, d in zip(res.obs_idx, res.tgt_idx, res.dist)]})
            ro = getattr(res, "route_obs_idx", None)
            if use_fig and ro is not None and len(ro):
                s_pts_i, _ = fig.route_body(i)
                s_world = transform(s_pts_i[ro], res.pose)
                keep = np.linspace(0, len(ro) - 1, min(len(ro), 150)).astype(int)   # cap the JSON size
                assoc_out[-1]["associations"] += [
                    {"observation_index": int(ro[j]), "landmark_id": None, "target_index": int(res.route_tgt_idx[j]),
                     "target_kind": "constellation_route", "edge": None,
                     "distance": float(np.linalg.norm(s_world[j] - r_pts[res.route_tgt_idx[j]])),
                     "observed_local": s_pts_i[ro[j]].tolist(), "observed_world": s_world[j].tolist(),
                     "landmark_world": r_pts[res.route_tgt_idx[j]].tolist()}
                    for j in keep]
        self._counters["icp_runs"] += 1
        self._record_summary(frame, summaries)
        write_data_associations(frame, assoc_out)

        good = [r for r, ok in results if ok]
        if not good:
            self._counters["icp_failed"] += 1
            self.get_logger().info(f"[ICP] frame {frame}: no hypothesis passed quality gates "
                                   f"(best matches={max(r.matches for r, _ in results)})")
            self._extend_from_prior(ctx, "icp failed")
            return

        n = len(results)
        seed_poses = np.array([[hy.x, hy.y, hy.theta] for hy in ctx["seeds"]])
        refined = np.array([r.pose for r, _ in results])
        okm = np.array([g for _, g in results])
        # weights/replacement use the cost AT EACH HYPOTHESIS' OWN POSE (post-ICP they all coincide)
        cost = np.array([c if g else np.inf for c, (_, g) in zip(seed_costs, results)])
        cmin = float(cost.min())

        # 1. recursive weights: previous weight x ICP likelihood (truncated-Gaussian cost), then forgetting
        lik = np.where(okm, np.exp(-0.5 * float(self._g("weight_temperature")) * (cost - cmin)), 0.0)
        w = self._w * lik
        w = lik.copy() if w.sum() <= 0 else w
        w = w / w.sum()
        lam = float(self._g("weight_forgetting"))
        w = (1.0 - lam) * w + lam / n

        # 2. hypotheses whose ICP error is too far above the best (or failed) are replaced by best + noise
        bad = (~okm) | ((cost - cmin) > float(self._g("replace_cost_margin")))
        use = okm & ~bad
        best = int(np.argmax(np.where(use, w, -1.0)))

        # 3. survivors move only PARTLY toward their own ICP result -> the cloud does not collapse
        pull = float(self._g("icp_pull"))
        d = refined - seed_poses
        d[:, 2] = wrap_angle(d[:, 2])
        particles = seed_poses.copy()
        particles[use] += pull * d[use]
        for i in np.flatnonzero(bad):
            particles[i] = refined[best] + self._rng.normal(size=3) * np.array(
                [self._g("replace_noise_xy"), self._g("replace_noise_xy"), self._g("replace_noise_theta")])
        particles[:, 2] = wrap_angle(particles[:, 2])

        # 4. measurement = weighted average of the surviving hypotheses (their persistent weights)
        use_idx = np.flatnonzero(use)
        est = refined[use_idx] if self._g("estimate_from") == "refined" else particles[use_idx]
        weights = w[use_idx]
        z, R, spread = fuse_hypotheses(est, weights, np.array([results[i][0].cov for i in use_idx]))

        # 5. persist: replaced hypotheses restart at mean weight; offsets are re-centred on the ESEKF pose
        w_new = w.copy()
        w_new[bad] = 1.0 / n
        w_new /= w_new.sum()
        off = particles - ctx["prior"]
        off[:, 2] = wrap_angle(off[:, 2])
        off -= w_new @ off
        self._offsets, self._w = off, w_new
        neff = float(1.0 / np.sum(w_new ** 2))
        for i, s in enumerate(summaries):
            s["weight"] = float(w_new[i])
            s["replaced"] = bool(bad[i])
        if math.sqrt(max(spread[0, 0], spread[1, 1])) > float(self._g("ambiguity_reject_xy")):
            self.get_logger().info(f"[ICP] frame {frame}: hypotheses disagree (spread "
                                   f"{math.sqrt(max(spread[0, 0], spread[1, 1])):.2f} m) — measurement withheld")
            self._extend_from_prior(ctx, "ambiguous")
            return
        R = float(self._g("meas_cov_scale")) * R + np.diag([float(self._g("meas_floor_xy")) ** 2] * 2
                                                           + [float(self._g("meas_floor_theta")) ** 2])

        innov = np.array([z[0] - ctx["prior"][0], z[1] - ctx["prior"][1], wrap_angle(z[2] - ctx["prior"][2])])
        S = ctx["P"] + R
        maha = float(innov @ np.linalg.solve(S, innov))
        self._publish_measurement(ctx["stamp"], z, R)
        self._counters["measurements"] += 1
        # landmark map is updated from the ESEKF's fused pose when /esekf/update_result arrives
        self._awaiting_update[_stamp_key(ctx["stamp"])] = ctx
        while len(self._awaiting_update) > 12:     # ESEKF never confirmed (gated/rejected): extend from prior
            self._extend_from_prior(self._awaiting_update.pop(next(iter(self._awaiting_update))), "update not confirmed")

        diag = {"effective_hypotheses": neff, "replaced": int(bad.sum()),
                "cloud_spread_xy": float(math.sqrt(max(float(w_new @ (off[:, 0] ** 2 + off[:, 1] ** 2)) / 2.0, 0.0))),
                "spread_xy": float(math.sqrt(max(spread[0, 0], spread[1, 1]))), "mahalanobis_vs_prior": maha,
                "n_good": len(good), "weights": w_new.tolist()}
        fused = VehicleState(frame=frame, car_x=float(z[0]), car_y=float(z[1]), heading=float(z[2]))
        write_pf_state(frame, fused, diag)
        write_esekf_proxy_correction(frame, {
            "prediction": {"x": float(ctx["prior"][0]), "y": float(ctx["prior"][1]), "theta": float(ctx["prior"][2])},
            "pf_state": {"x": float(z[0]), "y": float(z[1]), "theta": float(z[2])},
            "residual": {"dx": float(innov[0]), "dy": float(innov[1]), "dtheta": float(innov[2])},
            "diagnostics": diag})
        self._publish_proxy(ctx["stamp"], z, R)
        self._publish_particles(ctx["stamp"], particles)
        best = int(np.argmin([r.cost for r in good]))
        self.get_logger().info(
            f"[ICP] frame {frame} | good={len(good)}/{len(results)} | matches={good[best].matches} "
            f"rmse={good[best].rmse:.3f} | route src/tgt/match={getattr(good[best], 'route_points', 0)}/"
            f"{0 if r_pts is None else len(r_pts)}/{getattr(good[best], 'route_matches', 0)} | innov=({innov[0]:+.2f},{innov[1]:+.2f},{math.degrees(innov[2]):+.1f}°) "
            f"maha={maha:.1f} | neff={neff:.1f} repl={int(bad.sum())} spread={diag['cloud_spread_xy']:.2f} | map={self._map.size} | {1000 * (time.perf_counter() - t0):.0f} ms "
            f"(latency from scan {1000 * (time.perf_counter() - ctx['wall']):.0f} ms)")

    def _extend_from_prior(self, ctx, why):
        """ICP could not constrain this frame: still grow the map so later frames can overlap it.
        Only NEW cones are added (as tentative); existing landmarks are never touched by a drifting prior."""
        self._map_tick += 1
        stats = self._map.integrate(transform(ctx["obs"], ctx["prior"]), self._map_tick, update_existing=False)
        self._map.prune(self._map_tick)
        self._counters["map_from_prior"] = self._counters.get("map_from_prior", 0) + 1
        self.get_logger().debug(f"[map] frame {ctx['frame']} extended from prior ({why}): {stats}")

    # -------------------------------------------------- ESEKF posterior → map
    def _update_result_cb(self, msg: PoseWithCovarianceStamped):
        ctx = self._awaiting_update.pop(_stamp_key(msg.header.stamp), None)
        if ctx is None:
            return
        pose = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y, _yaw(msg.pose.pose.orientation)])
        if ctx.get("figure") is not None:
            self._figs.set_posterior(ctx["frame"], pose)   # figure is now placed by the corrected pose
        self._map_tick += 1
        # Only the RAW cone observations (kind 0) are integrated. Constellation route points (kind 1)
        # live in the FigureStore and are never passed to the landmark map, so they cannot be born as cones.
        stats = self._map.integrate(transform(ctx["obs"], pose), self._map_tick)
        pruned = self._map.prune(self._map_tick)
        self.get_logger().debug(f"[map] frame {ctx['frame']}: {stats} pruned={pruned} size={self._map.size}")

    # ---------------------------------------------------------------- outputs
    def _publish_measurement(self, stamp, z, R):
        m = PoseWithCovarianceStamped()
        m.header.stamp = stamp
        m.header.frame_id = "map"
        m.pose.pose.position.x, m.pose.pose.position.y = float(z[0]), float(z[1])
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(0.5 * z[2]), math.cos(0.5 * z[2])
        m.pose.covariance = cov3_to_ros6(R)
        self._meas_pub.publish(m)

    def _publish_proxy(self, stamp, z, R):
        o = Odometry()
        o.header.stamp = stamp
        o.header.frame_id = "map"
        o.child_frame_id = "base_link"
        o.pose.pose.position.x, o.pose.pose.position.y = float(z[0]), float(z[1])
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = math.sin(0.5 * z[2]), math.cos(0.5 * z[2])
        o.pose.covariance = cov3_to_ros6(R)
        self._proxy_pub.publish(o)

    def _publish_particles(self, stamp, poses):
        if self._part_pub is None:
            return
        try:
            header = Header()
            header.stamp = stamp
            header.frame_id = "map"
            self._part_pub.publish(pc2.create_cloud_xyz32(header, [[float(q[0]), float(q[1]), 0.0] for q in poses]))
        except Exception as exc:                                  # noqa: BLE001
            self.get_logger().warn(f"particle publish failed: {exc}")

    def _record_summary(self, frame, summaries):
        self._icp_summary = summaries
        atomic_write_text(ICP_SUMMARY_PATH, json.dumps(
            {"frame": int(frame), "landmarks": int(self._map.size), "hypotheses": summaries}, indent=2))

    def _diagnostics_cb(self):
        self.get_logger().info(f"Diagnostics: {self._counters} pending={sorted(self._pending)} "
                               f"awaiting_update={len(self._awaiting_update)} map={self._map.size} "
                               f"esekf_hist={len(self._hist_t)}")

    def print_icp_summary(self):
        print("\n========== Final ICP Hypothesis Summary ==========", flush=True)
        if not self._icp_summary:
            print("No ICP registrations were completed.", flush=True)
        for item in self._icp_summary:
            print(f"H{item['index'] + 1}: accepted={item['accepted']} matches={item['matches']} "
                  f"rmse={item['rmse']} fitness={item['fitness']:.2f} pose={np.round(item['pose'], 3).tolist()}",
                  flush=True)
        print("==================================================\n", flush=True)


def main(args=None):
    rclpy.init(args=args)
    node = SlamNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.print_icp_summary()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
