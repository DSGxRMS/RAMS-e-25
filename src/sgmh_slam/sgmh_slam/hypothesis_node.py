"""
hypothesis_node.py — SLOW loop (scan-to-map data association). Never touches ground truth.

  /esekf/odom ──► pose history (pose + covariance, interpolated at the cone timestamp)
  /perception/cones ─► frame k:  ESEKF pose @ stamp → seed N hypotheses ~ N(pose, P)
                       write raw_cones / hypotheses / state (frame k) for sampler + connector workers
  /slam/constellations_ready (connector only) ─► frame k ready
                       gated one-to-one ICP per hypothesis (all against the SAME frame-k data)
                       weight (truncated-Gaussian likelihood) → fuse → /slam/pose_measurement (stamp = cone stamp)
  /esekf/update_result ─► fused pose at the cone stamp → landmark map update

Hypothesis generation / replacement / recovery now lives in hypothesis_manager.py (adaptive search).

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
from std_msgs.msg import String

from sgmh_slam.constellation_store import FigureStore, figure_from_payload
from sgmh_slam.esekf_core import cov3_to_ros6, ros6_to_cov3
from sgmh_slam.hypothesis_manager import HypothesisManager, RecoveryConfig
from sgmh_slam.hypothesis_scoring import (ColourNNScoringBackend, GnnScoringBackend, predict_candidates,
                                          CandidateConstellation, IcpScoringBackend,
                                          ReferenceConstellation, ScoringRequest)
from sgmh_slam.scan_matching import (  # wrap_angle: array-safe
    LandmarkMap, consistent_hypothesis_cluster, evaluate_pose, evaluate_pose_figure, fuse_hypotheses, gated_icp, gated_icp_figure, transform, wrap_angle,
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
        p("map_frame_id", "map")
        p("cones_frame_id", "velodyne")  # source sensor frame on the PointCloud2 topic
        p("body_frame_id", "base_link")   # frame expected by vehicle pose/ICP and worker handoffs
        p("sensor_to_body_x", 0.0)          # static sensor origin expressed in body_frame_id
        p("sensor_to_body_y", 0.0)
        p("sensor_to_body_yaw", 0.0)
        p("allow_empty_cones_frame_id", True)  # compatibility for perception sources that omit Header.frame_id
        p("esekf_prediction_topic", "/esekf/odom")
        p("max_prediction_skew", 0.10)     # reject perception newer than the available ESEKF state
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
        p("provisional_meas_cov_scale", 4.0) # extra R inflation when tentative landmarks supplied ICP geometry
        p("ambiguity_reject_xy", 1.0)
        p("consensus_cluster_xy", 0.75)
        p("consensus_cluster_yaw", 0.20)
        p("consensus_ambiguity_ratio", 0.60)
        p("landmark_merge_radius", 0.45)
        p("landmark_confirm_count", 2)
        p("seed", 0)
        # Failed/rejected frames: insert observations as TENTATIVE landmarks at the prior (never confirmed,
        # never moving existing landmarks) so the provisional ICP pass can bootstrap the mapping front.
        # False reproduces the original behaviour (nothing inserted), which deadlocks at ~4.5 m cone
        # spacing (audit R4).
        p("extend_tentative_from_prior", False)
        # ---- D1: hypothesis scoring without registration -------------------------------------------------
        p("registration", "icp")            # "icp" (original) | "none": rank hypotheses at their fixed pose
        p("scoring_backend", "colour_nn")   # registration=none: "colour_nn" | "gnn"
        p("gnn_checkpoint", "")             # fsmatch checkpoint (loaded weights_only=True with a config allowlist)
        p("gnn_src", "")                    # path to the fsmatch package's src/ if it is not installed
        p("scoring_sigma", 0.12)            # [m] observation noise; widened by the hypothesis spread at run time
        p("scoring_q_min", 0.3)             # absolute quality to accept a candidate
        p("scoring_min_matches", 4)         # 4 starves the map front on ~4.5 m cone spacing; 2 cannot detect "lost" (N5/N6)
        p("scoring_pred_recall_min", -1.0)  # >= 0: accept if >= 2 matches and this fraction of PREDICTED cones is observed
        p("noicp_r_scale", 1.0)             # R = r_scale * (kernel cov + within-mode spread) + floors (N7)
        p("ranking_margin_gain", 0.0)       # R *= 1 + gain * max(0, (ref - margin)/ref): near-ties weigh less
        p("ranking_margin_ref", 0.1)        # margin = (cost_2nd - cost_best) / (n_obs * outlier_cost)
        p("update_status_topic", "/esekf/update_status")
        # ---- adaptive hypothesis recovery (see hypothesis_manager.RecoveryConfig) -------------------------
        p("rec_poor_quality", 0.35)         # absolute fit quality 0..1 below which a frame counts as poor
        p("rec_good_quality", 0.55)         # ... and above which it counts as a success
        p("rec_max_level", 3)
        p("rec_search_max_xy", 3.0)         # [m] hard cap on the expanded search
        p("rec_search_max_theta", 0.35)     # [rad]
        p("rec_max_scouts", 5)              # transient ICP-only candidates, recovery only
        p("rec_scouts_per_level", 2)
        p("rec_poor_frames", 2)             # consecutive poor frames before expanding
        p("rec_reject_frames", 3)           # consecutive rejected/withheld corrections before expanding
        p("rec_unc_growth_ratio", 2.0)      # ESEKF sigma vs its value at the last clean correction
        p("rec_unc_abs_xy", 0.30)           # [m] ... and above this absolute sigma
        p("rec_exit_good_frames", 3)
        p("rec_elite_count", 2)
        p("rec_novelty_floor", 0.5)         # 1.0 = no tempering of repeated-landmark evidence
        p("rec_min_separation", 0.5)

        g = lambda n: self.get_parameter(n).value
        self._g = g
        self._n = int(g("n_hypotheses"))
        seed = int(g("seed"))                              # < 0 => unseeded; 0 used to mean unseeded (audit S9)
        self._rng = np.random.default_rng(None if seed < 0 else seed)
        self._map = LandmarkMap(merge_radius=g("landmark_merge_radius"), confirm_count=int(g("landmark_confirm_count")))
        self._figs = FigureStore(max_frames=max(int(g("figure_history_frames")) * 3, 12), dedupe=float(g("figure_dedupe")))

        self._hist_t: list[float] = []
        self._hist: list[tuple[np.ndarray, np.ndarray]] = []
        self._frame = 0
        self._warned_empty_cones_frame = False
        self._mgr = self._make_manager()   # owns offsets, weights, replacement and the recovery state machine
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
        self.create_subscription(String, g("update_status_topic"), self._update_status_cb, 10)
        self._meas_pub = self.create_publisher(PoseWithCovarianceStamped, g("measurement_topic"), 10)
        self._proxy_pub = self.create_publisher(Odometry, g("proxy_state_topic"), 10)
        self._part_pub = self.create_publisher(PointCloud2, "/slam/particles", 10) if g("publish_particles") else None
        self.create_timer(2.0, self._diagnostics_cb)
        self.get_logger().info(f"SlamNode (slow loop) ready — {self._n} multi-start hypotheses")

    def _make_manager(self):
        g = self._g
        cfg = RecoveryConfig(
            n_persistent=self._n,
            seed_floor_xy=g("seed_floor_xy"), seed_floor_theta=g("seed_floor_theta"), seed_inflation=g("seed_inflation"),
            diffusion_xy=g("diffusion_xy"), diffusion_theta=g("diffusion_theta"),
            min_spread_xy=g("min_spread_xy"), min_spread_theta=g("min_spread_theta"), seed_max_xy=g("seed_max_xy"),
            outlier_cost=g("outlier_cost"), icp_pull=g("icp_pull"),
            weight_temperature=g("weight_temperature"), weight_forgetting=g("weight_forgetting"),
            replace_cost_margin=g("replace_cost_margin"),
            replace_noise_xy=g("replace_noise_xy"), replace_noise_theta=g("replace_noise_theta"),
            poor_quality=g("rec_poor_quality"), good_quality=g("rec_good_quality"),
            max_level=int(g("rec_max_level")), search_max_xy=g("rec_search_max_xy"),
            search_max_theta=g("rec_search_max_theta"), max_scouts=int(g("rec_max_scouts")),
            scouts_per_level=int(g("rec_scouts_per_level")), poor_frames_to_expand=int(g("rec_poor_frames")),
            reject_to_expand=int(g("rec_reject_frames")), unc_growth_ratio=g("rec_unc_growth_ratio"),
            unc_abs_xy=g("rec_unc_abs_xy"), exit_good_frames=int(g("rec_exit_good_frames")),
            elite_count=int(g("rec_elite_count")), novelty_floor=g("rec_novelty_floor"),
            min_sep=g("rec_min_separation"),
        )
        return HypothesisManager(cfg, self._rng)

    # ---------------------------------------------------------- ESEKF history
    def _esekf_cb(self, msg: Odometry):
        if msg.header.frame_id != self._g("map_frame_id"):
            self.get_logger().warn(f"[sync] rejected ESEKF state in frame '{msg.header.frame_id}'")
            return
        if msg.child_frame_id and msg.child_frame_id != self._g("body_frame_id"):
            self.get_logger().warn(f"[sync] rejected ESEKF child frame '{msg.child_frame_id}'")
            return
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
        if t <= 0.0:
            return self._hist[-1][0].copy(), self._hist[-1][1].copy(), self._hist_t[-1]
        if t >= self._hist_t[-1]:
            if t - self._hist_t[-1] > float(self._g("max_prediction_skew")):
                return None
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
        source_frame = str(msg.header.frame_id).strip()
        expected_frame = self._g("cones_frame_id")
        if source_frame and source_frame != expected_frame:
            self.get_logger().warn(f"[sync] rejected cones in frame '{source_frame}', expected '{expected_frame}'")
            return
        if not source_frame:
            if not self._g("allow_empty_cones_frame_id"):
                self.get_logger().warn("[sync] rejected cones with empty frame_id")
                return
            if not self._warned_empty_cones_frame:
                self.get_logger().warn(
                    f"[sync] accepting empty cone frame_id as '{expected_frame}' for compatibility; "
                    "configure the perception publisher to set header.frame_id")
                self._warned_empty_cones_frame = True
        t_msg = _stamp_sec(msg.header.stamp)
        if self._last_frame_t is not None:
            if t_msg < self._last_frame_t - 1.0:
                self._last_frame_t = None
            elif t_msg - self._last_frame_t < float(self._g("min_cycle_period")) - 1e-3:   # tolerance: stamp rounding dropped ~20% of frames (audit S12)
                return
        try:
            names = {f.name for f in msg.fields}
            has_colour = "rgb" in names or "rgba" in names
            fields = ("x", "y", "rgb" if "rgb" in names else "rgba") if has_colour else ("x", "y")
            pts = list(pc2.read_points(msg, field_names=fields, skip_nans=True))
            obs = np.array([[float(q[0]), float(q[1])] for q in pts], dtype=float).reshape(-1, 2)
            # Keep the packed perception colour class when available. Unknown (-1) is intentionally permissive.
            colours = np.array([int(q[2]) for q in pts], dtype=np.int64) if has_colour else np.full(len(obs), -1, dtype=np.int64)
        except Exception as exc:                                  # noqa: BLE001
            self.get_logger().warn(f"cone decode failed: {exc}")
            return
        if len(obs) == 0:
            return
        # ICP and the ESEKF pose are defined in body_frame_id.  Preserve the source
        # frame check above, then explicitly place sensor observations in body coordinates.
        effective_source_frame = source_frame or expected_frame
        if effective_source_frame != self._g("body_frame_id"):
            sensor_to_body = np.array([float(self._g("sensor_to_body_x")),
                                       float(self._g("sensor_to_body_y")),
                                       float(self._g("sensor_to_body_yaw"))])
            obs = transform(obs, sensor_to_body)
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
        stamp_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
        plan = self._mgr.plan(pose, P3)
        # first n_persistent seeds are the persistent hypotheses; the rest are transient recovery scouts
        seeds = [Hypothesis(float(q[0]), float(q[1]), float(q[2]),
                            float(plan.weights[i]) if i < plan.n_persistent else 0.0)
                 for i, q in enumerate(plan.poses)]

        # order matters: the sampler triggers on state.json and checks the other two for the same frame
        write_raw_cones(frame, obs, stamp_ns=stamp_ns, coordinate_frame=self._g("body_frame_id"))
        write_hypotheses(frame, seeds[:plan.n_persistent], stamp_ns=stamp_ns, coordinate_frame="map")
        write_state(VehicleState(frame=frame, car_x=float(pose[0]), car_y=float(pose[1]), heading=float(pose[2]),
                                 stamp_ns=stamp_ns, coordinate_frame="map"))

        ctx = {"frame": frame, "stamp": msg.header.stamp, "stamp_ns": stamp_ns, "t": t_msg, "obs": obs, "colours": colours, "prior": pose, "P": P3,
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

    def _init_map(self, ctx):
        # Bootstrap landmarks remain tentative.  They become ICP targets only after
        # independent re-observation, preventing one bad initial pose from becoming map truth.
        self._map.add(transform(ctx["obs"], ctx["prior"]), self._map_tick, confirmed=False,
                      vehicle_xy=ctx["prior"][:2], colours=ctx["colours"])
        self.get_logger().info(f"[map] seeded {self._map.size} tentative cones at frame {ctx['frame']}")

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
        if payload is not None and (int(payload.get("stamp_ns", -1)) != int(ctx["stamp_ns"])
                                    or payload.get("source_frame") != self._g("body_frame_id")
                                    or payload.get("map_frame") != self._g("map_frame_id")):
            self.get_logger().warn(f"[sync] rejected constellation with mismatched metadata for frame {ctx['frame']}")
            payload = None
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

    def _run_icp_pass(self, ctx, ids, base_pts, base_colours, matching_mode):
        """Run the unchanged ICP/scoring inputs against one class of map targets.

        Provisional mode uses the established map plus tentative landmarks.  The
        existing optional constellation and historical-figure inputs remain
        available in both modes; their own existing controls still decide whether
        they are enabled.
        """
        frame, obs = ctx["frame"], ctx["obs"]
        min_m = int(self._g("icp_min_correspondences"))
        routes = read_routed_constellations(frame) if self._g("use_constellation_icp") else {}
        shared_tree = cKDTree(base_pts) if len(base_pts) else None
        sigma = float(self._g("obs_sigma"))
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
        fig_kw = dict(route_weight=float(self._g("figure_route_weight")), route_gate=float(self._g("figure_route_gate")),
                      route_huber=float(self._g("figure_route_huber")), route_sigma=float(self._g("figure_route_sigma")),
                      route_cost_weight=float(self._g("figure_route_cost_weight")))
        results, summaries, assoc_out, seed_costs = [], [], [], []
        for i, seed in enumerate(ctx["seeds"]):
            tgt, meta = self._target_for(i, ctx, ids, base_pts, routes)
            tree = shared_tree if len(tgt) == len(base_pts) else cKDTree(tgt)
            icp_kw = dict(max_iterations=int(self._g("icp_max_iterations")), gate_start=float(self._g("icp_max_association_distance")),
                          gate_end=float(self._g("icp_final_gate")), ratio=float(self._g("icp_ratio_test")), sigma=sigma,
                          outlier_cost=float(self._g("outlier_cost")), min_matches=min_m, tol=float(self._g("icp_tolerance")))
            eval_kw = dict(gate=float(self._g("weight_gate")), sigma=float(self._g("weight_sigma")),
                           outlier_cost=float(self._g("outlier_cost")), ratio=float(self._g("icp_ratio_test")))
            seed_pose = (seed.x, seed.y, seed.theta)
            if use_fig:
                s_pts, _ = fig.route_body(i)
                res = gated_icp_figure(obs, tgt, seed_pose, source_route=s_pts, target_route=r_pts, target_route_normals=r_nrm,
                                       tree=tree, route_tree=r_tree, route_info_weight=float(self._g("figure_route_info_weight")),
                                       source_colours=ctx["colours"], target_colours=base_colours if len(tgt) == len(base_pts) else None,
                                       **fig_kw, **icp_kw)
                seed_cost, _ = evaluate_pose_figure(obs, tgt, seed_pose, tree, source_route=s_pts, target_route=r_pts,
                    target_route_normals=r_nrm, route_tree=r_tree, route_gate=fig_kw["route_gate"],
                    route_sigma=fig_kw["route_sigma"], route_cost_weight=fig_kw["route_cost_weight"], **eval_kw)
            else:
                res = gated_icp(obs, tgt, seed_pose, tree=tree, source_colours=ctx["colours"],
                                target_colours=base_colours if len(tgt) == len(base_pts) else None, **icp_kw)
                seed_cost, _ = evaluate_pose(obs, tgt, seed_pose, tree, **eval_kw)
            seed_costs.append(seed_cost)
            good = res.ok and res.fitness >= float(self._g("icp_min_fitness")) and res.rmse <= float(self._g("icp_max_rmse"))
            results.append((res, good))
            Rm, Tm = pose_matrix(*res.pose)
            summaries.append({"index": i, "seed": [seed.x, seed.y, seed.theta], "pose": res.pose.tolist(), "R": Rm.tolist(),
                "T": Tm.tolist(), "rmse": res.rmse if np.isfinite(res.rmse) else None, "fitness": res.fitness,
                "matches": int(res.matches), "iterations": int(res.iterations), "converged": bool(res.converged),
                "target_points": int(len(tgt)), "matching_mode": matching_mode, "accepted": bool(good),
                "cost": res.cost if np.isfinite(res.cost) else None, "seed_cost": float(seed_cost),
                "route_source_points": int(getattr(res, "route_points", 0)), "route_matches": int(getattr(res, "route_matches", 0)),
                "route_target_points": int(0 if r_pts is None else len(r_pts)), "constellation_points": int(getattr(res, "route_points", 0)),
                "constellation_matches": int(getattr(res, "route_matches", 0)), "constellation_target_points": int(0 if r_pts is None else len(r_pts))})
            assoc_out.append({"index": i, "matching_mode": matching_mode, "associations": [
                {"observation_index": int(o), "landmark_id": meta[int(t)]["landmark_id"], "target_index": int(t),
                 "target_kind": meta[int(t)]["kind"], "edge": meta[int(t)]["edge"], "distance": float(d),
                 "observed_local": obs[int(o)].tolist(), "observed_world": transform(obs[int(o):int(o) + 1], res.pose)[0].tolist(),
                 "landmark_world": tgt[int(t)].tolist()} for o, t, d in zip(res.obs_idx, res.tgt_idx, res.dist)]})
        return results, summaries, assoc_out, seed_costs, r_pts

    def _process_frame(self, ctx):
        if not self._g("icp_enabled"):
            return
        if not self._mgr.claim_frame(ctx["frame"]):      # a perception frame is evidence exactly once
            self._counters["duplicate_evaluations"] = self._counters.get("duplicate_evaluations", 0) + 1
            return
        if self._g("registration") == "none":
            self._process_frame_scored(ctx)
            return
        t0 = time.perf_counter()
        frame, obs = ctx["frame"], ctx["obs"]
        ids, base_pts = self._map.confirmed()
        base_colours = self._map.colour[ids]
        min_m = int(self._g("icp_min_correspondences"))
        ctx["matching_mode"] = "confirmed"
        # The bootstrap/new-region case has no valid confirmed target tree to
        # score against.  Treat it as zero confirmed support and proceed to the
        # tentative fallback instead of calling fixed-pose scoring with no tree.
        if len(base_pts) >= min_m:
            results, summaries, assoc_out, seed_costs, pass_r_pts = self._run_icp_pass(
                ctx, ids, base_pts, base_colours, ctx["matching_mode"])
        else:
            results, summaries, assoc_out, seed_costs, pass_r_pts = [], [], [], [], None
        # Fall back only for the stated condition: the confirmed map supplied too
        # little correspondence geometry.  A well-supported confirmed match that
        # fails another quality gate is not silently replaced by tentative evidence.
        confirmed_support = max((res.matches for res, _ in results), default=0)
        if confirmed_support < min_m:
            tentative_ids, tentative_pts = self._map.tentative()
            # Keep the confirmed landmarks in the provisional target.  Replacing
            # them with tentative-only geometry created a gap when (for example)
            # two or three landmarks had just been promoted: neither set alone
            # met the minimum, although their joint map geometry did.
            provisional_ids = np.concatenate([ids, tentative_ids])
            provisional_pts = np.vstack([base_pts, tentative_pts])
            if len(tentative_pts) and len(provisional_pts) >= min_m:
                self.get_logger().info(
                    f"[ICP] frame {frame}: confirmed support={confirmed_support}; retrying against "
                    f"{len(ids)} confirmed + {len(tentative_pts)} tentative landmarks")
                ctx["matching_mode"] = "provisional"
                ids, base_pts = provisional_ids, provisional_pts
                base_colours = self._map.colour[ids]
                results, summaries, assoc_out, seed_costs, pass_r_pts = self._run_icp_pass(
                    ctx, ids, base_pts, base_colours, ctx["matching_mode"])
            else:
                self.get_logger().info(
                    f"[ICP] frame {frame}: confirmed support={confirmed_support}; only "
                    f"{len(ids)} confirmed + {len(tentative_pts)} tentative landmarks — measurement withheld")
                self._counters["icp_failed"] += 1
                for e in self._mgr.note_no_valid_hypothesis():
                    self.get_logger().info(f"[recovery] frame {frame}: {e}")
                self._extend_from_prior(ctx, "no usable map geometry")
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
        # The pass result is the source of truth for diagnostics too; in
        # provisional mode no route target was admitted to the registration.
        r_pts = pass_r_pts

        # Registration was performed above.  Keep the downstream scoring, recovery,
        # consensus and fusion pipeline exactly shared between both target modes.
        for i, seed in ():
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
                    route_info_weight=float(self._g("figure_route_info_weight")), source_colours=ctx["colours"],
                    target_colours=base_colours if len(tgt) == len(base_pts) else None, **fig_kw, **icp_kw)
                seed_cost, seed_matches = evaluate_pose_figure(
                    obs, tgt, seed_pose, tree, source_route=s_pts, target_route=r_pts,
                    target_route_normals=r_nrm, route_tree=r_tree, route_gate=fig_kw["route_gate"],
                    route_sigma=fig_kw["route_sigma"], route_cost_weight=fig_kw["route_cost_weight"], **eval_kw)
            else:
                res = gated_icp(obs, tgt, seed_pose, tree=tree, source_colours=ctx["colours"],
                                target_colours=base_colours if len(tgt) == len(base_pts) else None, **icp_kw)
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
        self._counters["icp_runs"] += 1 + int(ctx["matching_mode"] == "provisional")
        # The scoring boundary owns externally visible similarity/ranking/ambiguity
        # semantics.  Its ICP adapter wraps the unchanged registration results here;
        # a GNN backend can replace this one without touching the estimator, manager,
        # consensus, or map code.
        candidates = [CandidateConstellation(
                          i, np.array([seed.x, seed.y, seed.theta]), ctx["t"], frame,
                          points=transform(obs, np.array([seed.x, seed.y, seed.theta])))
                      for i, seed in enumerate(ctx["seeds"])]
        request = ScoringRequest(ReferenceConstellation(obs, ctx["t"], frame, ctx["colours"]), candidates,
                                 frame_info={"map_frame": self._g("map_frame_id"),
                                             "reference_coordinate_frame": self._g("body_frame_id"),
                                             "candidate_coordinate_frame": self._g("map_frame_id"), "source_frame": frame,
                                             "timestamp": ctx["t"], "backend_inputs": "icp"})
        def cached_icp_match(_request, candidate):
            index = int(candidate.hypothesis_id)
            return results[index][0], seed_costs[index]
        scoring = IcpScoringBackend(cached_icp_match, float(self._g("icp_min_fitness")),
                                    float(self._g("icp_max_rmse"))).score(request)
        score_by_id = {score.hypothesis_id: score for score in scoring.scores}
        rank_by_id = {hypothesis_id: rank for rank, hypothesis_id in enumerate(scoring.ranked_hypotheses, start=1)}
        for summary in summaries:
            scored = score_by_id[summary["index"]]
            summary["similarity"] = scored.similarity
            summary["rank"] = rank_by_id[summary["index"]]
            summary["matching_quality"] = {"accepted": scored.quality.accepted, "matches": scored.quality.matches,
                                           "fitness": scored.quality.fitness, "rmse": scored.quality.rmse,
                                           "converged": scored.quality.converged}
            summary["scoring_ambiguous"] = scoring.ambiguous
        self._record_summary(frame, summaries)
        write_data_associations(frame, assoc_out)

        good = [results[score.hypothesis_id][0] for score in scoring.scores if score.quality.accepted]
        if not good:
            self._counters["icp_failed"] += 1
            self.get_logger().info(f"[ICP] frame {frame}: no hypothesis passed quality gates "
                                   f"(best matches={max(r.matches for r, _ in results)})")
            for e in self._mgr.note_no_valid_hypothesis():
                self.get_logger().info(f"[recovery] frame {frame}: {e}")
            self._extend_from_prior(ctx, "icp failed")
            return

        n = self._n
        seed_poses = np.array([[hy.x, hy.y, hy.theta] for hy in ctx["seeds"]])     # n persistent + scouts
        refined = np.array([r.pose for r, _ in results])
        okm = np.array([g for _, g in results])
        ids_arr = np.asarray(ids)
        matched = [set(int(ids_arr[t]) for t in r.tgt_idx if 0 <= int(t) < len(ids_arr)) for r, _ in results]

        # ONE evidence update for this frame, however many candidates (persistent + scouts) were evaluated on it
        ev = self._mgr.evaluate(
            prior=ctx["prior"], P3=ctx["P"], seed_poses=seed_poses, refined=refined, ok=okm,
            seed_cost=np.array(seed_costs), refined_cost=np.array([r.cost for r, _ in results]),
            n_obs=len(obs), covs=np.array([r.cov for r, _ in results]), matched_ids=matched,
            allow_low_quality=ctx["matching_mode"] == "provisional")
        for e in ev.events:
            self.get_logger().info(f"[recovery] frame {frame}: {e}")
        particles, w_new, bad, neff = ev.particles, ev.w, ev.replaced, ev.neff
        off = self._mgr.offsets
        for i, s in enumerate(summaries):
            s["weight"] = float(w_new[i]) if i < n else 0.0
            s["replaced"] = bool(bad[i]) if i < n else False
            s["transient"] = bool(i >= n)
            s["promoted"] = bool(i in ev.promoted_scouts)
        self._record_summary(frame, summaries)

        if not ev.use_any:
            self._mgr.note_correction_outcome(False)
            self.get_logger().info(f"[ICP] frame {frame}: no usable hypothesis after quality check "
                                   f"(quality={ev.quality:.2f}, level={ev.level}) — measurement withheld")
            self._extend_from_prior(ctx, "no usable hypothesis")
            return

        # measurement = weighted average of the surviving hypotheses (+ scouts that took over a slot)
        est = ev.fuse_refined if self._g("estimate_from") == "refined" else ev.fuse_particle
        cluster, modes = consistent_hypothesis_cluster(
            est, ev.fuse_w, ev.fuse_cov, xy_gate=float(self._g("consensus_cluster_xy")),
            yaw_gate=float(self._g("consensus_cluster_yaw")), ambiguity_ratio=float(self._g("consensus_ambiguity_ratio")))
        if modes["ambiguous"] or len(cluster) == 0:
            self.get_logger().info(f"[ICP] frame {frame}: unresolved pose modes {modes['clusters']} — measurement withheld")
            self._mgr.note_correction_outcome(False)
            # No prior-based map extension here: localisation ambiguity must not create permanent map content.
            return
        z, R, spread = fuse_hypotheses(est[cluster], ev.fuse_w[cluster], ev.fuse_cov[cluster])
        if math.sqrt(max(spread[0, 0], spread[1, 1])) > float(self._g("ambiguity_reject_xy")):
            self.get_logger().info(f"[ICP] frame {frame}: hypotheses disagree (spread "
                                   f"{math.sqrt(max(spread[0, 0], spread[1, 1])):.2f} m) — measurement withheld")
            self._mgr.note_correction_outcome(False)
            self._extend_from_prior(ctx, "ambiguous")
            return
        R = float(self._g("meas_cov_scale")) * R + np.diag([float(self._g("meas_floor_xy")) ** 2] * 2
                                                           + [float(self._g("meas_floor_theta")) ** 2])
        if ctx["matching_mode"] == "provisional":
            # Preserve every ICP acceptance condition; reduce only the ESEKF's
            # confidence in geometry whose landmark positions are still tentative.
            R *= float(self._g("provisional_meas_cov_scale"))

        innov = np.array([z[0] - ctx["prior"][0], z[1] - ctx["prior"][1], wrap_angle(z[2] - ctx["prior"][2])])
        S = ctx["P"] + R
        maha = float(innov @ np.linalg.solve(S, innov))
        # Keep the full frame context, including matching_mode, across the delayed
        # ESEKF transaction.  It must be registered before publishing: the worker
        # can accept and publish a result before this callback returns.
        self._awaiting_update[_stamp_key(ctx["stamp"])] = ctx
        self._publish_measurement(ctx["stamp"], z, R)
        self._counters["measurements"] += 1
        while len(self._awaiting_update) > 12:     # ESEKF never confirmed (gated/rejected): extend from prior
            self._extend_from_prior(self._awaiting_update.pop(next(iter(self._awaiting_update))), "update not confirmed")
            self._mgr.note_correction_outcome(False)

        diag = {"effective_hypotheses": neff, "replaced": int(bad.sum()),
                "cloud_spread_xy": float(math.sqrt(max(float(w_new @ (off[:, 0] ** 2 + off[:, 1] ** 2)) / 2.0, 0.0))),
                "spread_xy": float(math.sqrt(max(spread[0, 0], spread[1, 1]))), "mahalanobis_vs_prior": maha,
                "n_good": len(good), "weights": w_new.tolist(),
                "recovery_level": ev.level, "mode": ev.mode, "frame_quality": ev.quality,
                "matching_mode": ctx["matching_mode"],
                "evidence_factor": ev.evidence_factor, "reject_streak": self._mgr.reject_streak,
                "scouts": int(len(ctx["seeds"]) - n), "promoted": len(ev.promoted), "pose_modes": modes["clusters"]}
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
            f"[ICP] frame {frame} ({ctx['matching_mode']}) | good={len(good)}/{len(results)} | matches={good[best].matches} "
            f"rmse={good[best].rmse:.3f} | route src/tgt/match={getattr(good[best], 'route_points', 0)}/"
            f"{0 if r_pts is None else len(r_pts)}/{getattr(good[best], 'route_matches', 0)} | innov=({innov[0]:+.2f},{innov[1]:+.2f},{math.degrees(innov[2]):+.1f}°) "
            f"maha={maha:.1f} | {ev.mode}(L{ev.level}) q={ev.quality:.2f} ev={ev.evidence_factor:.2f} | neff={neff:.1f} repl={int(bad.sum())} spread={diag['cloud_spread_xy']:.2f} | map={self._map.size} | {1000 * (time.perf_counter() - t0):.0f} ms "
            f"(latency from scan {1000 * (time.perf_counter() - ctx['wall']):.0f} ms)")

    # ------------------------------------------------ D1: rank hypotheses at their fixed pose (no ICP)
    def _scoring(self):
        if getattr(self, "_scorer_obj", None) is None:
            kw = dict(sigma=float(self._g("scoring_sigma")), outlier_cost=float(self._g("outlier_cost")),
                      q_min=float(self._g("scoring_q_min")), min_matches=int(self._g("scoring_min_matches")),
                      pred_recall_min=float(self._g("scoring_pred_recall_min")))
            if self._g("scoring_backend") == "gnn":
                import sys as _sys
                if self._g("gnn_src"):
                    _sys.path.insert(0, str(self._g("gnn_src")))
                import torch
                import fsmatch.config as _fc
                from fsmatch.inference.ranker import HypothesisRanker
                torch.serialization.add_safe_globals(
                    [getattr(_fc, n) for n in dir(_fc) if n.endswith("Config") and isinstance(getattr(_fc, n), type)])
                payload = torch.load(str(self._g("gnn_checkpoint")), map_location="cpu", weights_only=True)
                self._scorer_obj = GnnScoringBackend(HypothesisRanker.load(payload), **kw)
            else:
                self._scorer_obj = ColourNNScoringBackend(**kw)
        return self._scorer_obj

    def _process_frame_scored(self, ctx):
        frame, obs = ctx["frame"], ctx["obs"]
        prior, P3 = ctx["prior"], ctx["P"]
        poses = np.array([[h.x, h.y, h.theta] for h in ctx["seeds"]], dtype=float)
        fxy, fth = self._mgr._sigmas(P3)
        min_m = int(self._g("scoring_min_matches"))
        backend = self._scoring()

        def run(mxy, mcl):
            cands = predict_candidates(mxy, mcl, poses, ctx["t"], frame)
            req = ScoringRequest(ReferenceConstellation(obs, ctx["t"], frame, ctx["colours"]), cands,
                                 frame_info={"kernel_xy": fxy, "kernel_theta": fth, "backend_inputs": "map_prediction",
                                             "candidate_coordinate_frame": "candidate_body"})
            return backend.score(req)

        ids, map_xy = self._map.confirmed()
        map_cls = self._map.colour[ids]
        ctx["matching_mode"] = "confirmed"
        res, support = None, 0
        if len(map_xy) >= min_m:
            res = run(map_xy, map_cls)
            support = max(sc.quality.matches for sc in res.scores)
        if support < min_m:                       # same fallback rule as the ICP path (_process_frame)
            t_ids, t_xy = self._map.tentative()
            if len(t_xy) and len(map_xy) + len(t_xy) >= min_m:
                res = run(np.vstack([map_xy, t_xy]) if len(map_xy) else t_xy,
                          np.concatenate([map_cls, self._map.colour[t_ids]]))
                ctx["matching_mode"] = "provisional"
            elif res is None:
                self._mgr.note_correction_outcome(False)
                self._counters["icp_failed"] += 1
                self._extend_from_prior(ctx, "no map support")
                return
        by_id = {sc.hypothesis_id: sc for sc in res.scores}
        cost = np.array([by_id[i].backend_data["cost"] for i in range(len(poses))], dtype=float)
        ok = np.array([by_id[i].quality.accepted for i in range(len(poses))], dtype=bool)
        kcov = np.tile(np.diag([fxy ** 2, fxy ** 2, fth ** 2])[None], (len(poses), 1, 1))
        ev = self._mgr.evaluate(prior=prior, P3=P3, seed_poses=poses, refined=poses, ok=ok, seed_cost=cost,
                                refined_cost=cost, n_obs=len(obs), covs=kcov, matched_ids=[set() for _ in poses],
                                allow_low_quality=ctx["matching_mode"] == "provisional")
        self._counters["icp_runs"] += 1
        if not ev.use_any:
            self._mgr.note_correction_outcome(False)
            self._counters["icp_failed"] += 1
            self._extend_from_prior(ctx, "no usable hypothesis")
            return
        est = ev.fuse_refined
        cluster, modes = consistent_hypothesis_cluster(
            est, ev.fuse_w, ev.fuse_cov, xy_gate=float(self._g("consensus_cluster_xy")),
            yaw_gate=float(self._g("consensus_cluster_yaw")), ambiguity_ratio=float(self._g("consensus_ambiguity_ratio")))
        if modes["ambiguous"] or len(cluster) == 0:
            self._mgr.note_correction_outcome(False)
            return
        z, R, spread = fuse_hypotheses(est[cluster], ev.fuse_w[cluster], ev.fuse_cov[cluster])
        if math.sqrt(max(spread[0, 0], spread[1, 1])) > float(self._g("ambiguity_reject_xy")):
            self._mgr.note_correction_outcome(False)
            self._extend_from_prior(ctx, "ambiguous")
            return
        R = float(self._g("noicp_r_scale")) * R + np.diag([float(self._g("meas_floor_xy")) ** 2] * 2
                                                          + [float(self._g("meas_floor_theta")) ** 2])
        if ctx["matching_mode"] == "provisional":
            R *= float(self._g("provisional_meas_cov_scale"))
        gain = float(self._g("ranking_margin_gain"))
        if gain > 0 and len(cost) > 1:
            c = np.sort(cost)
            margin = (c[1] - c[0]) / (max(len(obs), 1) * float(self._g("outlier_cost")))
            ref = float(self._g("ranking_margin_ref"))
            R *= 1.0 + gain * max(0.0, (ref - margin) / ref)
        self._awaiting_update[_stamp_key(ctx["stamp"])] = ctx
        self._publish_measurement(ctx["stamp"], z, R)
        self._counters["measurements"] += 1
        while len(self._awaiting_update) > 12:
            self._extend_from_prior(self._awaiting_update.pop(next(iter(self._awaiting_update))), "update not confirmed")
            self._mgr.note_correction_outcome(False)

    def _extend_from_prior(self, ctx, why):
        """Discard uncertain map evidence while retaining only vehicle-state propagation.

        A rejected/ambiguous correction must not confirm, add, or move a landmark:
        otherwise a wrong ESEKF prior can turn tentative map content into durable truth.
        """
        self._map_tick += 1
        stats = {"matched": 0, "added": 0, "quarantined": 0}
        if self._g("extend_tentative_from_prior") and ctx.get("obs") is not None and len(ctx["obs"]):
            stats = self._map.integrate(transform(ctx["obs"], ctx["prior"]), self._map_tick,
                                        update_existing=False, vehicle_pose=ctx["prior"], pose_cov=ctx.get("P"),
                                        colours=ctx.get("colours"), localisation_confident=True,
                                        allow_new=True, confirm=False)
        self._map.prune(self._map_tick)
        self._counters["map_from_prior"] = self._counters.get("map_from_prior", 0) + 1
        self.get_logger().debug(f"[map] frame {ctx['frame']} extended from prior ({why}): {stats}")

    # -------------------------------------------------- ESEKF posterior → map
    def _update_result_cb(self, msg: PoseWithCovarianceStamped):
        ctx = self._awaiting_update.pop(_stamp_key(msg.header.stamp), None)
        if ctx is None:
            return
        if msg.header.frame_id != self._g("map_frame_id"):
            self.get_logger().warn(f"[sync] rejected corrected pose in frame '{msg.header.frame_id}'")
            self._extend_from_prior(ctx, "wrong correction frame")
            return
        pose = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y, _yaw(msg.pose.pose.orientation)])
        if ctx.get("figure") is not None:
            self._figs.set_posterior(ctx["frame"], pose)   # figure is now placed by the corrected pose
        self._map_tick += 1
        # Only the RAW cone observations (kind 0) are integrated. Constellation route points (kind 1)
        # live in the FigureStore and are never passed to the landmark map, so they cannot be born as cones.
        P = np.asarray(msg.pose.covariance, float).reshape(6, 6)[np.ix_([0, 1, 5], [0, 1, 5])]
        stats = self._map.integrate(transform(ctx["obs"], pose), self._map_tick,
                                    vehicle_pose=pose, pose_cov=P, colours=ctx["colours"], localisation_confident=True)
        pruned = self._map.prune(self._map_tick)
        self.get_logger().debug(f"[map] frame {ctx['frame']} ({ctx.get('matching_mode', 'confirmed')}): "
                                f"{stats} pruned={pruned} size={self._map.size}")

    # ------------------------------------------- ESEKF verdict on every measurement
    def _update_status_cb(self, msg: String):
        try:
            d = json.loads(msg.data)
            key = (int(d["sec"]), int(d["nanosec"]))
        except (ValueError, KeyError, TypeError):
            return
        accepted = bool(d.get("accepted"))
        soft = d.get("reason") == "soft_accepted"
        self._mgr.note_correction_outcome(accepted, soft=soft)
        if accepted:
            return                                     # the map update happens in _update_result_cb
        ctx = self._awaiting_update.pop(key, None)
        if ctx is not None:                            # rejected: stop waiting, still grow the map from the prior
            self._counters["esekf_rejected"] = self._counters.get("esekf_rejected", 0) + 1
            self._extend_from_prior(ctx, f"esekf {d.get('reason')}")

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
        o.header.frame_id = self._g("map_frame_id")
        o.child_frame_id = self._g("body_frame_id")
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
