from __future__ import annotations
from std_msgs.msg import Int32
import json
import math
import numpy as np
import rclpy
import os
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from scipy.spatial import cKDTree
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
import sensor_msgs_py.point_cloud2 as pc2  # Used for pc2.read_points
from slam.slam_core import (
    Hypothesis,
    ROUTES_PATH,
    ICP_MAX_ASSOCIATION_DISTANCE,
    ICP_MAX_ITERATIONS,
    ICP_MIN_CORRESPONDENCES,
    ICP_SUMMARY_PATH,
    ICP_TOLERANCE,
    VehicleState,
    _odom_delta,
    append_replacement_log,
    atomic_write_text,
    build_constellation_icp_target,
    icp_register_points,
    init_particles,
    pose_matrix,
    propagate,
    read_routed_constellations,
    stabilize_hypotheses,
    transform_points,
    wrap_angle,
    write_hypotheses,
    write_raw_cones,
    associate_observations_to_landmarks,
    particle_filter_correction,
    SLAM_N_PARTICLES,
    write_data_associations,
    write_esekf_proxy_correction,
    write_pf_state,
    write_state,
)

def _quat_to_yaw(q) -> float:
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


class SlamNode(Node):

    def __init__(self):
        super().__init__("hypothesis_node")

        # ── 1. DECLARE ALL ROS PARAMETERS ────────────────────────────────────
        self.declare_parameter("odom_topic", "/ground_truth/odom")
        self.declare_parameter("cones_topic", "/perception/cones")
        self.declare_parameter("esekf_prediction_topic", "esekf/odom")
        self.declare_parameter("proxy_state_topic", "/slam/proxy_state")
        self.declare_parameter("linear_noise", 0.04)
        self.declare_parameter("angular_noise", 0.018)
        self.declare_parameter("recovery_radius", 2.5)
        self.declare_parameter("recovery_heading", 0.8)
        self.declare_parameter("publish_particles", True)
        
        # ICP Specific Parameters (Falling back to slam_core imported constants)
        self.declare_parameter("obs_sigma", 0.35)
        self.declare_parameter("icp_enabled", True)
        self.declare_parameter("icp_max_association_distance", ICP_MAX_ASSOCIATION_DISTANCE)
        self.declare_parameter("icp_max_iterations", ICP_MAX_ITERATIONS)
        self.declare_parameter("icp_tolerance", ICP_TOLERANCE)
        self.declare_parameter("icp_min_correspondences", ICP_MIN_CORRESPONDENCES)
        self.declare_parameter("use_constellation_icp", True)
        self.declare_parameter("constellation_max_route_points", 16)
        self.declare_parameter("landmark_merge_radius", 0.45)

        # ── 2. EXTRACT PARAMETER VALUES INTO ATTRIBUTES ──────────────────────
        self._odom_topic = self.get_parameter("odom_topic").get_parameter_value().string_value
        self._cones_topic = self.get_parameter("cones_topic").get_parameter_value().string_value
        self._esekf_prediction_topic = self.get_parameter("esekf_prediction_topic").get_parameter_value().string_value
        self._proxy_state_topic = self.get_parameter("proxy_state_topic").get_parameter_value().string_value
        
        self._lin_noise = self.get_parameter("linear_noise").get_parameter_value().double_value
        self._ang_noise = self.get_parameter("angular_noise").get_parameter_value().double_value
        self._recovery_radius = self.get_parameter("recovery_radius").get_parameter_value().double_value
        self._recovery_heading = self.get_parameter("recovery_heading").get_parameter_value().double_value
        self._pub_parts = self.get_parameter("publish_particles").get_parameter_value().bool_value
        
        # Core ICP & Filter settings
        self._sigma = self.get_parameter("obs_sigma").get_parameter_value().double_value
        self._landmark_merge_radius = self.get_parameter("landmark_merge_radius").get_parameter_value().double_value
        self._icp_enabled = self.get_parameter("icp_enabled").get_parameter_value().bool_value
        self._icp_max_association_distance = self.get_parameter("icp_max_association_distance").get_parameter_value().double_value
        self._icp_max_iterations = self.get_parameter("icp_max_iterations").get_parameter_value().integer_value
        self._icp_tolerance = self.get_parameter("icp_tolerance").get_parameter_value().double_value
        self._icp_min_correspondences = self.get_parameter("icp_min_correspondences").get_parameter_value().integer_value
        self._use_constellation_icp = self.get_parameter("use_constellation_icp").get_parameter_value().bool_value
        self._constellation_max_route_points = self.get_parameter("constellation_max_route_points").get_parameter_value().integer_value
        # Set particle count from core constants
        self._n = SLAM_N_PARTICLES

        # ── 3. INTERNAL STATE TRACKING ───────────────────────────────────────
        self._hypotheses  = None
        self._prev_odom   = None
        self._pending_obs = None          
        self._frame       = 0
        self._logged_first_cones = False
        self._cone_msg_count = 0
        self._empty_cone_msg_count = 0

        # Asynchronous trigger dictionary queue
        self._unfused_frames = {}           
        self._latest_constellation_frame = -1 
        
        # Map / Geometry State
        self._landmark_pos = np.empty((0, 2), dtype=float)
        self._global_poly = np.empty((0, 2), dtype=float)
        self._global_poly_tree = None
        self._landmark_tree = None
        self._icp_summary = []
        self._latest_esekf_prediction = None
        
        # ── 4. QOS PROFILE CONFIGURATION ──────────────────────────────────────
        best_effort_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # ── 5. ROS SUBSCRIBERS ────────────────────────────────────────────────
        self._odom_sub = self.create_subscription(
            Odometry, self._odom_topic, self._odom_cb, 10
        )
        self._cones_sub = self.create_subscription(
            PointCloud2, self._cones_topic, self._cones_cb, best_effort_qos
        )
        self._esekf_sub = self.create_subscription(
            Odometry, self._esekf_prediction_topic, self._esekf_prediction_cb, 10
        )
        self._trigger_sub = self.create_subscription(
            Int32, "/slam/constellations_ready", self._trigger_cb, 10
        )
        
        self.create_timer(2.0, self._diagnostics_cb)

        # ── 6. ROS PUBLISHERS ─────────────────────────────────────────────────
        self._pose_pub = self.create_publisher(PoseStamped, "/slam/pose", 10)
        self._proxy_pub = self.create_publisher(Odometry, self._proxy_state_topic, 10)
        if self._pub_parts:
            self._part_pub = self.create_publisher(PointCloud2, "/slam/particles", 10)

        self.get_logger().info(f"SlamNode ready — {self._n} particles")

    def _check_and_fire_icp(self):
        """Cross-references arriving data with arriving constellations and fires instantly."""
        frames_to_process = []
        
        for frame in sorted(self._unfused_frames.keys()):
            # If map is completely empty (first frame), fire instantly.
            # Otherwise, fire if the previous frame's constellations are ready.
            if len(self._landmark_pos) == 0 or frame <= self._latest_constellation_frame + 1:
                frames_to_process.append(frame)
                
        for frame in frames_to_process:
            data = self._unfused_frames.pop(frame)
            self._fuse_and_publish(data["cone_obs"], data["stamp"], data["state"])
    def _trigger_cb(self, msg: Int32):
        """Called the absolute millisecond the worker script writes to disk."""
        self._latest_constellation_frame = max(self._latest_constellation_frame, msg.data)
        self._check_and_fire_icp()

    def _odom_cb(self, msg: Odometry):
        self._frame += 1
        yaw = _quat_to_yaw(msg.pose.pose.orientation)
        curr = VehicleState(
            frame=self._frame,
            car_x=msg.pose.pose.position.x,
            car_y=msg.pose.pose.position.y,
            heading=yaw,
        )

        if self._hypotheses is None:
            self._hypotheses = init_particles(curr, n=self._n)
            self._prev_odom  = curr
            write_hypotheses(curr.frame, self._hypotheses)
            write_state(curr)
            self._publish_pose(curr, msg.header.stamp)
            self.get_logger().info(f"Initialised {self._n} particles")
            return

        # ── motion update ─────────────────────────────────────────────────────
        delta = _odom_delta(self._prev_odom, curr)
        self._hypotheses = propagate(
            self._hypotheses, delta,
            linear_noise=self._lin_noise, angular_noise=self._ang_noise,
        )
        self._hypotheses, recovered, replacement_events = stabilize_hypotheses(
            self._hypotheses, curr,
            recovery_radius=self._recovery_radius, recovery_heading=self._recovery_heading,
        )
        if recovered:
            try:
                append_replacement_log(curr.frame, replacement_events, len(self._hypotheses))
            except OSError as error:
                self.get_logger().error(f"Failed to write hypothesis replacement log: {error}")
                
        self._prev_odom = curr
        write_hypotheses(curr.frame, self._hypotheses)
        write_state(curr)
        self._publish_pose(curr, msg.header.stamp)

        # Map current frame into memory
        if self._pending_obs is not None:
            self._unfused_frames[curr.frame] = {
                "cone_obs": self._pending_obs,
                "stamp": msg.header.stamp,
                "state": curr
            }
            self._pending_obs = None
            
        self._check_and_fire_icp()

    def _cones_cb(self, msg: PointCloud2):
        self._cone_msg_count += 1
        if self._hypotheses is None:
            return

        try:
            pts = pc2.read_points(msg, field_names=("x", "y"), skip_nans=True)
            cone_obs = np.array([[float(p[0]), float(p[1])] for p in pts], dtype=float)
        except Exception:
            return

        if len(cone_obs) == 0:
            self._empty_cone_msg_count += 1
            return

        write_raw_cones(self._prev_odom.frame, cone_obs)
        if not self._logged_first_cones:
            self._logged_first_cones = True
            
        self._pending_obs = cone_obs
        
        # Map current frame into memory
        if self._prev_odom is not None:
            frame = self._prev_odom.frame
            self._unfused_frames[frame] = {
                "cone_obs": self._pending_obs,
                "stamp": msg.header.stamp,
                "state": self._prev_odom
            }
            self._pending_obs = None
            
        self._check_and_fire_icp()

    def _esekf_prediction_cb(self, msg: Odometry):
        yaw = _quat_to_yaw(msg.pose.pose.orientation)
        self._latest_esekf_prediction = {
            "stamp": msg.header.stamp,
            "x": float(msg.pose.pose.position.x),
            "y": float(msg.pose.pose.position.y),
            "theta": float(yaw),
            "v": float(msg.twist.twist.linear.x),
            "omega": float(msg.twist.twist.angular.z),
        }

    def _rebuild_landmark_tree(self):
        self._landmark_tree = (
            cKDTree(self._landmark_pos)
            if len(self._landmark_pos) > 0
            else None
        )

    def _merge_landmarks(self, world_points: np.ndarray):
        points = np.asarray(world_points, dtype=float).reshape(-1, 2)
        if len(points) == 0:
            return
        if len(self._landmark_pos) == 0:
            self._landmark_pos = points.copy()
            self._rebuild_landmark_tree()
            return

        tree = self._landmark_tree
        if tree is None:
            tree = cKDTree(self._landmark_pos)
        distances, indices = tree.query(
            points,
            k=1,
            distance_upper_bound=self._landmark_merge_radius,
        )
        additions = []
        for point, distance, index in zip(points, distances, indices):
            if np.isfinite(distance) and index < len(self._landmark_pos):
                self._landmark_pos[index] = 0.8 * self._landmark_pos[index] + 0.2 * point
            else:
                additions.append(point)
        if additions:
            self._landmark_pos = np.vstack([self._landmark_pos, additions])
        self._rebuild_landmark_tree()

    def _hypothesis_from_transform(
        self,
        rotation: np.ndarray,
        translation: np.ndarray,
        weight: float,
    ) -> Hypothesis:
        theta = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
        return Hypothesis(
            x=float(translation[0]),
            y=float(translation[1]),
            theta=wrap_angle(theta),
            weight=float(weight),
        )

    def _record_icp_summary(self, frame: int, summaries: list[dict]):
        self._icp_summary = summaries
        serializable = {
            "frame": int(frame),
            "landmarks": int(len(self._landmark_pos)),
            "hypotheses": summaries,
        }
        atomic_write_text(ICP_SUMMARY_PATH, json.dumps(serializable, indent=2))

    def _publish_proxy_state(
        self,
        pf_state: VehicleState,
        stamp,
        diagnostics: dict,
    ):
        prediction = self._latest_esekf_prediction
        pred_x = prediction["x"] if prediction is not None else self._prev_odom.car_x
        pred_y = prediction["y"] if prediction is not None else self._prev_odom.car_y
        pred_theta = (
            prediction["theta"] if prediction is not None else self._prev_odom.heading
        )
        pred_v = prediction["v"] if prediction is not None else 0.0
        pred_omega = prediction["omega"] if prediction is not None else 0.0

        residual = {
            "dx": float(pf_state.car_x - pred_x),
            "dy": float(pf_state.car_y - pred_y),
            "dtheta": float(wrap_angle(pf_state.heading - pred_theta)),
        }
        write_esekf_proxy_correction(
            pf_state.frame,
            {
                "prediction": {
                    "x": float(pred_x),
                    "y": float(pred_y),
                    "theta": float(pred_theta),
                    "v": float(pred_v),
                    "omega": float(pred_omega),
                },
                "pf_state": {
                    "x": float(pf_state.car_x),
                    "y": float(pf_state.car_y),
                    "theta": float(pf_state.heading),
                },
                "residual": residual,
                "diagnostics": diagnostics,
            },
        )

        msg = Odometry()
        msg.header.stamp = stamp
        msg.header.frame_id = "map"
        msg.child_frame_id = "base_link"
        msg.pose.pose.position.x = float(pf_state.car_x)
        msg.pose.pose.position.y = float(pf_state.car_y)
        msg.pose.pose.position.z = 0.0
        msg.pose.pose.orientation.z = math.sin(pf_state.heading * 0.5)
        msg.pose.pose.orientation.w = math.cos(pf_state.heading * 0.5)
        msg.twist.twist.linear.x = float(pred_v)
        msg.twist.twist.angular.z = float(pred_omega)
        self._proxy_pub.publish(msg)

    def _best_icp_index(self) -> int:
        finite = [
            item
            for item in self._icp_summary
            if item.get("rmse", math.inf) is not None and np.isfinite(item["rmse"])
        ]
        if not finite:
            return 0
        best = min(
            finite,
            key=lambda item: (
                -float(item.get("fitness", 0.0)),
                float(item.get("rmse", math.inf)),
            ),
        )
        return int(best["index"])

    def _fuse_and_publish(self, cone_obs: np.ndarray, stamp, state=None):
        # 1. Use the precisely tracked state if provided by the trigger queue,
        #    otherwise fall back safely to the latest raw odom update state.
        odom_state = state if state is not None else self._prev_odom
        
        if odom_state is None or self._hypotheses is None:
            return
        write_raw_cones(odom_state.frame, cone_obs)

        if not self._icp_enabled:
            self.get_logger().debug(
                f"Published {len(cone_obs)} cones for frame {odom_state.frame}"
            )
            return

        if len(self._landmark_pos) == 0:
            rotation, translation = pose_matrix(
                odom_state.car_x,
                odom_state.car_y,
                odom_state.heading,
            )
            self._merge_landmarks(transform_points(cone_obs, rotation, translation))
            summaries = []
            associations_by_hypothesis = []
            for index, hypothesis in enumerate(self._hypotheses):
                h_rotation, h_translation = pose_matrix(
                    hypothesis.x,
                    hypothesis.y,
                    hypothesis.theta,
                )
                associations = associate_observations_to_landmarks(
                    cone_obs,
                    self._landmark_pos,
                    h_rotation,
                    h_translation,
                    max_distance=self._icp_max_association_distance,
                )
                associations_by_hypothesis.append(
                    {"index": index, "associations": associations}
                )
                summaries.append(
                    {
                        "index": index,
                        "R": h_rotation.tolist(),
                        "T": h_translation.tolist(),
                        "rmse": None,
                        "fitness": 0.0,
                        "iterations": 0,
                        "matches": 0,
                        "converged": False,
                    }
                )
            self._record_icp_summary(odom_state.frame, summaries)
            write_data_associations(odom_state.frame, associations_by_hypothesis)
            self.get_logger().info(
                f"[ICP] Initialized landmark target map with "
                f"{len(self._landmark_pos)} cones"
            )
            write_hypotheses(odom_state.frame, self._hypotheses)
            return

        refined = []
        summaries = []
        associations_by_hypothesis = []

        # ─── Safely read latest available routes from ROUTES_PATH ───

        hypothesis_routes_dict = {}
        hypothesis_cones_dict = {}

        if self._use_constellation_icp and os.path.exists(ROUTES_PATH):
            try:
                with open(ROUTES_PATH, "r") as f:
                    routes_data = json.load(f)
                
                hypotheses_list = routes_data.get("hypotheses", [])
                
                if isinstance(hypotheses_list, list):
                    for item in hypotheses_list:
                        if isinstance(item, dict) and "index" in item:
                            idx = int(item["index"])
                            # Store the list of route segments
                            hypothesis_routes_dict[idx] = item.get("routes", [])
                            # Store the peer cones array belonging to this hypothesis
                            hypothesis_cones_dict[idx] = item.get("cones", [])
            except Exception as e:
                self.get_logger().error(f"Failed to read asynchronous routes: {e}")

        for index, hypothesis in enumerate(self._hypotheses):
            rotation, translation = pose_matrix(hypothesis.x, hypothesis.y, hypothesis.theta)

            route_segments = hypothesis_routes_dict.get(index, [])
            cone_data = hypothesis_cones_dict.get(index, [])

            combined_icp_target = {"cones": cone_data, "routes": route_segments}
            target_points, target_metadata = build_constellation_icp_target(
                self._landmark_pos, combined_icp_target, hypothesis,
                max_route_points=self._constellation_max_route_points,
            )

            # ── Pull the hypothesis's own constellation cones into SOURCE instead of
            #    letting build_constellation_icp_target re-project them (through a
            #    now-stale pose) into TARGET. They're already local-frame, same as
            #    cone_obs, so no transform is needed — just stack them.
            constellation_local_pts = (
                np.asarray(cone_data, dtype=float).reshape(-1, 3)[:, 1:3]
                if len(cone_data) else np.empty((0, 2), dtype=float)
            )
            source_points = (
                np.vstack([cone_obs, constellation_local_pts])
                if len(constellation_local_pts) else cone_obs
            )

            result = icp_register_points(
                source_points,          # <- augmented source
                target_points,
                rotation, translation,
                hypothesis_index=index,
                max_iterations=self._icp_max_iterations,
                tolerance=self._icp_tolerance,
                max_association_distance=self._icp_max_association_distance,
                min_correspondences=self._icp_min_correspondences,
                logger=self.get_logger().info,
            )
            rmse = float(result["rmse"])
            fitness = float(result["fitness"])
            # keep the *actual* observation associations tied to cone_obs only,
            # not the extra constellation points we appended for registration
            associations = associate_observations_to_landmarks(
                cone_obs,
                target_points,
                result["rotation"], result["translation"],
                max_distance=self._icp_max_association_distance,
                target_metadata=target_metadata,
            )
            associations_by_hypothesis.append(
                {"index": index, "associations": associations}
            )
            if np.isfinite(rmse):
                score = fitness * math.exp(-rmse / max(float(self._sigma), 1e-6))
                weight = max(score, 1e-6)
                refined.append(
                    self._hypothesis_from_transform(
                        result["rotation"],
                        result["translation"],
                        weight,
                    )
                )
            else:
                refined.append(hypothesis)
                weight = float(hypothesis.weight)

            summaries.append(
                {
                    "index": index,
                    "R": result["rotation"].tolist(),
                    "T": result["translation"].tolist(),
                    "rmse": rmse if np.isfinite(rmse) else None,
                    "fitness": fitness,
                    "iterations": int(result["iterations"]),
                    "matches": int(result["matches"]),
                    "target_points": int(len(target_points)),
                    "constellation_points": int(
                        sum(
                            1
                            for item in target_metadata
                            if item.get("kind") != "map_landmark"
                        )
                    ),
                    "associated_observations": int(
                        sum(
                            1
                            for association in associations
                            if association["landmark_id"] is not None
                        )
                    ),
                    "converged": bool(result["converged"]),
                    "weight": weight,
                }
            )

        self._hypotheses, pf_state, pf_diagnostics = particle_filter_correction(
            refined,
            obs_sigma=self._sigma,
        )
        pf_state.frame = odom_state.frame
        self._icp_summary = summaries
        pf_rotation, pf_translation = pose_matrix(
            pf_state.car_x,
            pf_state.car_y,
            pf_state.heading,
        )
        self._merge_landmarks(transform_points(cone_obs, pf_rotation, pf_translation))
        self._record_icp_summary(odom_state.frame, summaries)
        write_data_associations(odom_state.frame, associations_by_hypothesis)
        write_pf_state(odom_state.frame, pf_state, pf_diagnostics)
        write_hypotheses(odom_state.frame, self._hypotheses)
        write_state(pf_state)
        self._publish_pose(pf_state, stamp)
        self._publish_proxy_state(pf_state, stamp, pf_diagnostics)
        self.get_logger().info(
            f"[ICP/PF] Frame {odom_state.frame} | "
            f"best=H{pf_diagnostics['best_index'] + 1} | "
            f"neff={pf_diagnostics['effective_particle_count']:.2f} | "
            f"resampled={pf_diagnostics['resampled']} | "
            f"map_landmarks={len(self._landmark_pos)}"
        )

    def _publish_pose(self, state: VehicleState, stamp):
        pose = PoseStamped()
        pose.header.stamp = stamp
        pose.header.frame_id = "map"
        pose.pose.position.x = float(state.car_x)
        pose.pose.position.y = float(state.car_y)
        pose.pose.position.z = 0.0
        pose.pose.orientation.z = math.sin(state.heading * 0.5)
        pose.pose.orientation.w = math.cos(state.heading * 0.5)
        self._pose_pub.publish(pose)

    def _diagnostics_cb(self):
        cone_like_topics = [
            f"{name}:{types}"
            for name, types in self.get_topic_names_and_types()
            if "cone" in name.lower()
        ]
        cone_publishers_info = [
            f"type={info.topic_type}, qos={info.qos_profile}"
            for info in self.get_publishers_info_by_topic(self._cones_topic)
        ]
        self.get_logger().info(
            "Diagnostics: "
            f"odom_topic={self._odom_topic}, "
            f"odom_publishers={self.count_publishers(self._odom_topic)}, "
            f"cones_topic={self._cones_topic}, "
            f"cone_publishers={self.count_publishers(self._cones_topic)}, "
            f"cone_msgs={self._cone_msg_count}, "
            f"empty_cone_msgs={self._empty_cone_msg_count}, "
            f"frame={self._frame}, "
            f"cone_like_topics={cone_like_topics}, "
            f"cone_publishers_info={cone_publishers_info}"
        )

    def print_icp_summary(self):
        print("\n========== Final ICP Hypothesis Summary ==========", flush=True)
        if not self._icp_summary:
            print("No ICP registrations were completed.", flush=True)
            print("==================================================\n", flush=True)
            return

        print(
            f"Frame: {self._prev_odom.frame if self._prev_odom else 'unknown'} | "
            f"Landmarks: {len(self._landmark_pos)}",
            flush=True,
        )
        for item in sorted(self._icp_summary, key=lambda entry: entry["index"]):
            rmse = item["rmse"]
            rmse_text = "n/a" if rmse is None else f"{rmse:.6f}"
            rotation = np.asarray(item["R"], dtype=float)
            translation = np.asarray(item["T"], dtype=float)
            print(
                f"\nHypothesis {item['index'] + 1} | "
                f"converged={item['converged']} | "
                f"iterations={item['iterations']} | "
                f"matches={item['matches']} | "
                f"rmse={rmse_text} | fitness={item['fitness']:.3f}",
                flush=True,
            )
            print("R =", flush=True)
            print(np.array2string(rotation, precision=6, suppress_small=True), flush=True)
            print("T =", flush=True)
            print(np.array2string(translation, precision=6, suppress_small=True), flush=True)
        print("==================================================\n", flush=True)

def main(args=None):
    rclpy.init(args=args)
    node = SlamNode()   # Or BridgeNode, depending on what you named your class
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.print_icp_summary()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()