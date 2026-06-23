#!/usr/bin/env python3
"""
slam_ros_node.py  —  ROS2 wrapper for multi-hypothesis SLAM
─────────────────────────────────────────────────────────────
Subscribes:
  /ground_truth/odom      nav_msgs/Odometry   — wheel odometry
  /perception/cones       sensor_msgs/PointCloud2  — cone centroids (car frame)

Publishes:
  /slam/pose              geometry_msgs/PoseStamped  — best-estimate pose
  /slam/particles         sensor_msgs/PointCloud2    — particle cloud (debug)

Writes:
  runtime/slam_state.json  — read by sampler_worker + connector_worker
"""

import math
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2, PointField
from geometry_msgs.msg import PoseStamped
import sensor_msgs_py.point_cloud2 as pc2
from std_msgs.msg import Header

# --- UPDATE IN: imports ---
# --- UPDATE IN: slam_ros_node.py (Imports) ---

from recorder.slam_core import (
    VehicleState,
    best_hypothesis,
    init_particles,
    propagate,
    prune,
    systematic_resample,
    weigh,
    weighted_mean_pose,
    write_slam_state,
    load_landmark_map,
    read_json,
    SLAM_N_PARTICLES,
    ROUTES_PATH,
    SAMPLES_PATH,
    SIGNATURES_PATH,
    decode_signature,
    magnetic_field_samples,
    write_cone_obs
)

from typing import Optional
from scipy.spatial import cKDTree

def _quat_to_yaw(q) -> float:
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )



def _yaw_to_quat(yaw: float):
    """Return (x, y, z, w) quaternion from a yaw angle."""
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)

def read_routes() -> Optional[np.ndarray]:
    """
    Read decoded local-frame path points from routes.json.
    Returns (N, 2) array of all path points concatenated, or None.
    """
    data = read_json(ROUTES_PATH, None)
    if data is None or not data.get("routes"):
        return None
    points = []
    for route in data["routes"]:
        points.extend(route["path"])
    if not points:
        return None
    return np.array(points, dtype=float)

def _odom_delta(prev: VehicleState, curr: VehicleState):
    dtheta = (curr.heading - prev.heading + math.pi) % (2 * math.pi) - math.pi
    world_dx = curr.car_x - prev.car_x
    world_dy = curr.car_y - prev.car_y
    c = math.cos(-prev.heading)
    s = math.sin(-prev.heading)
    return c * world_dx - s * world_dy, s * world_dx + c * world_dy, dtheta


def _particles_to_pointcloud(hypotheses, frame_id: str, stamp) -> PointCloud2:
    """Pack particle poses as an xyz PointCloud2 for RViz visualisation."""
    points = [[h.x, h.y, 0.0] for h in hypotheses]
    header = Header()
    header.frame_id = frame_id
    header.stamp    = stamp
    return pc2.create_cloud_xyz32(header, points)

def _load_samples():
    try:
        with np.load(SAMPLES_PATH, allow_pickle=False) as data:
            return {key: data[key].copy() for key in data.files}
    except (FileNotFoundError, OSError, ValueError):
        return None

def _associate_cones_to_landmarks(cone_obs: np.ndarray, pose, landmark_map: dict, max_dist: float = 2.0):
    landmarks = [lm for lm in landmark_map.get("landmarks", []) if lm.get("observations", 0) >= 3]
    if not landmarks:
        return None

    lm_pos = np.array([[lm["x"], lm["y"]] for lm in landmarks], dtype=float)
    lm_ids = np.array([lm["id"] for lm in landmarks], dtype=float)

    cos_h, sin_h = np.cos(pose.theta), np.sin(pose.theta)
    R = np.array([[cos_h, -sin_h], [sin_h, cos_h]])
    world_cones = (R @ cone_obs.T).T + np.array([pose.x, pose.y])

    tree = cKDTree(lm_pos)
    dists, idxs = tree.query(world_cones, k=1)
    print(f"[assoc] cone_obs={len(cone_obs)} min_dist={dists.min():.2f} max_dist={dists.max():.2f} matched={np.sum(dists < max_dist)}", flush=True)
    matched = dists < max_dist
    if not np.any(matched):
        return None

    return np.column_stack([
        cone_obs[matched, 0],
        cone_obs[matched, 1],
        lm_ids[idxs[matched]],
    ])

class SlamNode(Node):

    def __init__(self):
        super().__init__("slam_node")

        # ── parameters (override in launch file or via ros2 param set) ────────
        self.declare_parameter("n_particles",     SLAM_N_PARTICLES)
        self.declare_parameter("prune_radius",    1.5)
        self.declare_parameter("obs_sigma",       0.35)
        self.declare_parameter("linear_noise",    0.04)
        self.declare_parameter("angular_noise",   0.018)
        self.declare_parameter("publish_particles", True)

        self._n          = self.get_parameter("n_particles").value
        self._prune_r    = self.get_parameter("prune_radius").value
        self._sigma      = self.get_parameter("obs_sigma").value
        self._lin_noise  = self.get_parameter("linear_noise").value
        self._ang_noise  = self.get_parameter("angular_noise").value
        self._pub_parts  = self.get_parameter("publish_particles").value

        # ── internal state ────────────────────────────────────────────────────
        self._hypotheses  = None
        self._prev_odom   = None
        self._pending_obs = None          # latest cone array waiting for odom
        self._frame       = 0

        # ── online map state ──────────────────────────────────────────────────
        # Initialize an empty map structure. No ground-truth track.csv is used.
        self._landmark_pos = np.empty((0, 2), dtype=float)
        self._global_poly = np.empty((0, 2), dtype=float)
        self._global_poly_tree = None
        
        # Initialize the Constellation Matcher engine

        self.create_timer(1.0, self._update_global_map)

        # ── QoS ───────────────────────────────────────────────────────────────
        best_effort_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # ── subscribers ───────────────────────────────────────────────────────
        self.create_subscription(
            Odometry,
            "/ground_truth/odom",
            self._odom_cb,
            10,
        )
        self.create_subscription(
            PointCloud2,
            "/perception/cones",
            self._cones_cb,
            best_effort_qos,
        )

        # ── publishers ────────────────────────────────────────────────────────
        self._pose_pub = self.create_publisher(PoseStamped, "/slam/pose", 10)
        if self._pub_parts:
            self._part_pub = self.create_publisher(PointCloud2, "/slam/particles", 10)

        self.get_logger().info(
            f"SlamNode ready — {self._n} particles, "
            f"σ={self._sigma}m, prune_r={self._prune_r}m"
        )

    # --- NEW METHOD: Add inside class SlamNode(Node) ---

    def _update_global_map(self):
        map_data = load_landmark_map()
        if not map_data:
            return

        landmarks = map_data.get("landmarks", [])
        valid_landmarks = [lm for lm in landmarks if lm.get("observations", 0) >= 3]

        if len(valid_landmarks) < 3:
            self._landmark_pos = np.empty((0, 2), dtype=float)
            self._global_poly_tree = None
            return

        self._landmark_pos = np.array([[lm["x"], lm["y"]] for lm in valid_landmarks], dtype=float)
        lm_lookup = {lm["id"]: np.array([lm["x"], lm["y"]], dtype=float) for lm in valid_landmarks}

        # decode every known signature into world-frame path points
        signatures = read_json(SIGNATURES_PATH, {"edges": {}}) or {"edges": {}}
        world_points = []
        for key, signature in signatures["edges"].items():
            try:
                a, b = (int(x) for x in key.split(":"))
            except ValueError:
                continue
            if a not in lm_lookup or b not in lm_lookup:
                continue
            path = decode_signature(signature, lm_lookup[a], lm_lookup[b])
            world_points.extend(path)

        if world_points:
            self._global_poly = np.array(world_points, dtype=float)
        else:
            # fallback: no signatures learned yet, use raw landmark positions
            self._global_poly = magnetic_field_samples(self._landmark_pos, seed=99)

        self._global_poly_tree = cKDTree(self._global_poly)


    # ── callbacks ─────────────────────────────────────────────────────────────

    def _odom_cb(self, msg: Odometry):
        yaw = _quat_to_yaw(msg.pose.pose.orientation)
        curr = VehicleState(
            frame=self._frame,
            car_x=msg.pose.pose.position.x,
            car_y=msg.pose.pose.position.y,
            heading=yaw,
        )

        # First message — initialise particles and wait for cones
        if self._hypotheses is None:
            self._hypotheses = init_particles(curr, n=self._n)
            self._prev_odom  = curr
            self.get_logger().info(
                f"Initialised {self._n} particles at "
                f"({curr.car_x:.2f}, {curr.car_y:.2f})"
            )
            return

        # ── motion update ─────────────────────────────────────────────────────
        delta = _odom_delta(self._prev_odom, curr)
        self._hypotheses = propagate(
            self._hypotheses, delta,
            linear_noise=self._lin_noise,
            angular_noise=self._ang_noise,
        )
        self._hypotheses = prune(self._hypotheses, curr, max_radius=self._prune_r)
        self._prev_odom  = curr

        # If a cone observation is already waiting, fuse it now
        if self._pending_obs is not None:
            self._fuse_and_publish(self._pending_obs, msg.header.stamp)
            self._pending_obs = None

    def _cones_cb(self, msg: PointCloud2):
        if self._hypotheses is None:
            self.get_logger().warn(
                "Cone frame received before first odometry — skipping",
                throttle_duration_sec=2.0,
            )
            return

        try:
            pts = pc2.read_points(msg, field_names=("x", "y"), skip_nans=True)
            cone_obs = np.array([[float(p[0]), float(p[1])] for p in pts], dtype=float)
        except Exception as e:
            self.get_logger().error(f"Failed to read cone PointCloud2: {e}")
            return

        if len(cone_obs) == 0:
            return

        # Store as pending — fuse on the next odom tick so motion always precedes
        # observation (standard predict → update order)
        self._pending_obs = cone_obs
    # ── core filter step ──────────────────────────────────────────────────────

# --- UPDATE IN: class SlamNode(Node) > def _fuse_and_publish(self, cone_obs, stamp): ---

    def _fuse_and_publish(self, cone_obs: np.ndarray, stamp):
        # ── Startup Phase Bypass ──
        if self._global_poly_tree is None or len(self._landmark_pos) < 3:
            # Blind odometry phase
            x, y, theta = weighted_mean_pose(self._hypotheses)
        else:
            # Generate the local RRT* stochastic constellation
            local_poly = read_routes()
            if local_poly is None:
                data = _load_samples()
                if data is None:
                    return
                local_poly = data["all_samples"]
            # Use the Particle Filter's natural weighting (Chamfer distance)
            # This completely prevents aliasing/teleporting because the particles 
            # are naturally constrained to the local area by odometry propagation!
            self._hypotheses = weigh(
                self._hypotheses,
                local_poly,
                self._global_poly,  # Pass the raw polygon array, weigh() builds the tree
                sigma=self._sigma,
            )
            self._hypotheses = systematic_resample(self._hypotheses, n=self._n)

            # Extract the smoothly refined pose
            x, y, theta = weighted_mean_pose(self._hypotheses)

        # Write slam_state.json for file-based background workers
        bh = best_hypothesis(self._hypotheses)
        self._frame += 1
        write_slam_state(self._frame, self._hypotheses)
        landmark_map = load_landmark_map() or {}
        associated = _associate_cones_to_landmarks(cone_obs, bh, landmark_map)
        if associated is not None:
            write_cone_obs(associated, self._frame)

        # 3. FEED THE MAPPER
        # Publish the smoothly corrected pose
        pose_msg = PoseStamped()
        pose_msg.header.stamp    = stamp
        pose_msg.header.frame_id = "map"
        pose_msg.pose.position.x = x
        pose_msg.pose.position.y = y
        pose_msg.pose.position.z = 0.0
        qx, qy, qz, qw = _yaw_to_quat(theta)
        pose_msg.pose.orientation.x = qx
        pose_msg.pose.orientation.y = qy
        pose_msg.pose.orientation.z = qz
        pose_msg.pose.orientation.w = qw
        self._pose_pub.publish(pose_msg)

        # ── publish particle cloud (debug) ────────────────────────────────────
        if self._pub_parts:
            self._part_pub.publish(
                _particles_to_pointcloud(self._hypotheses, "map", stamp)
            )

        try:
            self.get_logger().info(
                f"frame={self._frame:4d}  "
                f"best=({bh.x:.2f},{bh.y:.2f},{math.degrees(bh.theta):.1f}°)  "
                f"mean=({x:.2f},{y:.2f})  "
                f"alive={len(self._hypotheses)}",
                throttle_duration_sec=0.5,
            )
        except UnboundLocalError :
            print('bh not defined')


def main(args=None):
    rclpy.init(args=args)
    node = SlamNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()