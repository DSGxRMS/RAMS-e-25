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
    generate_stochastic_constellation,
    ConstellationMatcher,   # <--- ADDED: Import the SVD Matcher
    SLAM_N_PARTICLES,
)

from scipy.spatial import cKDTree


def _quat_to_yaw(q) -> float:
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


def _yaw_to_quat(yaw: float):
    """Return (x, y, z, w) quaternion from a yaw angle."""
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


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
        self.matcher = ConstellationMatcher(distance_tolerance=0.45, max_chamfer_error=1.2)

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
        """Builds the global map AND precomputes the global RRT* constellation."""
        map_data = load_landmark_map()
        if not map_data:
            return

        landmarks = map_data.get("landmarks", [])
        valid_landmarks = [lm for lm in landmarks if lm.get("observations", 0) >= 3]
        
        if len(valid_landmarks) >= 3:
            self._landmark_pos = np.array([[lm["x"], lm["y"]] for lm in valid_landmarks], dtype=float)
            
            # Generate the global RRT* constellation map
            self._global_poly = generate_stochastic_constellation(self._landmark_pos, seed=99)
            
            # Precompute the KDTree here to save massive CPU in the particle loop
            self._global_poly_tree = cKDTree(self._global_poly)
        else:
            self._landmark_pos = np.empty((0, 2), dtype=float)
            self._global_poly_tree = None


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

    def _fuse_and_publish(self, cone_obs: np.ndarray, stamp):
        # ── Startup Phase Bypass ──
        if self._global_poly_tree is None or len(self._landmark_pos) < 3:
            # Blind odometry phase: just extract current mean
            x, y, theta = weighted_mean_pose(self._hypotheses)
        else:
            # Generate the local RRT* stochastic constellation
            local_poly = generate_stochastic_constellation(cone_obs, seed=self._frame)
            
            # 1. CAPTURE THE CORRECTION (Constellation Matching)
            match_result = self.matcher.match(
                cone_obs, local_poly, 
                self._landmark_pos, self._global_poly
            )

            # 2. CORRECT THE ODOMETRY POSE
            if match_result is not None:
                # The matcher returns the absolute optimal global pose aligning the shapes
                opt_x, opt_y, opt_theta, err = match_result
                
                # Get the filter's current drifting estimation
                pf_x, pf_y, pf_theta = weighted_mean_pose(self._hypotheses)
                
                # Compute the drift delta
                delta_x = opt_x - pf_x
                delta_y = opt_y - pf_y
                delta_theta = (opt_theta - pf_theta + math.pi) % (2 * math.pi) - math.pi
                
                # Apply correction factor directly to ALL particles to cancel drift
                for h in self._hypotheses:
                    h.x += delta_x
                    h.y += delta_y
                    h.theta = (h.theta + delta_theta + math.pi) % (2 * math.pi) - math.pi
                    
                self.get_logger().info(
                    f"Constellation Lock! Drift Corrected: dx={delta_x:.2f}, dy={delta_y:.2f}", 
                    throttle_duration_sec=1.0
                )
            else:
                # Fallback: If no exact shape match, use standard particle weighing (Chamfer)
                self._hypotheses = weigh(
                    self._hypotheses,
                    local_poly,
                    self._global_poly_tree,
                    sigma=self._sigma,
                )
                self._hypotheses = systematic_resample(self._hypotheses, n=self._n)

            # Extract the freshly corrected pose
            bh = best_hypothesis(self._hypotheses)   
            x, y, theta = weighted_mean_pose(self._hypotheses)

        # Write slam_state.json for file-based background workers
        self._frame += 1
        write_slam_state(self._frame, self._hypotheses)

        # 3. FEED THE MAPPER
        # Publishing this corrected (x, y, theta) pose triggers the landmark_mapper_node 
        # to project the next LiDAR frame perfectly aligned with the existing map graph!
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
        
            # Extract the freshly corrected pose


        self.get_logger().info(
            f"frame={self._frame:4d}  "
            f"best=({bh.x:.2f},{bh.y:.2f},{math.degrees(bh.theta):.1f}°)  "
            f"mean=({x:.2f},{y:.2f})  "
            f"alive={len(self._hypotheses)}",
            throttle_duration_sec=0.5,
        )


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