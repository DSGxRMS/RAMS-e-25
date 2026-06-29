from dataclasses import dataclass
import math
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
import sensor_msgs_py.point_cloud2 as pc2  # Used for pc2.read_points
from hypothesis.slam_core import (
    Hypothesis,
    VehicleState,
    _odom_delta,
    append_replacement_log,
    init_particles,
    propagate,
    stabilize_hypotheses,
    wrap_angle,
    write_hypotheses,
    write_raw_cones,
    write_state,
    SLAM_N_PARTICLES
)

def _quat_to_yaw(q) -> float:
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


class SlamNode(Node):

    def __init__(self):
        super().__init__("hypothesis_node")

        # ── parameters (override in launch file or via ros2 param set) ────────
        self.declare_parameter("n_particles",     SLAM_N_PARTICLES)
        # self.declare_parameter("prune_radius",    1.5)
        self.declare_parameter("obs_sigma",       0.35)
        self.declare_parameter("linear_noise",    0.04)
        self.declare_parameter("angular_noise",   0.018)
        self.declare_parameter("recovery_radius", 2.5)
        self.declare_parameter("recovery_heading", 0.8)
        self.declare_parameter("publish_particles", True)
        self.declare_parameter("odom_topic", "/ground_truth/odom")
        self.declare_parameter("cones_topic", "/perception/cones")

        self._n          = self.get_parameter("n_particles").value
        # self._prune_r    = self.get_parameter("prune_radius").value
        self._sigma      = self.get_parameter("obs_sigma").value
        self._lin_noise  = self.get_parameter("linear_noise").value
        self._ang_noise  = self.get_parameter("angular_noise").value
        self._recovery_radius = self.get_parameter("recovery_radius").value
        self._recovery_heading = self.get_parameter("recovery_heading").value
        self._pub_parts  = self.get_parameter("publish_particles").value
        self._odom_topic = self.get_parameter("odom_topic").value
        self._cones_topic = self.get_parameter("cones_topic").value

        # ── internal state ────────────────────────────────────────────────────
        self._hypotheses  = None
        self._prev_odom   = None
        self._pending_obs = None          # latest cone array waiting for odom
        self._frame       = 0
        self._logged_first_cones = False
        self._cone_msg_count = 0
        self._empty_cone_msg_count = 0

        # ── online map state ──────────────────────────────────────────────────
        # Initialize an empty map structure. No ground-truth track.csv is used.
        self._landmark_pos = np.empty((0, 2), dtype=float)
        self._global_poly = np.empty((0, 2), dtype=float)
        self._global_poly_tree = None
        

        # ── QoS ───────────────────────────────────────────────────────────────
        best_effort_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # ── subscribers ───────────────────────────────────────────────────────
        self._odom_sub = self.create_subscription(
            Odometry,
            self._odom_topic,
            self._odom_cb,
            10,
        )
        self._cones_sub = self.create_subscription(
            PointCloud2,
            self._cones_topic,
            self._cones_cb,
            best_effort_qos,
        )
        self.create_timer(2.0, self._diagnostics_cb)

        # ── publishers ────────────────────────────────────────────────────────
        self._pose_pub = self.create_publisher(PoseStamped, "/slam/pose", 10)
        if self._pub_parts:
            self._part_pub = self.create_publisher(PointCloud2, "/slam/particles", 10)

        self.get_logger().info(
            f"SlamNode ready — {self._n} particles, "
            # f"σ={self._sigma}m, prune_r={self._prune_r}m"
        )
    def _odom_cb(self, msg: Odometry):
        self._frame += 1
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
            write_hypotheses(curr.frame, self._hypotheses)
            write_state(curr)
            self._publish_pose(curr, msg.header.stamp)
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
        self._hypotheses, recovered, replacement_events = stabilize_hypotheses(
            self._hypotheses,
            curr,
            recovery_radius=self._recovery_radius,
            recovery_heading=self._recovery_heading,
        )
        if recovered:
            details = []
            for event in replacement_events:
                source = (
                    "odometry"
                    if event["source_index"] is None
                    else f"H{event['source_index'] + 1}"
                )
                details.append(
                    f"H{event['index'] + 1}<-{source} "
                    f"(distance={event['distance']:.2f}m, "
                    f"heading={math.degrees(event['heading']):.1f}deg)"
                )
            self.get_logger().warn(
                f"Replaced {recovered} unusable hypotheses: "
                f"{'; '.join(details)}; particle count remains "
                f"{len(self._hypotheses)}"
            )
            try:
                append_replacement_log(
                    curr.frame,
                    replacement_events,
                    len(self._hypotheses),
                )
            except OSError as error:
                self.get_logger().error(
                    f"Failed to write hypothesis replacement log: {error}"
                )
        # self._hypotheses = prune(self._hypotheses, curr, max_radius=self._p  _r)
        self._prev_odom  = curr
        write_hypotheses(curr.frame, self._hypotheses)
        write_state(curr)
        self._publish_pose(curr, msg.header.stamp)

        # If a cone observation is already waiting, fuse it now
        if self._pending_obs is not None:
            self._fuse_and_publish(self._pending_obs, msg.header.stamp)
            self._pending_obs = None

    def _cones_cb(self, msg: PointCloud2):
        self._cone_msg_count += 1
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
            self._empty_cone_msg_count += 1
            self.get_logger().warn(
                "Received empty cone PointCloud2",
                throttle_duration_sec=2.0,
            )
            return

        # Store as pending — fuse on the next odom tick so motion always precedes
        # observation (standard predict → update order)
        write_raw_cones(self._prev_odom.frame, cone_obs)
        if not self._logged_first_cones:
            self.get_logger().info(
                f"Received first cone cloud with {len(cone_obs)} points"
            )
            self._logged_first_cones = True
        self._pending_obs = cone_obs

    def _fuse_and_publish(self, cone_obs: np.ndarray, stamp):
        if self._prev_odom is None:
            return
        write_raw_cones(self._prev_odom.frame, cone_obs)
        self.get_logger().debug(
            f"Published {len(cone_obs)} cones for frame {self._prev_odom.frame}"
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

def main(args=None):
    rclpy.init(args=args)
    node = SlamNode()   # Or BridgeNode, depending on what you named your class
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
