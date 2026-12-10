"""hypothesis_node.py: SGMH-SLAM slow loop (ROS 2 wrapper around sgmh_core.SgmhLocaliser).

  /slam/odom (ESEKF state, Odometry) ──► prior history (pose + covariance at any recent stamp)
  /perception/cones_fused (PointCloud2 x,y,z,class_id) ──► SgmhLocaliser.process()
        ──► /slam/pose_measurement (PoseWithCovarianceStamped, stamped at the cone time) ──► esekf_node
  /esekf/update_status (String JSON, every measurement) ──► accepted / rejected bookkeeping
  /esekf/update_result (posterior at the cone stamp, accepted only) ──► landmark map update
  timer ──► /slam/map_cones (eufs_msgs/ConeArrayWithCovariance, confirmed landmarks in the map frame)

No registration (ICP) anywhere: hypotheses are ranked at their fixed pose (decision D1).
"""
from __future__ import annotations

import bisect
import json
import math

import numpy as np
import rclpy
import sensor_msgs_py.point_cloud2 as pc2
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String

from sgmh_slam.esekf_core import cov3_to_ros6, ros6_to_cov3
from sgmh_slam.mapping import transform, wrap_angle
from sgmh_slam.sgmh_core import DEFAULTS, SgmhLocaliser

try:                                     # map output for path planning (EUFS message set)
    from eufs_msgs.msg import ConeArrayWithCovariance, ConeWithCovariance
except ImportError:                      # pragma: no cover - only without eufs_msgs installed
    ConeArrayWithCovariance = ConeWithCovariance = None


def _stamp_sec(stamp) -> float:
    return float(stamp.sec) + 1e-9 * float(stamp.nanosec)


def _stamp_key(stamp) -> tuple:
    return int(stamp.sec), int(stamp.nanosec)


def _yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class SlamNode(Node):
    def __init__(self):
        super().__init__("hypothesis_node")
        p = self.declare_parameter
        # ---- wiring
        p("cones_topic", "/perception/cones_fused")
        p("cones_colour_field", "class_id")     # PointCloud2 field carrying the cone class ("" = colourless input)
        p("cones_frame_id", "velodyne")         # expected sensor frame of the cone cloud
        p("allow_empty_cones_frame_id", True)
        p("sensor_to_body_x", 0.0)              # sensor origin in the body frame
        p("sensor_to_body_y", 0.0)
        p("sensor_to_body_yaw", 0.0)
        p("map_frame_id", "map")
        p("prediction_topic", "/slam/odom")     # ESEKF state (prior)
        p("max_prediction_skew", 0.10)          # drop cones newer than the newest ESEKF state by more than this [s]
        p("min_cycle_period", 0.2)              # slow-loop rate cap on cone stamps [s]
        p("measurement_topic", "/slam/pose_measurement")
        p("update_result_topic", "/esekf/update_result")
        p("update_status_topic", "/esekf/update_status")
        p("map_cones_topic", "/slam/map_cones")
        p("map_publish_period", 0.5)
        # perception class ids -> map message fields (perception: 0 yellow, 1 blue, 2 orange, 3 large orange)
        p("class_yellow", 0)
        p("class_blue", 1)
        p("class_orange", 2)
        p("class_big_orange", 3)
        # ---- algorithm (sgmh_core.DEFAULTS)
        for k, v in DEFAULTS.items():
            p(k, v)

        g = self._g
        self.core = SgmhLocaliser({k: g(k) for k in DEFAULTS})
        self._hist_t, self._hist = [], []
        self._last_frame_t = None
        self._awaiting = {}
        self._counters = {"cone_msgs": 0, "frames": 0, "no_pose": 0, "measurements": 0}
        self._warned_empty_frame = False

        qos = QoSProfile(depth=5, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Odometry, g("prediction_topic"), self._prior_cb, 50)
        self.create_subscription(PointCloud2, g("cones_topic"), self._cones_cb, qos)
        self.create_subscription(PoseWithCovarianceStamped, g("update_result_topic"), self._update_result_cb, 10)
        self.create_subscription(String, g("update_status_topic"), self._update_status_cb, 10)
        self._meas_pub = self.create_publisher(PoseWithCovarianceStamped, g("measurement_topic"), 10)
        self._map_pub = (self.create_publisher(ConeArrayWithCovariance, g("map_cones_topic"), 5)
                         if ConeArrayWithCovariance is not None else None)
        if self._map_pub is None:
            self.get_logger().warn("eufs_msgs not available: /slam/map_cones will not be published")
        self.create_timer(float(g("map_publish_period")), self._publish_map)
        self.get_logger().info(f"SGMH slow loop ready ({g('scoring_backend')} scoring, no registration)")

    # convenience for tests / tooling
    @property
    def _map(self):
        return self.core.map

    @property
    def _mgr(self):
        return self.core.mgr

    def _g(self, name):
        return self.get_parameter(name).value

    # ------------------------------------------------------------------ prior history
    def _prior_cb(self, msg: Odometry):
        t = _stamp_sec(msg.header.stamp)
        if self._hist_t and t < self._hist_t[-1] - 1.0:          # sim-time reset
            self._hist_t.clear(); self._hist.clear()
        if self._hist_t and t <= self._hist_t[-1]:
            return
        pose = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y, _yaw(msg.pose.pose.orientation)])
        self._hist_t.append(t)
        self._hist.append((pose, ros6_to_cov3(msg.pose.covariance)))
        while self._hist_t and self._hist_t[-1] - self._hist_t[0] > 10.0:
            self._hist_t.pop(0); self._hist.pop(0)

    def _pose_at(self, t: float):
        if not self._hist_t or t < self._hist_t[0]:
            return None
        if t >= self._hist_t[-1]:
            if t - self._hist_t[-1] > float(self._g("max_prediction_skew")):
                return None
            return self._hist[-1][0].copy(), self._hist[-1][1].copy()
        j = bisect.bisect_right(self._hist_t, t)
        (pa, Pa), (pb, Pb) = self._hist[j - 1], self._hist[j]
        a = (t - self._hist_t[j - 1]) / max(self._hist_t[j] - self._hist_t[j - 1], 1e-12)
        pose = np.array([(1 - a) * pa[0] + a * pb[0], (1 - a) * pa[1] + a * pb[1],
                         wrap_angle(pa[2] + a * wrap_angle(pb[2] - pa[2]))])
        return pose, (1 - a) * Pa + a * Pb

    # ------------------------------------------------------------------ cones -> measurement
    def _cones_cb(self, msg: PointCloud2):
        self._counters["cone_msgs"] += 1
        frame = str(msg.header.frame_id).strip()
        if frame and frame != self._g("cones_frame_id"):
            self.get_logger().warn(f"[sync] rejected cones in frame '{frame}', expected '{self._g('cones_frame_id')}'")
            return
        if not frame and not self._g("allow_empty_cones_frame_id"):
            return
        t = _stamp_sec(msg.header.stamp)
        if self._last_frame_t is not None and t >= self._last_frame_t - 1.0:
            # 1 ms tolerance: stamp rounding otherwise drops ~20 % of frames at the rate cap (audit S12)
            if t - self._last_frame_t < float(self._g("min_cycle_period")) - 1e-3:
                return
        cfield = str(self._g("cones_colour_field") or "")
        try:
            names = {f.name for f in msg.fields}
            fields = ("x", "y", cfield) if cfield and cfield in names else ("x", "y")
            pts = list(pc2.read_points(msg, field_names=fields, skip_nans=True))
            obs = np.array([[float(q[0]), float(q[1])] for q in pts], dtype=float).reshape(-1, 2)
            colours = (np.array([int(q[2]) for q in pts], dtype=np.int64) if len(fields) == 3
                       else np.full(len(obs), -1, dtype=np.int64))
        except Exception as exc:                                  # noqa: BLE001
            self.get_logger().warn(f"cone decode failed: {exc}")
            return
        if len(obs) == 0:
            return
        s2b = np.array([float(self._g("sensor_to_body_x")), float(self._g("sensor_to_body_y")),
                        float(self._g("sensor_to_body_yaw"))])
        if np.any(s2b != 0.0):
            obs = transform(obs, s2b)
        found = self._pose_at(t)
        if found is None:
            self._counters["no_pose"] += 1
            return
        prior, P3 = found
        self._last_frame_t = t
        self._counters["frames"] += 1
        res = self.core.process(t, obs, colours, prior, P3)
        if res.z is None:
            return
        res.ctx["stamp"] = msg.header.stamp
        self._awaiting[_stamp_key(msg.header.stamp)] = res.ctx
        self._publish_measurement(msg.header.stamp, res.z, res.R)
        self._counters["measurements"] += 1
        while len(self._awaiting) > int(self._g("max_awaiting")):      # never confirmed: treat as rejected
            self.core.on_rejected(self._awaiting.pop(next(iter(self._awaiting))))

    def _publish_measurement(self, stamp, z, R):
        m = PoseWithCovarianceStamped()
        m.header.stamp = stamp
        m.header.frame_id = self._g("map_frame_id")
        m.pose.pose.position.x, m.pose.pose.position.y = float(z[0]), float(z[1])
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(0.5 * z[2]), math.cos(0.5 * z[2])
        m.pose.covariance = cov3_to_ros6(R)
        self._meas_pub.publish(m)

    # ------------------------------------------------------------------ ESEKF verdicts
    def _update_status_cb(self, msg: String):
        try:
            d = json.loads(msg.data)
            key = (int(d["sec"]), int(d["nanosec"]))
        except (ValueError, KeyError, TypeError):
            return
        if d.get("accepted"):
            if key in self._awaiting:
                self._awaiting[key]["soft"] = d.get("reason") == "soft_accepted"
            return                                    # map update happens when the posterior arrives
        ctx = self._awaiting.pop(key, None)
        if ctx is not None:
            self.core.on_rejected(ctx)

    def _update_result_cb(self, msg: PoseWithCovarianceStamped):
        ctx = self._awaiting.pop(_stamp_key(msg.header.stamp), None)
        if ctx is None:
            return
        if msg.header.frame_id != self._g("map_frame_id"):
            self.core.on_rejected(ctx)
            return
        pose = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y, _yaw(msg.pose.pose.orientation)])
        P = np.asarray(msg.pose.covariance, float).reshape(6, 6)[np.ix_([0, 1, 5], [0, 1, 5])]
        self.core.on_posterior(ctx, pose, P, soft=bool(ctx.get("soft", False)))

    # ------------------------------------------------------------------ map output
    def _publish_map(self):
        if self._map_pub is None:
            return
        xy, colours, cov = self.core.confirmed_landmarks()
        msg = ConeArrayWithCovariance()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self._g("map_frame_id")
        fields = {int(self._g("class_yellow")): msg.yellow_cones, int(self._g("class_blue")): msg.blue_cones,
                  int(self._g("class_orange")): msg.orange_cones, int(self._g("class_big_orange")): msg.big_orange_cones}
        for (x, y), c, P in zip(xy, colours, cov):
            cone = ConeWithCovariance()
            cone.point.x, cone.point.y, cone.point.z = float(x), float(y), 0.0
            cone.covariance = [float(P[0, 0]), float(P[0, 1]), float(P[1, 0]), float(P[1, 1])]
            fields.get(int(c), msg.unknown_color_cones).append(cone)
        self._map_pub.publish(msg)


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
