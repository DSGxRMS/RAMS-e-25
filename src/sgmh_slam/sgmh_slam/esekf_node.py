"""
esekf_node.py - high-rate state estimator, asynchronous corrections.

  motion input (motion_source) ─────────────► AsyncEsekf.predict()      [callback, ~tens of us]
     imu_wheels : gyro z from sensor_msgs/Imu + speed from eufs_msgs/WheelSpeedsStamped (rear wheels)
     odom_twist : speed and yaw rate from the twist of an Odometry topic
     gt_pose_sim: ground-truth pose differenced + synthetic noise (simulation testing only)
                                              └► publish latest()        [lock-free snapshot]
  /slam/pose_measurement (slow, delayed) ───► AsyncEsekf.submit_measurement()   [O(1), just enqueues]
                                              correction worker thread: apply at stamp, replay, O(1) swap
                                              └► on_result → /esekf/update_status (verdict, EVERY measurement)
                                                           → /esekf/update_result (fused pose AT the stamp, accepted only)

Same topics and parameters as before. New parameters:
  max_pending_measurements   bounded queue; oldest is dropped (and counted) on overflow
  handover_max_steps         nodes replayed under the lock at the final swap (K)
  handover_max_iters         unlocked catch-up rounds before a forced handover
  update_status_topic        per-measurement verdict consumed by the SLAM node's recovery logic

Nothing in the odom callback ever waits for a correction. The 6x6 covariance and twist come from the same
immutable Snapshot as the pose, so pose/covariance/twist of one message are always mutually consistent.
Only motion_source=gt_pose_sim touches ground truth (to synthesise readings and for the evaluation log).
"""
from __future__ import annotations

import json
import math
import time
from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu
from std_msgs.msg import String

try:
    from eufs_msgs.msg import WheelSpeedsStamped
except ImportError:                      # pragma: no cover - only without eufs_msgs installed
    WheelSpeedsStamped = None

from sgmh_slam.async_esekf import AsyncEsekf, CorrectionResult, _pct
from sgmh_slam.esekf_core import (
    EsekfConfig, NoisyOdometrySim, cov3_to_ros6, propagate_nominal, ros6_to_cov3, wrap_angle,
)


def _stamp_sec(stamp) -> float:
    return float(stamp.sec) + 1e-9 * float(stamp.nanosec)


def _yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class EsekfNode(Node):
    def __init__(self):
        super().__init__("esekf_node")
        p = self.declare_parameter
        p("motion_source", "imu_wheels")      # imu_wheels | odom_twist | gt_pose_sim
        p("imu_topic", "/imu/data")
        p("wheel_speeds_topic", "/ros_can/wheel_speeds")
        p("wheel_radius", 0.26)               # [m]; wheel speeds are in rpm
        p("twist_odom_topic", "/odom")        # any nav_msgs/Odometry whose twist is body-frame speed + yaw rate
        p("odom_topic", "/ground_truth/odom")  # gt_pose_sim only
        p("init_x", 0.0)                      # start pose in the map frame (imu_wheels / odom_twist)
        p("init_y", 0.0)
        p("init_yaw", 0.0)
        p("measurement_topic", "/slam/pose_measurement")
        p("measurement_frame_id", "map")
        p("esekf_topic", "/slam/odom")        # what path planning and controls read
        p("pose_topic", "/slam/pose")
        p("update_result_topic", "/esekf/update_result")
        p("update_status_topic", "/esekf/update_status")
        p("frame_id", "map")
        p("child_frame_id", "base_link")
        p("sim_noise_enabled", True)
        p("sim_v_sigma", 0.03)
        p("sim_omega_sigma", 0.005)
        p("sim_v_scale_error", 0.005)
        p("sim_gyro_bias", 0.003)
        p("sim_bias_walk", 0.0005)
        p("sim_seed", 1)
        p("sigma_v", 0.05)                   # Q tuned on one simulated track, held-out consistent (audit F3)
        p("sigma_omega", 0.01)
        p("sigma_lat", 0.10)
        p("sigma_bias_walk", 0.001)
        p("sigma_scale_walk", 0.001)
        p("gate_chi2", 11.345)
        p("recover_after_rejects", 4)
        p("history_seconds", 10.0)
        p("max_pending_measurements", 8)
        p("handover_max_steps", 4)
        p("handover_max_iters", 25)
        p("forced_policy", "shift")          # never re-integrate the backlog while predict() is blocked (audit F2)
        p("log_period", 2.0)

        g = lambda n: self.get_parameter(n).value
        self._frame_id, self._child = g("frame_id"), g("child_frame_id")
        self._measurement_frame = g("measurement_frame_id")
        self._filter = AsyncEsekf(
            EsekfConfig(
                sigma_v=g("sigma_v"), sigma_omega=g("sigma_omega"), sigma_lat=g("sigma_lat"),
                sigma_bias_walk=g("sigma_bias_walk"), sigma_scale_walk=g("sigma_scale_walk"),
                gate_chi2=g("gate_chi2"), recover_after_rejects=int(g("recover_after_rejects")),
                history_seconds=g("history_seconds")),
            max_pending=int(g("max_pending_measurements")),
            handover_max_steps=int(g("handover_max_steps")),
            handover_max_iters=int(g("handover_max_iters")),
            forced_policy=str(g("forced_policy")))
        self._sensor = NoisyOdometrySim(
            sigma_v=g("sim_v_sigma"), sigma_omega=g("sim_omega_sigma"),
            v_scale_error=g("sim_v_scale_error"), gyro_bias=g("sim_gyro_bias"),
            bias_walk=g("sim_bias_walk"), seed=int(g("sim_seed")), enabled=g("sim_noise_enabled"))

        self._prev_gt = None
        self._prev_t = None
        self._dr = None                          # uncorrected dead-reckoning (evaluation baseline only)
        self._err = deque(maxlen=2000)           # (esekf_err, dr_err, yaw_err)   [was an unbounded list]
        self._pub_wall = deque(maxlen=4000)      # wall time of each publish -> rate / jitter / max gap
        self._last_pub_wall = None

        self._odom_pub = self.create_publisher(Odometry, g("esekf_topic"), 50)
        self._pose_pub = self.create_publisher(PoseStamped, g("pose_topic"), 50)
        self._result_pub = self.create_publisher(PoseWithCovarianceStamped, g("update_result_topic"), 10)
        self._status_pub = self.create_publisher(String, g("update_status_topic"), 10)
        self._source = str(g("motion_source"))
        self._wheel_v = None
        self._last_t = None
        if self._source == "gt_pose_sim":
            self.create_subscription(Odometry, g("odom_topic"), self._odom_cb, 50)
        elif self._source == "odom_twist":
            self.create_subscription(Odometry, g("twist_odom_topic"), self._twist_cb, 50)
        elif self._source == "imu_wheels":
            if WheelSpeedsStamped is None:
                raise RuntimeError("motion_source=imu_wheels needs eufs_msgs (WheelSpeedsStamped)")
            self.create_subscription(Imu, g("imu_topic"), self._imu_cb, 200)
            self.create_subscription(WheelSpeedsStamped, g("wheel_speeds_topic"), self._wheels_cb, 50)
        else:
            raise ValueError(f"unknown motion_source {self._source!r}")
        self.create_subscription(PoseWithCovarianceStamped, g("measurement_topic"), self._meas_cb, 10)
        self.create_timer(float(g("log_period")), self._log_cb)

        self._filter.on_result = self._on_result      # runs on the worker thread
        self._filter.start()
        self.get_logger().info("EsekfNode ready (async: predict never waits for corrections)")

    # ----------------------------------------------------------------- predict (fast path)
    def _init_pose(self, t):
        g = lambda n: self.get_parameter(n).value
        pose = np.array([float(g("init_x")), float(g("init_y")), float(g("init_yaw"))])
        self._filter.initialize(t, pose)
        self._last_t = t
        self.get_logger().info(f"Initialised at x={pose[0]:.2f} y={pose[1]:.2f} yaw={pose[2]:.2f} ({self._source})")

    def _predict(self, stamp, v, w):
        t = _stamp_sec(stamp)
        if self._last_t is None or t < self._last_t - 1.0:          # first message or sim-time reset
            self._init_pose(t)
            self._publish(stamp)
            return
        if t - self._last_t <= 1e-4:
            return
        if self._filter.predict(t, float(v), float(w)):
            self._last_t = t
            self._publish(stamp)

    def _wheels_cb(self, msg):
        s = msg.speeds                                             # rpm
        rpm = 0.5 * (float(s.lb_speed) + float(s.rb_speed))
        self._wheel_v = rpm * 2.0 * math.pi * float(self.get_parameter("wheel_radius").value) / 60.0

    def _imu_cb(self, msg: Imu):
        if self._wheel_v is None:
            return                                                 # no speed yet
        self._predict(msg.header.stamp, self._wheel_v, msg.angular_velocity.z)

    def _twist_cb(self, msg: Odometry):
        self._predict(msg.header.stamp, msg.twist.twist.linear.x, msg.twist.twist.angular.z)

    def _odom_cb(self, msg: Odometry):
        t = _stamp_sec(msg.header.stamp)
        gt = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y, _yaw(msg.pose.pose.orientation)])

        if self._prev_gt is None or t < self._prev_t - 1.0:        # first message or sim-time reset
            self._filter.initialize(t, gt)                         # also invalidates in-flight corrections
            self._dr = np.array([gt[0], gt[1], gt[2], 0.0, 0.0])
            self._prev_gt, self._prev_t = gt, t
            self._publish(msg.header.stamp)
            self.get_logger().info(f"Initialised at x={gt[0]:.2f} y={gt[1]:.2f} yaw={gt[2]:.2f}")
            return

        dt = t - self._prev_t
        if dt <= 1e-4:
            return
        v_m, w_m = self._sensor.measure(self._prev_gt, gt, dt)
        if self._filter.predict(t, v_m, w_m):
            self._dr = propagate_nominal(self._dr, dt, v_m, w_m)
            s = self._filter.latest()
            self._err.append((float(np.hypot(*(s.x[:2] - gt[:2]))), float(np.hypot(*(self._dr[:2] - gt[:2]))),
                              float(abs(wrap_angle(s.x[2] - gt[2])))))
        self._prev_gt, self._prev_t = gt, t
        self._publish(msg.header.stamp)

    def _publish(self, stamp):
        s = self._filter.latest()                                  # lock-free, immutable
        now = time.perf_counter()
        if self._last_pub_wall is not None:
            self._pub_wall.append(now - self._last_pub_wall)
        self._last_pub_wall = now
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self._frame_id
        odom.child_frame_id = self._child
        odom.pose.pose.position.x, odom.pose.pose.position.y = float(s.x[0]), float(s.x[1])
        odom.pose.pose.orientation.z, odom.pose.pose.orientation.w = math.sin(0.5 * s.x[2]), math.cos(0.5 * s.x[2])
        odom.pose.covariance = cov3_to_ros6(s.P[:3, :3])
        odom.twist.twist.linear.x = float((1.0 + s.x[4]) * s.v)
        odom.twist.twist.angular.z = float(s.w - s.x[3])
        self._odom_pub.publish(odom)
        pose = PoseStamped()
        pose.header = odom.header
        pose.pose = odom.pose.pose
        self._pose_pub.publish(pose)

    # ----------------------------------------------------------------- update intake (O(1))
    def _meas_cb(self, msg: PoseWithCovarianceStamped):
        if not self._filter.initialized:
            return
        if msg.header.frame_id != self._measurement_frame:
            self.get_logger().warn(
                f"rejected correction in frame '{msg.header.frame_id}', expected '{self._measurement_frame}'")
            return
        z = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y, _yaw(msg.pose.pose.orientation)])
        R = ros6_to_cov3(msg.pose.covariance)
        R = 0.5 * (R + R.T) + 1e-8 * np.eye(3)
        self._filter.submit_measurement(_stamp_sec(msg.header.stamp), z, R, meta=msg.header.stamp)

    # ----------------------------------------------------------------- worker-thread callback
    def _publish_status(self, res: CorrectionResult):
        """Verdict for EVERY finished measurement (the result topic only carries accepted ones), so the SLAM
        node can tell 'rejected' from 'still in flight' and drive its recovery logic. Never raises."""
        try:
            stamp = res.meta
            d2 = getattr(res, "d2", None)
            m = String()
            m.data = json.dumps({
                "sec": int(stamp.sec), "nanosec": int(stamp.nanosec),
                "accepted": bool(res.accepted), "reason": str(getattr(res, "reason", "")),
                "d2": None if d2 is None else float(d2),
            })
            self._status_pub.publish(m)
        except Exception as exc:                                   # noqa: BLE001
            self.get_logger().warn(f"status publish failed: {exc}")

    def _on_result(self, res: CorrectionResult):
        self._publish_status(res)
        if not res.accepted:
            d2 = "n/a" if res.d2 is None else f"{res.d2:.1f}"
            self.get_logger().info(f"[update] t={res.t_meas:.3f} {res.reason} d2={d2}")
            return
        out = PoseWithCovarianceStamped()
        out.header.stamp = res.meta                      # same stamp => the SLAM node can match it
        out.header.frame_id = self._frame_id
        px, py, pth = res.pose_post
        out.pose.pose.position.x, out.pose.pose.position.y = float(px), float(py)
        out.pose.pose.orientation.z, out.pose.pose.orientation.w = math.sin(0.5 * pth), math.cos(0.5 * pth)
        out.pose.covariance = cov3_to_ros6(np.asarray(res.cov_post))
        self._result_pub.publish(out)

    # ----------------------------------------------------------------- log
    def _log_cb(self):
        if not self._err:
            return
        e = np.array(self._err)[-200:]
        s = self._filter.latest()
        st = self._filter.stats
        iv = _pct(list(self._pub_wall))
        lat = self._filter.latency_summary()
        fmt = lambda d: "n/a" if d["n"] == 0 else f"{d['median_ms']:.1f}/{d['p95_ms']:.1f}/{d['p99_ms']:.1f}/{d['max_ms']:.1f}"
        self.get_logger().info(
            f"err: esekf pos={e[:, 0].mean():.3f}m yaw={math.degrees(e[:, 2].mean()):.2f}deg | "
            f"dead-reckoning pos={e[:, 1].mean():.3f}m | bias={s.x[3]:+.4f} scale={s.x[4]:+.4f}")
        self.get_logger().info(
            f"publish interval ms (med/p95/p99/max): {fmt(iv)} | correction compute: {fmt(lat['compute'])} | "
            f"e2e: {fmt(lat['e2e'])} | handover lock: {fmt(lat['handover_lock'])} | "
            f"updates {st}")

    def destroy_node(self):
        self._filter.stop()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = EsekfNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
