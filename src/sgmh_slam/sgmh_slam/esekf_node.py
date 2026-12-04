"""
esekf_node.py — high-rate state estimator.

  /ground_truth/odom ──(noise added here)──► ESEKF.predict()   @ GT rate
  /slam/pose_measurement (slow, delayed) ───► ESEKF.update_pose() (applied at its own stamp, then replayed)

  publishes  /esekf/odom           nav_msgs/Odometry (pose + 6x6 covariance)   @ GT rate
             /slam/pose            geometry_msgs/PoseStamped                   @ GT rate
             /esekf/update_result  PoseWithCovarianceStamped: fused pose AT the measurement time
                                   (the SLAM node builds its landmark map from this, not from raw ICP)

Ground truth is used for exactly two things: (1) turned into noisy wheel-speed / gyro readings (the
only thing the filter ever sees), and (2) an evaluation log of estimate-vs-truth. Replace the
NoisyOdometrySim block with real wheel-speed / IMU subscriptions when they exist.
"""
from __future__ import annotations

import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node

from sgmh_slam.esekf_core import (
    Esekf, EsekfConfig, NoisyOdometrySim, cov3_to_ros6, propagate_nominal, ros6_to_cov3, wrap_angle,
)


def _stamp_sec(stamp) -> float:
    return float(stamp.sec) + 1e-9 * float(stamp.nanosec)


def _yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class EsekfNode(Node):
    def __init__(self):
        super().__init__("esekf_node")
        p = self.declare_parameter
        p("odom_topic", "/ground_truth/odom")
        p("measurement_topic", "/slam/pose_measurement")
        p("esekf_topic", "/esekf/odom")
        p("pose_topic", "/slam/pose")
        p("update_result_topic", "/esekf/update_result")
        p("frame_id", "map")
        p("child_frame_id", "base_link")
        # simulated sensor noise (what the filter is fed instead of clean GT)
        p("sim_noise_enabled", True)
        p("sim_v_sigma", 0.03)
        p("sim_omega_sigma", 0.005)
        p("sim_v_scale_error", 0.005)
        p("sim_gyro_bias", 0.003)
        p("sim_bias_walk", 0.0005)
        p("sim_seed", 1)
        # filter tuning (keep >= the simulated noise)
        p("sigma_v", 0.06)
        p("sigma_omega", 0.01)
        p("sigma_lat", 0.05)
        p("sigma_bias_walk", 0.002)
        p("sigma_scale_walk", 0.002)
        p("gate_chi2", 11.345)
        p("recover_after_rejects", 4)
        p("history_seconds", 10.0)
        p("log_period", 2.0)

        g = lambda n: self.get_parameter(n).value
        self._frame_id, self._child = g("frame_id"), g("child_frame_id")
        self._filter = Esekf(EsekfConfig(
            sigma_v=g("sigma_v"), sigma_omega=g("sigma_omega"), sigma_lat=g("sigma_lat"),
            sigma_bias_walk=g("sigma_bias_walk"), sigma_scale_walk=g("sigma_scale_walk"),
            gate_chi2=g("gate_chi2"), recover_after_rejects=int(g("recover_after_rejects")),
            history_seconds=g("history_seconds"),
        ))
        self._sensor = NoisyOdometrySim(
            sigma_v=g("sim_v_sigma"), sigma_omega=g("sim_omega_sigma"),
            v_scale_error=g("sim_v_scale_error"), gyro_bias=g("sim_gyro_bias"),
            bias_walk=g("sim_bias_walk"), seed=int(g("sim_seed")), enabled=g("sim_noise_enabled"),
        )

        self._prev_gt = None
        self._prev_t = None
        self._dr = None            # noisy dead-reckoning with NO corrections (evaluation baseline)
        self._last_v = 0.0
        self._last_w = 0.0
        self._err = []             # (esekf_err, dr_err, yaw_err)
        self._updates = {"accepted": 0, "rejected": 0}

        self._odom_pub = self.create_publisher(Odometry, g("esekf_topic"), 50)
        self._pose_pub = self.create_publisher(PoseStamped, g("pose_topic"), 50)
        self._result_pub = self.create_publisher(PoseWithCovarianceStamped, g("update_result_topic"), 10)
        self.create_subscription(Odometry, g("odom_topic"), self._odom_cb, 50)
        self.create_subscription(PoseWithCovarianceStamped, g("measurement_topic"), self._meas_cb, 10)
        self.create_timer(float(g("log_period")), self._log_cb)
        self.get_logger().info("EsekfNode ready (predict @ odom rate, delayed pose updates)")

    # ----------------------------------------------------------------- predict
    def _odom_cb(self, msg: Odometry):
        t = _stamp_sec(msg.header.stamp)
        gt = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y, _yaw(msg.pose.pose.orientation)])

        if self._prev_gt is None or t < self._prev_t - 1.0:        # first message or sim-time reset
            self._filter.initialize(t, gt)
            self._dr = np.array([gt[0], gt[1], gt[2], 0.0, 0.0])
            self._prev_gt, self._prev_t = gt, t
            self._publish(msg.header.stamp)
            self.get_logger().info(f"Initialised at x={gt[0]:.2f} y={gt[1]:.2f} yaw={gt[2]:.2f}")
            return

        dt = t - self._prev_t
        if dt <= 1e-4:
            return
        v_m, w_m = self._sensor.measure(self._prev_gt, gt, dt)
        self._filter.predict(t, v_m, w_m)
        self._dr = propagate_nominal(self._dr, dt, v_m, w_m)
        self._last_v, self._last_w = v_m, w_m
        self._err.append((
            float(np.hypot(*(self._filter.x[:2] - gt[:2]))),
            float(np.hypot(*(self._dr[:2] - gt[:2]))),
            float(abs(wrap_angle(self._filter.x[2] - gt[2]))),
        ))
        self._prev_gt, self._prev_t = gt, t
        self._publish(msg.header.stamp)

    def _publish(self, stamp):
        x, P = self._filter.x, self._filter.P
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self._frame_id
        odom.child_frame_id = self._child
        odom.pose.pose.position.x = float(x[0])
        odom.pose.pose.position.y = float(x[1])
        odom.pose.pose.orientation.z = math.sin(0.5 * x[2])
        odom.pose.pose.orientation.w = math.cos(0.5 * x[2])
        odom.pose.covariance = cov3_to_ros6(P[:3, :3])
        odom.twist.twist.linear.x = float((1.0 + x[4]) * self._last_v)
        odom.twist.twist.angular.z = float(self._last_w - x[3])
        self._odom_pub.publish(odom)

        pose = PoseStamped()
        pose.header = odom.header
        pose.pose = odom.pose.pose
        self._pose_pub.publish(pose)

    # ------------------------------------------------------------------ update
    def _meas_cb(self, msg: PoseWithCovarianceStamped):
        if not self._filter.initialized:
            return
        t = _stamp_sec(msg.header.stamp)
        z = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y, _yaw(msg.pose.pose.orientation)])
        R = ros6_to_cov3(msg.pose.covariance)
        R = 0.5 * (R + R.T) + 1e-8 * np.eye(3)
        info = self._filter.update_pose(t, z, R)
        if not info["accepted"]:
            self._updates["rejected"] += 1
            self.get_logger().info(
                f"[update] t={t:.3f} {info['reason']} d2={info['d2'] if info['d2'] is None else round(info['d2'], 1)}"
            )
            return
        self._updates["accepted"] += 1
        out = PoseWithCovarianceStamped()
        out.header = msg.header                      # same stamp => the SLAM node can match it
        out.header.frame_id = self._frame_id
        px, py, pth = info["pose_post"]
        out.pose.pose.position.x, out.pose.pose.position.y = float(px), float(py)
        out.pose.pose.orientation.z, out.pose.pose.orientation.w = math.sin(0.5 * pth), math.cos(0.5 * pth)
        out.pose.covariance = cov3_to_ros6(np.asarray(info["cov_post"]))
        self._result_pub.publish(out)

    # --------------------------------------------------------------------- log
    def _log_cb(self):
        if not self._err:
            return
        e = np.array(self._err[-200:])
        s = self._filter.stats
        self.get_logger().info(
            f"err(last {len(e)}): esekf pos={e[:, 0].mean():.3f}m yaw={math.degrees(e[:, 2].mean()):.2f}deg | "
            f"dead-reckoning pos={e[:, 1].mean():.3f}m | bias={self._filter.x[3]:+.4f} scale={self._filter.x[4]:+.4f} | "
            f"updates acc={s['accepted']} gated={s['rejected']} soft={s['soft']} old={s['too_old']} stale={s['stale']}"
        )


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
