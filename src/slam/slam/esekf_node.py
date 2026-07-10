#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from nav_msgs.msg import Odometry
from std_srvs.srv import Trigger

import numpy as np
import math

class EsekfNode(Node):
    def __init__(self):
        super().__init__('esekf_node')

        # 1. Initialize Nominal State Vector: [x, y, theta, v, \omega]
        self.state_nominal = np.array([0.0, 0.0, 0.0, 0.0, 0.0]) 
        
        # 2. Initial State Covariance Matrix (5x5)
        self.covariance = np.eye(5) * 0.1 
        self.esekf_pub = self.create_publisher(Odometry, 'esekf/odom', 10)
        # 3. Fixed Process Noise Matrix (5x5) - Uncertainty added per prediction step
        # [x, y, theta, v, omega]
        # Declare parameters with default fallback values
        self.declare_parameter("linear_noise", 0.04)
        self.declare_parameter("update_period_sec", 1.0)
        self.declare_parameter("angular_noise", 0.018)
        self.declare_parameter("obs_sigma", 0.0003)
        self.declare_parameter("odom_topic", "/ground_truth/odom")
        self.declare_parameter("proxy_state_topic", "/slam/proxy_state")
        self.declare_parameter("enable_fake_update", False)
        self.declare_parameter("proxy_covariance_scale", 0.35)

        # Get values from parameters
        v_noise = self.get_parameter("linear_noise").get_parameter_value().double_value
        omega_noise = self.get_parameter("angular_noise").get_parameter_value().double_value
        obs_noise = self.get_parameter("obs_sigma").get_parameter_value().double_value
        odom_topic_name = self.get_parameter("odom_topic").get_parameter_value().string_value
        update_period = self.get_parameter("update_period_sec").get_parameter_value().double_value
        proxy_topic_name = self.get_parameter("proxy_state_topic").get_parameter_value().string_value
        self.enable_fake_update = self.get_parameter("enable_fake_update").get_parameter_value().bool_value
        self.proxy_covariance_scale = self.get_parameter("proxy_covariance_scale").get_parameter_value().double_value
        # Initialize State Vector and Covariance Matrix (5x5)
        self.update_timer = self.create_timer(update_period, self.periodic_update_callback)
        self.state_nominal = np.array([0.0, 0.0, 0.0, 0.0, 0.0]) 
        self.covariance = np.eye(5) * 0.1 
        
        # 3. Dynamic Process Noise Matrix (5x5) using launch file values
        # [x, y, theta, v, omega]
        self.process_noise = np.diag([0.05, 0.05, 0.01, v_noise, omega_noise]) 

        # 4. Dynamic Sensor / Measurement Noise Matrix (2x2)
        self.sensor_noise = np.diag([obs_noise, obs_noise]) 

        # Variables to track previous values for omega calculation
        self.last_yaw = 0.0
        self.last_time = self.get_clock().now()
        self.first_run = True

        # 5. QoS Setup for ground_truth/odom (Best Effort)
        odom_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        # Subscribers & Services
        self.odom_sub = self.create_subscription(
            Odometry,
            odom_topic_name,
            self.odom_callback,
            odom_qos
        )

        self.proxy_sub = self.create_subscription(
            Odometry,
            proxy_topic_name,
            self.proxy_state_callback,
            10
        )

        self.update_trigger_srv = self.create_service(
            Trigger,
            '~/trigger_fake_update',
            self.trigger_update_callback
        )

        self.get_logger().info(
            "5D ESEKF prediction node initialized. "
            f"Proxy replacements: {proxy_topic_name}; "
            f"fake updates enabled: {self.enable_fake_update}"
        )

    def odom_callback(self, msg: Odometry):
        current_time = self.get_clock().now()
        dt = (current_time - self.last_time).nanoseconds / 1e9
        self.last_time = current_time

        # Extract values from ground truth
        q_z = msg.pose.pose.orientation.z
        q_w = msg.pose.pose.orientation.w
        current_yaw = 2.0 * math.atan2(q_z, q_w) 
        v = msg.twist.twist.linear.x       

        if self.first_run:
            self.state_nominal[2] = current_yaw
            self.last_yaw = current_yaw
            self.first_run = False
            return

        if dt <= 0.0:
            return

        # Calculate angular velocity (omega) from ground truth yaw change
        delta_yaw = current_yaw - self.last_yaw
        delta_yaw = math.atan2(math.sin(delta_yaw), math.cos(delta_yaw)) # Normalize wrap-around
        omega = delta_yaw / dt
        self.last_yaw = current_yaw

        # --- PREDICTION STEP ---
        theta = self.state_nominal[2]

        # 1. Update Nominal State (5D Kinematic Process Model)
        self.state_nominal[0] += v * math.cos(theta) * dt   # x
        self.state_nominal[1] += v * math.sin(theta) * dt   # y
        self.state_nominal[2] += omega * dt                 # theta
        self.state_nominal[3] = v                           # v
        self.state_nominal[4] = omega                       # omega
        
        # Keep nominal yaw normalized between [-pi, pi]
        self.state_nominal[2] = math.atan2(math.sin(self.state_nominal[2]), math.cos(self.state_nominal[2]))

        # 2. Error-State Jacobian (5x5 F_j)
        # Defines how past state errors propagate into current state errors
        F_j = np.eye(5)
        F_j[0, 2] = -v * math.sin(theta) * dt  # d(x)/d(theta)
        F_j[0, 3] = math.cos(theta) * dt       # d(x)/d(v)
        F_j[1, 2] = v * math.cos(theta) * dt   # d(y)/d(theta)
        F_j[1, 3] = math.sin(theta) * dt       # d(y)/d(v)
        F_j[2, 4] = dt                         # d(theta)/d(omega)  <-- New cross coupling term!

        # 3. Propagate Covariance: P = F_j * P * F_j^T + Q*dt
        self.covariance = F_j @ self.covariance @ F_j.T + (self.process_noise * dt)
        # Publish the estimated state
        est_msg = Odometry()
        est_msg.header.stamp = self.get_clock().now().to_msg()
        est_msg.header.frame_id = "odom"
        est_msg.pose.pose.position.x = self.state_nominal[0]
        est_msg.pose.pose.position.y = self.state_nominal[1]

        # Convert yaw back to quaternion
        half_yaw = self.state_nominal[2] / 2.0
        est_msg.pose.pose.orientation.z = math.sin(half_yaw)
        est_msg.pose.pose.orientation.w = math.cos(half_yaw)
        est_msg.twist.twist.linear.x = self.state_nominal[3]
        est_msg.twist.twist.angular.z = self.state_nominal[4]

        self.esekf_pub.publish(est_msg)

    def proxy_state_callback(self, msg: Odometry):
        """
        Apply the delayed PF-SLAM pseudo-ground-truth state as a proxy ESEKF
        correction. Prediction remains continuous; this callback only replaces
        the current nominal filter state when the SLAM branch finishes.
        """
        q_z = msg.pose.pose.orientation.z
        q_w = msg.pose.pose.orientation.w
        proxy_yaw = 2.0 * math.atan2(q_z, q_w)
        proxy_yaw = math.atan2(math.sin(proxy_yaw), math.cos(proxy_yaw))

        old_state = self.state_nominal.copy()
        self.state_nominal[0] = float(msg.pose.pose.position.x)
        self.state_nominal[1] = float(msg.pose.pose.position.y)
        self.state_nominal[2] = proxy_yaw
        self.state_nominal[3] = float(msg.twist.twist.linear.x)
        self.state_nominal[4] = float(msg.twist.twist.angular.z)

        scale = float(np.clip(self.proxy_covariance_scale, 0.01, 1.0))
        trace_before = np.trace(self.covariance)
        self.covariance[0:3, 0:3] *= scale
        trace_after = np.trace(self.covariance)

        self.get_logger().info(
            "Applied PF-SLAM proxy replacement: "
            f"dx={self.state_nominal[0] - old_state[0]:.3f}, "
            f"dy={self.state_nominal[1] - old_state[1]:.3f}, "
            f"dtheta={math.atan2(math.sin(self.state_nominal[2] - old_state[2]), math.cos(self.state_nominal[2] - old_state[2])):.3f}; "
            f"P trace {trace_before:.6f}->{trace_after:.6f}"
        )

        est_msg = Odometry()
        est_msg.header.stamp = msg.header.stamp
        est_msg.header.frame_id = "odom"
        est_msg.pose.pose.position.x = self.state_nominal[0]
        est_msg.pose.pose.position.y = self.state_nominal[1]
        half_yaw = self.state_nominal[2] / 2.0
        est_msg.pose.pose.orientation.z = math.sin(half_yaw)
        est_msg.pose.pose.orientation.w = math.cos(half_yaw)
        est_msg.twist.twist.linear.x = self.state_nominal[3]
        est_msg.twist.twist.angular.z = self.state_nominal[4]
        self.esekf_pub.publish(est_msg)

    def periodic_update_callback(self):
        """Timer-driven periodic update (fires every update_period_sec)."""
        if self.enable_fake_update:
            self.run_update()

    def trigger_update_callback(self, request, response):
        until = self.update_timer.time_until_next_call()

        self.get_logger().warn(
            f"Timer canceled={self.update_timer.is_canceled()}, "
            f"ready={self.update_timer.is_ready()}, "
            f"next_call_ns={until}"
        )

        self.update_timer.reset()
        if not self.enable_fake_update:
            response.success = False
            response.message = "Fake update disabled; use /slam/proxy_state instead."
            return response

        self.run_update()

        response.success = True
        response.message = "Update executed and timer reset."
        return response

    def run_update(self):
        """
        Performs a full 5D ESEKF update step.
        Currently uses a fake sensor residual - replace with real cone measurement later.
        """
        H = np.array([
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0]
        ])

        residual = np.random.normal(-10.0, 10.0, size=2)

        S = H @ self.covariance @ H.T + self.sensor_noise
        K = self.covariance @ H.T @ np.linalg.inv(S)
        error_state = K @ residual

        trace_before = np.trace(self.covariance)  # <-- NEW

        self.get_logger().info(
            f"Computed 5D Error State:\n"
            f"[dX: {error_state[0]:.3f}, dY: {error_state[1]:.3f}, "
            f"dTh: {error_state[2]:.3f}, dV: {error_state[3]:.3f}, dOmega: {error_state[4]:.3f}]"
        )

        self.state_nominal += error_state
        self.state_nominal[2] = math.atan2(math.sin(self.state_nominal[2]), math.cos(self.state_nominal[2]))

        I = np.eye(5)
        self.covariance = (I - K @ H) @ self.covariance

        trace_after = np.trace(self.covariance)  # <-- NEW
        self.get_logger().info(
            f"P trace: {trace_before:.6f} -> {trace_after:.6f}  |  K diag: [{K[0,0]:.4f}, {K[1,1]:.4f}]"
        )  # <-- NEW

        est_msg = Odometry()
        est_msg.header.stamp = self.get_clock().now().to_msg()
        est_msg.header.frame_id = "odom"
        est_msg.pose.pose.position.x = self.state_nominal[0]
        est_msg.pose.pose.position.y = self.state_nominal[1]
        half_yaw = self.state_nominal[2] / 2.0
        est_msg.pose.pose.orientation.z = math.sin(half_yaw)
        est_msg.pose.pose.orientation.w = math.cos(half_yaw)
        est_msg.twist.twist.linear.x = self.state_nominal[3]
        est_msg.twist.twist.angular.z = self.state_nominal[4]

        self.esekf_pub.publish(est_msg)
def main(args=None):
    rclpy.init(args=args)
    node = EsekfNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

if __name__ == '__main__':
    main()
