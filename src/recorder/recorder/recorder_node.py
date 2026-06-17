#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy  # Added for QoS fixes
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
import sensor_msgs_py.point_cloud2 as pc2

from threading import Thread, Lock
import tkinter as tk
import csv
import json
import math


class ConeRecorder(Node):

    def __init__(self):
        super().__init__('recorder_node')

        self.recording = False
        self.latest_pose = None
        self.rows = []
        self.data_lock = Lock()

        # 1. Define a Best Effort QoS profile to match your LiDAR publisher setup
        lidar_qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        # 2. Applied the custom QoS profile to the subscriber here
        self.create_subscription(
            PointCloud2,
            '/perception/cones',
            self.cone_callback,
            lidar_qos_profile
        )

        # Odometry typically uses standard system defaults, but if it also drops,
        # you can swap this to lidar_qos_profile as well.
        self.create_subscription(
            Odometry,
            '/ground_truth/odom',
            self.odom_callback,
            10
        )

    def odom_callback(self, msg):
        q = msg.pose.pose.orientation
        yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        )

        with self.data_lock:
            self.latest_pose = (
                msg.pose.pose.position.x,
                msg.pose.pose.position.y,
                yaw
            )

    def cone_callback(self, msg):
        if not self.recording:
            return

        with self.data_lock:
            if self.latest_pose is None:
                self.get_logger().warn("Waiting for initial /ground_truth/odom matrix...", throttle_duration_sec=2.0)
                return
            x, y, yaw = self.latest_pose

        try:
            points_generator = pc2.read_points(msg, field_names=("x", "y"), skip_nans=True)
            cone_array = [[float(p[0]), float(p[1])] for p in points_generator]

        except Exception as e:
            self.get_logger().error(f"Failed to extract PointCloud2 coordinates: {str(e)}")
            return

        if len(cone_array) > 0:
            with self.data_lock:
                self.rows.append([
                    self.get_clock().now().nanoseconds,
                    x,
                    y,
                    yaw,
                    json.dumps(cone_array)
                ])
            self.get_logger().info(f"Recorded frame with {len(cone_array)} LiDAR points.", throttle_duration_sec=1.0)
        else:
            self.get_logger().warn("Received empty PointCloud frame. Check sensor range.", throttle_duration_sec=5.0)

    def save_csv(self):
        with self.data_lock:
            if not self.rows:
                self.get_logger().error("No data collected! CSV save execution aborted.")
                return

            with open("lap_recording.csv", "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "car_x", "car_y", "car_yaw", "cones"])
                writer.writerows(self.rows)

            self.get_logger().info(f"Successfully exported {len(self.rows)} tracks to lap_recording.csv!")


def gui_thread(node):
    root = tk.Tk()
    root.title("LiDAR Points Recorder")
    root.geometry("250x150")

    def start():
        with node.data_lock:
            node.rows.clear()
            node.recording = True
        print("Recording running...")

    def save():
        with node.data_lock:
            node.recording = False
        node.save_csv()

    tk.Button(root, text="Start Recording", command=start, width=20, bg="green", fg="white").pack(pady=15)
    tk.Button(root, text="Save Recording", command=save, width=20, bg="red", fg="white").pack(pady=15)

    root.mainloop()


def main():
    rclpy.init()
    node = ConeRecorder()

    thread = Thread(target=gui_thread, args=(node,), daemon=True)
    thread.start()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()