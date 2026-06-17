#!/usr/bin/env python3

import math
import numpy as np

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import PointCloud2
import sensor_msgs_py.point_cloud2 as pc2

from recorder.slam_core import (
    load_landmark_map,
    save_landmark_map,
)

from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    HistoryPolicy
)


MATCH_RADIUS = 1.0



class LandmarkMapper(Node):

    def __init__(self):
        super().__init__("landmark_mapper")

        self.pose = None

        self.map = load_landmark_map()

        best_effort_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.create_subscription(
            PointCloud2,
            "/perception/cones",
            self.cone_callback,
            best_effort_qos
        )

        self.create_subscription(
            PoseStamped,
            "/slam/pose",
            self.pose_callback,
            best_effort_qos
        )
        

        self.get_logger().info("Landmark mapper started")
        self.create_timer(1.0, self.save_map)
        self.create_timer(5.0, self.report_stats)
        self.frame_counter = 0

    def cone_callback(self, msg):
        self.frame_counter += 1

        if self.pose is None:
            return

    def pose_callback(self, msg):
        q = msg.pose.orientation

        yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        )

        self.pose = (
            msg.pose.position.x,
            msg.pose.position.y,
            yaw
        )

    def save_map(self):
        current_frame = self.frame_counter
        survivors = []
        
        for lm in self.map["landmarks"]:
            age = current_frame - lm.get("created_at", current_frame)
            frames_unseen = current_frame - lm.get("last_seen_frame", current_frame)
            
            # PRUNING POLICY:
            # If a landmark is older than 50 frames, hasn't been seen in 20 frames, 
            # and failed to get at least 5 observations, it is a ghost/noise. Delete it.
            if age > 50 and frames_unseen > 20 and lm["observations"] < 5:
                continue
                
            survivors.append(lm)
            
        self.map["landmarks"] = survivors
        save_landmark_map(self.map)

# --- UPDATE IN: landmark_mapper_node.py ---

    def cone_callback(self, msg):
        self.frame_counter += 1

        if self.pose is None:
            return

        px, py, yaw = self.pose
        c = math.cos(yaw)
        s = math.sin(yaw)

        # Reset the collision flag for this new frame
        for lm in self.map["landmarks"]:
            lm["updated_this_frame"] = False

        for p in pc2.read_points(msg, field_names=("x", "y"), skip_nans=True):
            lx = float(p[0])
            ly = float(p[1])

            wx = px + c * lx - s * ly
            wy = py + s * lx + c * ly

            self.insert_landmark(wx, wy)

    def insert_landmark(self, x, y):
        # Only search landmarks that haven't already been claimed by another cone in this exact frame!
        valid_landmarks = [lm for lm in self.map["landmarks"] if not lm.get("updated_this_frame", False)]

        best = None
        best_dist = float("inf")

        for landmark in valid_landmarks:
            dist = np.hypot(landmark["x"] - x, landmark["y"] - y)
            if dist < best_dist:
                best_dist = dist
                best = landmark

        if best is not None and best_dist < MATCH_RADIUS:
            # 1. MATCH FOUND: Update position and increment observations!
            n = best.get("observations", 1)
            alpha = min(0.2, 1.0 / (n + 1))

            best["x"] += alpha * (x - best["x"])
            best["y"] += alpha * (y - best["y"])
            best["observations"] += 1
            
            # CRITICAL FIX: Update the time it was seen so it doesn't get deleted!
            best["last_seen_frame"] = self.frame_counter
            best["updated_this_frame"] = True

        else:
            # 2. NO MATCH: Create a brand new landmark
            self.map["landmarks"].append(
                {
                    "id": self.map.get("next_id", 0),
                    "x": float(x),
                    "y": float(y),
                    "observations": 1,
                    "last_seen_frame": self.frame_counter,
                    "created_at": self.frame_counter,
                    "updated_this_frame": True
                }
            )
            self.map["next_id"] = self.map.get("next_id", 0) + 1
            
    def confirmed_landmarks(self):
        return [
            lm
            for lm in self.map["landmarks"]
            if lm["observations"] >= 5
        ]
    def report_stats(self):

        total = len(self.map["landmarks"])

        obs5 = sum(
            1
            for lm in self.map["landmarks"]
            if lm["observations"] >= 5
        )

        obs10 = sum(
            1
            for lm in self.map["landmarks"]
            if lm["observations"] >= 10
        )

        obs20 = sum(
            1
            for lm in self.map["landmarks"]
            if lm["observations"] >= 20
        )

        self.get_logger().info(
            f"landmarks={total} "
            f"obs>=5:{obs5} "
            f"obs>=10:{obs10} "
            f"obs>=20:{obs20}"
        )


def main(args=None):

    rclpy.init(args=args)

    node = LandmarkMapper()

    rclpy.spin(node)

    node.destroy_node()

    rclpy.shutdown()


if __name__ == "__main__":
    main()