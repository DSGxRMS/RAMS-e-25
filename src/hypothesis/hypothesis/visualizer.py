import math
import time
import threading
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry

from hypothesis.slam_core import (
    CAR_LENGTH,
    CAR_WIDTH,
    HYPOTHESES_PATH,
    ICP_SUMMARY_PATH,          # For ICP debug
    ROUTED_SAMPLES_PATH,
    ROUTES_PATH,
    read_json,
)

# -------------------------------
# Constants
# -------------------------------
MAX_HYPOTHESIS_PLOTS = 5       # we now show all 5 hypotheses
LOCAL_X_LIMITS = (-3.0, 15.0)
LOCAL_Y_LIMITS = (-8.0, 8.0)

# -------------------------------
# Helper functions (unchanged)
# -------------------------------
def read_samples(last_frame):
    try:
        with np.load(ROUTED_SAMPLES_PATH, allow_pickle=False) as data:
            frame = int(data["frame"][0])
            if frame == last_frame:
                return None, last_frame
            return {key: data[key].copy() for key in data.files}, frame
    except (FileNotFoundError, OSError, ValueError, KeyError):
        return None, last_frame

def read_icp(frame, timeout=1.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        data = read_json(ICP_SUMMARY_PATH, {})
        if data and data.get("frame") is not None:
            if data.get("frame") == frame or data.get("frame") == frame - 1:
                return data
        time.sleep(0.01)
    return {}

def read_hypotheses(frame):
    try:
        with np.load(HYPOTHESES_PATH, allow_pickle=False) as data:
            hypothesis_frame = int(data["frame"][0])
            if hypothesis_frame < frame:
                return np.empty((0, 4), dtype=float)
            return data["particles"].copy()
    except (FileNotFoundError, OSError, ValueError, KeyError):
        return np.empty((0, 4), dtype=float)

def read_routes(frame, timeout=1.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        data = read_json(
            ROUTES_PATH,
            {"frame": -1, "routes": [], "hypotheses": []},
        )
        if data.get("frame") == frame:
            return data
        time.sleep(0.01)
    return {"frame": frame, "routes": [], "hypotheses": []}

def vehicle_vertices():
    return np.array(
        [
            [-CAR_LENGTH / 2, -CAR_WIDTH / 2],
            [-CAR_LENGTH / 2, CAR_WIDTH / 2],
            [CAR_LENGTH / 2, 0.0],
        ]
    )

def draw_vehicle(ax, color="black"):
    ax.add_patch(Polygon(vehicle_vertices(), closed=True, color=color, zorder=10))

def route_style(mode):
    color = {
        "rrt_star": "lime",
        "greedy_nn": "cyan",
        "direct": "cyan",
        "signature": "blue",
        "guided_fallback": "orange",   # new style for curved fallback
    }.get(mode, "black")
    return color, "-"

def limited_samples(samples):
    points = samples.get("all_samples", np.empty((0, 2)))
    if len(points) > 2500:
        indices = np.linspace(0, len(points) - 1, 2500, dtype=int)
        return points[indices]
    return points

def draw_graph(ax, samples, routes, cones=None):
    if cones is None:
        cones = samples.get("visible_cones", np.empty((0, 3)))
    cones = np.asarray(cones, dtype=float).reshape(-1, 3)
    if len(cones):
        points = cones[:, 1:3]
        ax.scatter(points[:, 0], points[:, 1], color="orange", s=35, zorder=5)

    points = limited_samples(samples)
    if len(points):
        ax.scatter(points[:, 0], points[:, 1], color="magenta", s=2, alpha=0.15, zorder=1)

    for route in routes:
        path = np.asarray(route["path"], dtype=float)
        if len(path) < 2:
            continue
        color, linestyle = route_style(route.get("mode", "signature"))
        ax.plot(path[:, 0], path[:, 1], color=color, linewidth=1.4, linestyle=linestyle, zorder=3)
        if len(path) > 2:
            ax.scatter(path[1:-1, 0], path[1:-1, 1], color=color, s=10, alpha=0.9, zorder=4)

    draw_vehicle(ax)
    ax.set_aspect("equal")
    ax.grid(True, linestyle=":", alpha=0.6)

# -------------------------------
# Background ROS subscriber for GT and SLAM pose
# -------------------------------
class OdomSubscriberNode(Node):
    def __init__(self, gt_x_list, gt_y_list, slam_x_list, slam_y_list, lock):
        super().__init__('visualizer_odom_listener')
        self.gt_x = gt_x_list
        self.gt_y = gt_y_list
        self.slam_x = slam_x_list
        self.slam_y = slam_y_list
        self.lock = lock

        odom_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        # Ground truth odometry
        self.gt_sub = self.create_subscription(
            Odometry, '/ground_truth/odom', self.gt_callback, odom_qos)
        # Fused SLAM pose (from hypothesis_node)
        self.slam_sub = self.create_subscription(
            PoseStamped, '/slam/pose', self.slam_callback, 10)

    def gt_callback(self, msg):
        with self.lock:
            self.gt_x.append(msg.pose.pose.position.x)
            self.gt_y.append(msg.pose.pose.position.y)

    def slam_callback(self, msg):
        with self.lock:
            self.slam_x.append(msg.pose.position.x)
            self.slam_y.append(msg.pose.position.y)

# -------------------------------
# Main visualizer
# -------------------------------
def main():
    # --- ROS 2 setup in background ---
    rclpy.init(args=None)
    gt_x, gt_y = [], []
    slam_x, slam_y = [], []
    data_lock = threading.Lock()
    odom_listener = OdomSubscriberNode(gt_x, gt_y, slam_x, slam_y, data_lock)
    ros_thread = threading.Thread(target=lambda: rclpy.spin(odom_listener), daemon=True)
    ros_thread.start()

    # --- Matplotlib setup ---
    plt.ion()
    fig, axes = plt.subplots(3, 3, figsize=(12, 8), dpi=90)
    axes = axes.ravel()  # 9 subplots
    last_frame = -1

    print("Visualizer: waiting for local frame and hypothesis data...", flush=True)

    while plt.fignum_exists(fig.number):
        samples, new_frame = read_samples(last_frame)
        if samples is None:
            time.sleep(0.05)
            plt.pause(0.01)
            continue

        route_frame = read_routes(new_frame)
        routes = route_frame.get("routes", [])
        hypothesis_graphs = {
            int(item["index"]): item
            for item in route_frame.get("hypotheses", [])
        }
        hypotheses = samples.get("hypotheses")
        if hypotheses is None:
            hypotheses = read_hypotheses(new_frame)

        # Only take up to 5 hypotheses
        hypotheses = hypotheses[:MAX_HYPOTHESIS_PLOTS]
        last_frame = new_frame

        # Clear all axes
        for ax in axes:
            ax.clear()

        # ----------------------------------------------------------------
        # 1. Main Graph (axes[0])
        # ----------------------------------------------------------------
        draw_graph(axes[0], samples, routes)
        axes[0].set_xlim(*LOCAL_X_LIMITS)
        axes[0].set_ylim(*LOCAL_Y_LIMITS)
        axes[0].set_title("Main Graph (local)")
        axes[0].set_xlabel("forward [m]")
        axes[0].set_ylabel("left [m]")

        # ----------------------------------------------------------------
        # 2-6. Hypothesis plots (axes[1] to axes[5])
        # ----------------------------------------------------------------
        for index, pose in enumerate(hypotheses):
            ax = axes[index + 1]
            hypothesis_graph = hypothesis_graphs.get(index)
            if hypothesis_graph is None:
                ax.text(0.5, 0.5, "Waiting for constellation", ha="center", va="center",
                        transform=ax.transAxes)
                ax.set_axis_off()
                continue
            draw_graph(ax, samples, hypothesis_graph.get("routes", []),
                       cones=hypothesis_graph.get("cones", []))
            ax.set_xlim(*LOCAL_X_LIMITS)
            ax.set_ylim(*LOCAL_Y_LIMITS)
            ax.set_title(f"H{index+1}: x={pose[0]:.2f}, y={pose[1]:.2f}, "
                         f"yaw={math.degrees(pose[2]):.1f}°")
            ax.set_xlabel("forward [m]")
            ax.set_ylabel("left [m]")

        # Turn off any unused subplots between 1 and 5 (if fewer than 5 hypotheses)
        for idx in range(len(hypotheses) + 1, 6):
            axes[idx].set_axis_off()

        # ----------------------------------------------------------------
        # 7. Global Tracking (axes[6]) – GT vs Fused SLAM
        # ----------------------------------------------------------------
        # ----------------------------------------------------------------
        # 8. ICP Debug (axes[7])
        # ----------------------------------------------------------------
        icp_ax = axes[7]
        icp_data = read_icp(new_frame)
        found = False
        if icp_data:
            for item in icp_data.get("hypotheses", []):
                if item.get("rmse") is not None and math.isfinite(item["rmse"]):
                    source = np.array(item.get("source_points", []))
                    target = np.array(item.get("target_points", []))
                    rmse = item.get("rmse", float('inf'))
                    fitness = item.get("fitness", 0.0)
                    if len(source) > 0 and len(target) > 0:
                        icp_ax.scatter(source[:, 0], source[:, 1], c='red', marker='x',
                                       label='Source (current)', s=20)
                        icp_ax.scatter(target[:, 0], target[:, 1], c='blue', marker='o',
                                       label='Target (stored)', s=20)
                        n_lines = min(len(source), 50)
                        for i in range(n_lines):
                            icp_ax.plot([source[i,0], target[i,0]],
                                        [source[i,1], target[i,1]],
                                        'gray', linewidth=0.5, alpha=0.3)
                        icp_ax.set_title(f"ICP Best Hypothesis | RMSE: {rmse:.3f}m | Fit: {fitness:.2f}")
                        found = True
                        break
        if not found:
            icp_ax.text(0.5, 0.5, "Waiting for ICP data...", ha="center", va="center",
                        transform=icp_ax.transAxes)
        icp_ax.set_xlim(*LOCAL_X_LIMITS)
        icp_ax.set_ylim(*LOCAL_Y_LIMITS)
        icp_ax.set_xlabel("forward [m]")
        icp_ax.set_ylabel("left [m]")
        icp_ax.grid(True, linestyle=":", alpha=0.6)
        if found:
            icp_ax.legend(loc="upper right", fontsize='x-small')

        # ----------------------------------------------------------------
        # 9. Hypothesis Weights (axes[8]) – bar chart
        # ----------------------------------------------------------------
        weight_ax = axes[8]
        if len(hypotheses) > 0:
            # hypotheses is an array of [x, y, theta, weight]
            weights = [float(h[3]) for h in hypotheses]
            weight_ax.bar(range(1, len(weights)+1), weights, color='purple', alpha=0.7)
            weight_ax.set_ylim(0, max(1.0, max(weights) * 1.2))
            weight_ax.set_title("Hypothesis Weights")
            weight_ax.set_xlabel("Hypothesis")
            weight_ax.set_ylabel("Weight")
            weight_ax.grid(True, axis='y', linestyle=":", alpha=0.5)
            for i, w in enumerate(weights):
                weight_ax.text(i+1, w + 0.02, f"{w:.2f}", ha='center', va='bottom', fontsize=8)
        else:
            weight_ax.text(0.5, 0.5, "No weights", ha="center", va="center",
                           transform=weight_ax.transAxes)

        # ----------------------------------------------------------------
        # Figure suptitle
        # ----------------------------------------------------------------
        cone_count = len(samples.get("visible_cones", []))
        hypothesis_route_count = sum(
            len(item.get("routes", []))
            for item in hypothesis_graphs.values()
        )
        fig.suptitle(
            f"Frame {new_frame} | Cones: {cone_count} | "
            f"Main routes: {len(routes)} | "
            f"Hypothesis routes: {hypothesis_route_count}"
        )
        plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
        plt.pause(0.03)

    rclpy.try_shutdown()


if __name__ == "__main__":
    main()