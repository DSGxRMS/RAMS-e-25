import math
import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from sgmh_slam.slam_core import (
    CAR_LENGTH,
    CAR_WIDTH,
    HYPOTHESES_PATH,
    ROUTED_SAMPLES_PATH,
    ROUTES_PATH,
    read_json,
)

MAX_HYPOTHESIS_PLOTS = 4  # Reduced to 4 so subplot index 5 is always preserved for ESEKF
LOCAL_X_LIMITS = (-3.0, 15.0)
LOCAL_Y_LIMITS = (-8.0, 8.0)
IDLE_SLEEP_SEC = 0.01
PAUSE_SEC = 0.001
ROUTE_WAIT_SEC = 0.0
MAX_SAMPLE_POINTS = 900
MAX_ROUTE_POINTS = 32
MAX_HISTORY_POINTS = 2500


def read_samples(last_frame):
    try:
        with np.load(ROUTED_SAMPLES_PATH, allow_pickle=False) as data:
            frame = int(data["frame"][0])
            if frame == last_frame:
                return None, last_frame
            return {key: data[key].copy() for key in data.files}, frame
    except (FileNotFoundError, OSError, ValueError, KeyError):
        return None, last_frame


def read_hypotheses(frame):
    try:
        with np.load(HYPOTHESES_PATH, allow_pickle=False) as data:
            hypothesis_frame = int(data["frame"][0])
            if hypothesis_frame < frame:
                return np.empty((0, 4), dtype=float)
            return data["particles"].copy()
    except (FileNotFoundError, OSError, ValueError, KeyError):
        return np.empty((0, 4), dtype=float)


def read_routes(frame, timeout=ROUTE_WAIT_SEC):
    deadline = time.monotonic() + timeout
    while True:
        data = read_json(
            ROUTES_PATH,
            {"frame": -1, "routes": [], "hypotheses": []},
        )
        if data.get("frame") == frame:
            return data
        if time.monotonic() >= deadline:
            break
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
    }.get(mode, "black")
    return color, "-"


def limited_samples(samples):
    points = samples.get("all_samples", np.empty((0, 2)))
    if len(points) > MAX_SAMPLE_POINTS:
        indices = np.linspace(0, len(points) - 1, MAX_SAMPLE_POINTS, dtype=int)
        return points[indices]
    return points


def limited_path(path):
    path = np.asarray(path, dtype=float)
    if len(path) > MAX_ROUTE_POINTS:
        indices = np.linspace(0, len(path) - 1, MAX_ROUTE_POINTS, dtype=int)
        return path[indices]
    return path


def draw_graph(
    ax,
    samples,
    routes,
    cones=None,
):
    if cones is None:
        cones = samples.get("visible_cones", np.empty((0, 3)))
    cones = np.asarray(cones, dtype=float).reshape(-1, 3)
    if len(cones):
        points = cones[:, 1:3]
        ax.scatter(
            points[:, 0],
            points[:, 1],
            color="orange",
            s=35,
            zorder=5,
        )

    points = limited_samples(samples)
    if len(points):
        ax.scatter(
            points[:, 0],
            points[:, 1],
            color="magenta",
            s=2,
            alpha=0.15,
            zorder=1,
        )

    for route in routes:
        path = limited_path(route["path"])
        if len(path) < 2:
            continue
        color, linestyle = route_style(route.get("mode", "signature"))
        ax.plot(
            path[:, 0],
            path[:, 1],
            color=color,
            linewidth=1.4,
            linestyle=linestyle,
            zorder=3,
        )
        if len(path) > 2:
            ax.scatter(
                path[1:-1, 0],
                path[1:-1, 1],
                color=color,
                s=10,
                alpha=0.9,
                zorder=4,
            )

    draw_vehicle(ax)
    ax.set_aspect("equal")
    ax.grid(True, linestyle=":", alpha=0.6)


def main():
    # --- ROS 2 Client Initialization for Background Listening ---
    import threading
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

    # Lists to store the long-term history of trajectories
    gt_history_x, gt_history_y = [], []
    esekf_history_x, esekf_history_y = [], []
    data_lock = threading.Lock()

    class OdomSubscriberNode(Node if 'Node' in globals() else object):
        """Minimal background listener to grab data straight from ROS 2."""
        def __init__(self):
            # Dynamic construction to ensure compatibility whether run standalone or within worker infrastructure
            if issubclass(self.__class__, object) and not hasattr(self, 'create_subscription'):
                rclpy.init(args=None)
                self.node = rclpy.create_node('visualizer_odom_listener')
            else:
                self.node = self

            odom_qos = QoSProfile(
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
                depth=10
            )

            self.gt_sub = self.node.create_subscription(
                Odometry, '/ground_truth/odom', self.gt_callback, odom_qos)
            self.ekf_sub = self.node.create_subscription(
                Odometry, 'esekf/odom', self.ekf_callback, 10)

        def gt_callback(self, msg):
            with data_lock:
                gt_history_x.append(msg.pose.pose.position.x)
                gt_history_y.append(msg.pose.pose.position.y)
                if len(gt_history_x) > MAX_HISTORY_POINTS:
                    del gt_history_x[:-MAX_HISTORY_POINTS]
                    del gt_history_y[:-MAX_HISTORY_POINTS]

        def ekf_callback(self, msg):
            with data_lock:
                esekf_history_x.append(msg.pose.pose.position.x)
                esekf_history_y.append(msg.pose.pose.position.y)
                if len(esekf_history_x) > MAX_HISTORY_POINTS:
                    del esekf_history_x[:-MAX_HISTORY_POINTS]
                    del esekf_history_y[:-MAX_HISTORY_POINTS]

    # Initialize and fire spin thread
    odom_listener = OdomSubscriberNode()
    spin_node = odom_listener.node if hasattr(odom_listener, 'node') else odom_listener
    ros_thread = threading.Thread(target=lambda: rclpy.spin(spin_node), daemon=True)
    ros_thread.start()
    # -------------------------------------------------------------

    plt.ion()
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=100)
    axes = axes.ravel()
    last_frame = -1

    print("Visualizer: waiting for local frame and hypothesis data...", flush=True)

    while plt.fignum_exists(fig.number):
        samples, new_frame = read_samples(last_frame)
        if samples is None:
            time.sleep(IDLE_SLEEP_SEC)
            plt.pause(PAUSE_SEC)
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
        
        # Limit checked variables to fit safe bounds
        hypotheses = hypotheses[:MAX_HYPOTHESIS_PLOTS]
        last_frame = new_frame

        for ax in axes:
            ax.clear()

        # 1. Main Graph
        draw_graph(axes[0], samples, routes)
        axes[0].set_xlim(*LOCAL_X_LIMITS)
        axes[0].set_ylim(*LOCAL_Y_LIMITS)
        axes[0].set_title("Main graph (odometry-local)")
        axes[0].set_xlabel("forward [m]")
        axes[0].set_ylabel("left [m]")

        # 2. Hypothesis Plots (Slots 1, 2, 3, 4)
        for index, pose in enumerate(hypotheses):
            ax = axes[index + 1]
            hypothesis_graph = hypothesis_graphs.get(index)
            if hypothesis_graph is None:
                ax.text(
                    0.5,
                    0.5,
                    "Waiting for hypothesis constellation",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                ax.set_axis_off()
                continue
            draw_graph(
                ax,
                samples,
                hypothesis_graph.get("routes", []),
                cones=hypothesis_graph.get("cones", []),
            )
            ax.set_xlim(*LOCAL_X_LIMITS)
            ax.set_ylim(*LOCAL_Y_LIMITS)
            ax.set_title(
                f"H{index + 1}: x={pose[0]:.2f}, y={pose[1]:.2f}, "
                f"yaw={math.degrees(pose[2]):.1f} deg"
            )
            ax.set_xlabel("forward [m]")
            ax.set_ylabel("left [m]")

        # Turn off any intermediate unused hypothesis axes
        for index in range(len(hypotheses) + 1, len(axes) - 1):
            axes[index].set_axis_off()

        # 3. Dedicated ESEKF Tracking Plot (Slot 5 - Lower Right Corner)
        esekf_ax = axes[5]
        esekf_ax.set_axis_on() # Ensure layout is visible
        
        with data_lock:
            if gt_history_x and gt_history_y:
                esekf_ax.plot(gt_history_x, gt_history_y, 'g-', label='GT Trace', linewidth=1.5)
            if esekf_history_x and esekf_history_y:
                esekf_ax.plot(esekf_history_x, esekf_history_y, 'r--', label='5D ESEKF', linewidth=1.5)
            
            # Auto-scale tracking display limits dynamically
            combined_x = gt_history_x + esekf_history_x
            combined_y = gt_history_y + esekf_history_y
            if combined_x and combined_y:
                esekf_ax.set_xlim(min(combined_x) - 3.0, max(combined_x) + 3.0)
                esekf_ax.set_ylim(min(combined_y) - 3.0, max(combined_y) + 3.0)
            else:
                esekf_ax.set_xlim(-10, 10)
                esekf_ax.set_ylim(-10, 10)

        esekf_ax.set_aspect("equal")
        esekf_ax.grid(True, linestyle=":", alpha=0.6)
        esekf_ax.set_title("Global Tracking: GT vs ESEKF")
        esekf_ax.set_xlabel("Global X [m]")
        esekf_ax.set_ylabel("Global Y [m]")
        esekf_ax.legend(loc="upper left", fontsize='small')

        # Compute Header Strings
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
        plt.pause(PAUSE_SEC)

    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
