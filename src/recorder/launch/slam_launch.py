"""
slam_launch.py
───────────────
Place this file at:
  ros2_ws/src/your_package/launch/slam_launch.py

The only thing you need to change is YOUR_PACKAGE_NAME on line 30.
Everything else works as-is.
"""

from pathlib import Path
from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node

# ─────────────────────────────────────────────────────────────────────────────
# CHANGE THIS to your actual ROS2 package name
YOUR_PACKAGE_NAME = "recorder"
# ─────────────────────────────────────────────────────────────────────────────

# This finds the folder where slam_core.py, sampler_worker.py etc. live.
# Since they're inside your_package/your_package/, this resolves correctly
# regardless of where the workspace is on disk.
PKG_DIR = Path(__file__).resolve().parent.parent / YOUR_PACKAGE_NAME


def generate_launch_description():

    # ── 1. SLAM ROS2 node ─────────────────────────────────────────────────────
    # This is the particle filter. It subscribes to /ground_truth/odom and
    # /perception/cones, and publishes /slam/pose.
    slam_node = Node(
        package=YOUR_PACKAGE_NAME,
        executable="slam_node",   # ← matches entry_points in setup.py
        name="slam_node",
        output="screen",
        parameters=[{
            "n_particles":       100,
            "prune_radius":      1.5,
            "obs_sigma":         0.35,
            "linear_noise":      0.04,
            "angular_noise":     0.018,
            "publish_particles": True,
        }],
)

    # ── 2. sampler_worker subprocess ──────────────────────────────────────────
    # Reads slam_state.json (best pose), generates cone field samples,
    # writes samples.npz for connector_worker.
    sampler_worker = ExecuteProcess(
        cmd=["python3", str(PKG_DIR / "sampler_worker.py")],
        output="screen",
        name="sampler_worker",
    )

    # ── 3. connector_worker subprocess ────────────────────────────────────────
    # Reads samples.npz, builds cone-to-cone routes,
    # writes routes.json for the visualiser.
    connector_worker = ExecuteProcess(
        cmd=["python3", str(PKG_DIR / "connector_worker.py")],
        output="screen",
        name="connector_worker",
    )

    landmark_mapper = Node(
        package=YOUR_PACKAGE_NAME,
        executable="landmark_mapper",
        name="landmark_mapper",
        output="screen",
    )

    return LaunchDescription([
        slam_node,
        sampler_worker,
        connector_worker,
        landmark_mapper,
    ])