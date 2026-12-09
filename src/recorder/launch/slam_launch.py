from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node

PACKAGE_NAME = "sgmh_slam"
ESEKF_PACKAGE_NAME = "sgmh_slam" # Change this if your esekf node lives in a different package

def package_process(executable: str) -> ExecuteProcess:
    # We keep this for visualizer and slam_tracker if they don't use rclpy/Node
    return ExecuteProcess(
        cmd=["ros2", "run", PACKAGE_NAME, executable],
        output="screen",
        name=executable,
    )

def generate_launch_description():
    hypothesis_node = Node(
        package=PACKAGE_NAME,
        executable="hypothesis_node",
        name="hypothesis_node",
        output="screen",
        parameters=[{
            "obs_sigma": 0.35,
            "linear_noise": 0.04,
            "angular_noise": 0.018,
            "recovery_radius": 2.5,
            "recovery_heading": 0.8,
            "publish_particles": True,
            "odom_topic": "/ground_truth/odom",
            "cones_topic": "/perception/cones",
            "cones_frame_id": "velodyne",
            "body_frame_id": "base_link",
            # Set these to the measured static velodyne->base_link extrinsic if non-zero.
            "sensor_to_body_x": 0.0,
            "sensor_to_body_y": 0.0,
            "sensor_to_body_yaw": 0.0,
            "max_pending_frames": 15
        }],
    )

    esekf_node = Node(
        package=ESEKF_PACKAGE_NAME,
        executable="esekf_node",
        name="esekf_node",
        output="screen",
        parameters=[{
            "linear_noise": 0.02,
            "angular_noise": 0.01,
            "obs_sigma": 0.0003,
            "odom_topic": "/ground_truth/odom",
        }],
    )

    # Launch the worker as a proper Node now that it uses rclpy
    sampler_worker_node = Node(
        package=PACKAGE_NAME,
        executable="sampler_worker",
        name="sampler_worker",
        output="screen",
    )

    # (If you also put rclpy in connector_worker, make it a Node too)
    connector_worker_node = Node(
        package=PACKAGE_NAME,
        executable="connector_worker",
        name="connector_worker",
        output="screen",
    )

    return LaunchDescription([
        hypothesis_node,
        esekf_node,
        sampler_worker_node,
        connector_worker_node,
        package_process("visualizer"),   # Kept as execute process assuming no rclpy
        package_process("slam_tracker")  # Kept as execute process assuming no rclpy
    ])
