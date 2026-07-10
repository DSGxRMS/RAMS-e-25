from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node

PACKAGE_NAME = "hypothesis"
ESEKF_PACKAGE_NAME = "hypothesis" # Change this if your esekf node lives in a different package

def package_process(executable: str) -> ExecuteProcess:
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
        }],
    )

    # Add the new ESEKF Node configuration
    esekf_node = Node(
        package=ESEKF_PACKAGE_NAME,
        executable="esekf_node",
        name="esekf_node",
        output="screen",
        parameters=[{
            "linear_noise": 0.02,     # Customize filter state process parameters here
            "angular_noise": 0.01,
            "obs_sigma": 0.0003,         # Match sensor covariance R variance entries
            "odom_topic": "/ground_truth/odom",
        }],
    )

    return LaunchDescription([
        hypothesis_node,
        esekf_node, # Fires up alongside your localization hypothesis pipeline
        package_process("sampler_worker"),
        package_process("connector_worker"),
        package_process("visualizer"),
    ])