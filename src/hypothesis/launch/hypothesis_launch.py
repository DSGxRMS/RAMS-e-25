from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node


PACKAGE_NAME = "hypothesis"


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

    return LaunchDescription([
        hypothesis_node,
        package_process("sampler_worker"),
        package_process("connector_worker"),
        package_process("visualizer"),
    ])
