"""SGMH-SLAM: fast ESEKF (motion -> /slam/odom) + slow hypothesis loop (cones -> corrections, map -> /slam/map_cones)."""
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    common = {"use_sim_time": True}
    return LaunchDescription([
        Node(package="sgmh_slam", executable="esekf_node", name="esekf_node", output="screen",
             parameters=[common, {
                 # motion_source: imu_wheels (default) | odom_twist | gt_pose_sim (simulation testing only)
                 "motion_source": "imu_wheels",
                 "imu_topic": "/imu/data",
                 "wheel_speeds_topic": "/ros_can/wheel_speeds",
                 "esekf_topic": "/slam/odom",
             }]),
        Node(package="sgmh_slam", executable="hypothesis_node", name="hypothesis_node", output="screen",
             parameters=[common, {
                 "cones_topic": "/perception/cones_fused",
                 "cones_frame_id": "velodyne",
                 "prediction_topic": "/slam/odom",
                 "map_cones_topic": "/slam/map_cones",
             }]),
    ])
