from launch import LaunchDescription
from launch_ros.actions import Node

# stack_tls.launch.py with the merged planner pp_lapline (pp_tls corridor + pp_shadow_only lapline)
# in place of pp_tls. Run ONE planner.

def generate_launch_description():
    common = [{"use_sim_time": True}]

    return LaunchDescription([
        # # 1) Perception
        # Node(
        #     package="perception",
        #     executable="lidar_node",
        #     name="lidar",
        #     output="screen",
        #     parameters=common,
        # ),
        # Node(
        #     package="perception",
        #     executable="camera_node",
        #     name="camera",
        #     output="screen",
        #     parameters=common,
        # ),
        Node(
            package="perception",
            executable="fusion_node",
            name="fusion",
            output="screen",
            parameters=common,
        ),

        # 2) SLAM
        # SGMH-SLAM: fast ESEKF (IMU + wheels -> /slam/odom, 100 Hz, always live) and the slow hypothesis loop
        # (cones -> pose corrections, map -> /slam/map_cones). Replaces slam/pred_node + slam/slam_node.
        Node(
            package="sgmh_slam",
            executable="esekf_node",
            name="esekf_node",
            output="screen",
            parameters=common,
        ),
        Node(
            package="sgmh_slam",
            executable="hypothesis_node",
            name="hypothesis_node",
            output="screen",
            parameters=common,
        ),

        # 3) Path planning
        Node(
            package="pathplanning",
            executable="pp_lapline",
            name="pp_lapline",
            output="screen",
            parameters=common + [{
                "topics.odom_in": "/slam/odom",
                "lapline.fov_ahead_m": 3.0,      # FOV origin this far in front of the car
                "lapline.fov_radius_m": 11.0,
                "lapline.fov_angle_deg": 60.0,
                "lapline.shadow": True,          # widen the FOV by 40 deg on a side with <= 1 cone
                "lapline.shadow_full_when_none": False,  # True: whole side when a side has no cone
                "lapline.prefer_lapline": True,  # path follows the lapline where it has the higher weight (lap 2)
                "lapline.anchor_car": True,      # False: path through the midpoints, not bent to the car
                "lapline.fov_only": True,        # remember / use only cones seen inside the FOV or shadow
                "lapline.memory_window": "prev", # walls: FOV + shadow cones + 2 remembered per wall ("all": pp_tls window)
                "lapline.overlap_m": 1.0,        # lapline: new point this close to a remembered one = same stretch
                "lapline.replace_m": 1.0,        # lapline: lower-weight remembered point this close -> replaced
            }],
        ),

        # # 4) Controls
        # Node(
        #     package="controls",
        #     executable="control_node",
        #     name="control",
        #     output="screen",
        #     parameters=common,
        # ),
    ])
