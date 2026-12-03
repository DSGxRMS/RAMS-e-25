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
        Node(
            package="slam",
            executable="pred_node",
            name="pred",
            output="screen",
            parameters=common,
        ),
        Node(
            package="slam",
            executable="slam_node",
            name="slam",
            output="screen",
            parameters=common + [{"gt_passthrough": True}],  # P17: on GT, bypass the PF
        ),

        # 3) Path planning
        Node(
            package="pathplanning",
            executable="pp_lapline",
            name="pp_lapline",
            output="screen",
            parameters=common + [{
                "topics.odom_in": "/slam/odom_raw",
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
