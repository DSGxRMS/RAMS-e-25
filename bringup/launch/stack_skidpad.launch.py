from launch import LaunchDescription
from launch_ros.actions import Node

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

        # 3) Path planning: skidpad template planner (run only on the skidpad map)
        Node(
            package="pathplanning",
            executable="pp_skidpad_tels",
            name="pp_skidpad_tels",
            output="screen",
            parameters=common + [{
                "topics.odom_in": "/slam/odom",
                "skidpad.line": "inner",            # "inner": circles at inner cones + clearance; "centre": track middle (R 9.125)
                "skidpad.inner_clearance_m": 1.0,   # inner cone centre -> car centre [m]; R = 7.625 + this
                "skidpad.drift_comp": True,         # move the circle inward by the car's measured outward drift
                "skidpad.drift_comp_max_m": 0.7,    # at most this much [m]
                "skidpad.min_plan_clearance_m": 0.3,  # shifted line never closer to inner cone centres [m]
                "skidpad.stop_target_back_m": 2.5,  # stop this far before the stop-area end cones [m] (middle of 5 m)
                "skidpad.stop_decel": 0.8,          # braking profile on the exit [m/s^2]
                "skidpad.overrun_m": 2.5,           # car rolls this far past the path end [m]; raise if it stops late, lower if early (4.0 stopped at 16.3-16.5 m on 3 Dec)
                "skidpad.learn": True,              # teach & repeat: lap 1 of each circle maps the real cones, lap 2 drives a line built from them
                "skidpad.lap2_clearance_m": 1.0,    # learned line: inner cone centre -> car centre [m]
                "skidpad.guard": True,              # push the path away from any mapped cone closer than guard_clearance
                "skidpad.guard_clearance_m": 0.95,  # [m] cone centre -> path, all phases
                "skidpad.guard_lap1_margin_m": 0.15,  # extra clearance on the untimed first laps [m]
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
