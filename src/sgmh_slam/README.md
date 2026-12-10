# sgmh_slam

Asynchronous SGMH-SLAM for FS driverless. It has two loops:

- **Fast loop: `esekf_node`.**
  - Inputs: wheel speeds and IMU gyro.
  - Runs an error-state EKF with state `[x, y, yaw, gyro bias, wheel-speed scale]`.
  - Publishes `/slam/odom` at the motion-sensor rate.
  - Never waits for a correction.
  - Late corrections are applied at their measurement time and the history is replayed. The final handover is
    constant-bounded; if the catch-up cannot converge, the correction delta is shifted onto newer states instead
    of re-integrating under the lock.
- **Slow loop: `hypothesis_node`.** For each cone frame:
  1. Take the ESEKF prior at the cone stamp.
  2. Plan 5 persistent pose hypotheses, plus recovery scouts.
  3. Score every hypothesis at its fixed pose: compare the observed cones with the map cones predicted from that
     pose. No ICP or registration.
  4. Use the best accepted hypothesis as a pose measurement for the ESEKF.
  5. Update the landmark map only from the corrected (posterior) pose.

## Topics

| direction | topic | type |
|---|---|---|
| in | `/imu/data` | `sensor_msgs/Imu` (angular_velocity.z) |
| in | `/ros_can/wheel_speeds` | `eufs_msgs/WheelSpeedsStamped` (rear wheels, rpm) |
| in | `/perception/cones_fused` | `sensor_msgs/PointCloud2` (x, y, z, class_id; 0 yellow, 1 blue, 2 orange, 3 large orange) |
| out | `/slam/odom` | `nav_msgs/Odometry` (pose, 3×3 covariance, twist) |
| out | `/slam/map_cones` | `eufs_msgs/ConeArrayWithCovariance` (confirmed landmarks, `map` frame) |
| internal | `/slam/pose_measurement`, `/esekf/update_result`, `/esekf/update_status` | between the two nodes |

## Key parameters

**`esekf_node`**
- `motion_source`: `imu_wheels` (default), `odom_twist` (speed and yaw rate from any `nav_msgs/Odometry` twist), or
  `gt_pose_sim` (ground-truth pose plus synthetic noise; simulation testing only).
- `wheel_radius` (0.26 m).
- `sigma_*`: the process noise Q.
- `forced_policy` (`shift`).

**`hypothesis_node`** (defaults in `sgmh_core.DEFAULTS`)
- `scoring_backend`: `colour_nn` (default) or `gnn`, with `gnn_checkpoint` and `gnn_src`. The checkpoint is loaded
  with `weights_only=True`.
- `consensus`: `best` (default) or `weighted`.
- `scoring_pred_recall_min` (0.6): accept a hypothesis when at least 60 % of the map cones predicted in view are seen.
- `ranking_margin_gain` (10): R is inflated when the two best hypotheses are near-tied.
- `extend_tentative_from_prior` (false).

## Tests (no ROS needed)

```
cd src/sgmh_slam && python -m pytest test/test_esekf.py test/test_landmark_map.py test/test_core_closed_loop.py
```

These cover:
- ESEKF Jacobians against numerical differentiation
- delayed and out-of-order corrections against in-line processing (exact)
- the landmark life-cycle
- the scorer ranking the true pose first
- closed loops with a known map (mean ≈ 0.43 m against 5.2 m dead reckoning) and with an online map
  (better than half the dead-reckoning error)

## Status and limits

- Not yet run on ROS or EUFS. The nodes are smoke-tested only under stubs.
- The ranker sets the online accuracy. With perfect ranking the loop reaches about 0.15–0.3 m with a known map and
  about 0.6 m online in simulation; with the colour-NN ranker online error is still metres. A retrained GNN is the
  intended ranker.
- There is no loop closure yet: multi-lap drift is not corrected.
- `gt_pose_sim` uses ground truth and must not be used for evaluation of the real pipeline.
