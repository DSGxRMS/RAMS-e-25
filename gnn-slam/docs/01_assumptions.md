## Coordinate and angle conventions

- The vehicle is the local origin at `(0, 0)`.
- The `+x` axis points forward, and the `+y` axis points to the vehicle's left.
- Yaw is counter-clockwise positive: yaw `0` faces `+x`, positive yaw rotates toward `+y`, and negative yaw rotates toward `-y`.
- `se2_matrix(x, y, yaw)` returns a homogeneous local-to-world transform.
- `apply_se2(points, T)` transforms `(x, y)` points from the local frame into the frame of `T`.
- Bearings use `atan2(y, x)`, so forward is `0`, left is positive, and right is negative.
- Angles are wrapped to `[-pi, pi)`.
- `fov_mask(points, fov, max_range)` uses a symmetric forward field of view about bearing `0`.