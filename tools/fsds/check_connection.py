"""First contact with a running FSDS: RPC, referee cones (colour codes, count), conventions. Does not drive the car.

Checks: ping; car state / IMU / GSS readable; referee cone colours; the converted cones near the start lie at
~±(1.5..2.5) m lateral with blue on the LEFT (y > 0) and yellow on the RIGHT, as the runner assumes.
"""
import collections
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fsds_rpc import FsdsClient, pose_from_state  # noqa: E402
from run_fsds import FSDS_TO_CLASS, referee_cones  # noqa: E402

cli = FsdsClient()
print("ping:", cli.ping())
st, imu, gss, ref = cli.car_state(), cli.imu(), cli.gss(), cli.referee()
print("car pose (x, y_left, yaw_deg):", [round(v, 3) for v in pose_from_state(st)[:2]], round(math.degrees(pose_from_state(st)[2]), 2))
print("imu keys:", sorted(imu)[:6], "| gyro z:", imu["angular_velocity"]["z_val"], "| imu t:", imu["time_stamp"])
print("gss velocity:", {k: round(v, 3) for k, v in gss["linear_velocity"].items()})
raw = collections.Counter(int(c.get("color", -1)) for c in ref.get("cones", []))
print("referee: initial_position", ref.get("initial_position"), "| raw colour codes -> count", dict(raw))
xy, cls = referee_cones(ref, (ref["initial_position"]["x"], ref["initial_position"]["y"]))
near = np.hypot(xy[:, 0], xy[:, 1]) < 8
for c in sorted(set(cls[near])):
    m = near & (cls == c)
    print(f"  class {c} ({ {0: 'yellow', 1: 'blue', 2: 'orange', 3: 'large orange'}.get(c, '?') }): "
          f"{m.sum()} cones within 8 m, mean lateral y = {xy[m, 1].mean():+.2f} m")
blue_left = xy[near & (cls == 1), 1].mean() > 0 if (near & (cls == 1)).any() else None
print("blue on the left (expected True):", blue_left, "| mapping FSDS->class used:", FSDS_TO_CLASS)
cli.close()
