"""Minimal FSDS / AirSim msgpack-RPC client (localhost only; no tornado / msgpack-rpc-python needed).

Wire format (rpclib): request [0, msgid, method, params] -> response [1, msgid, error, result].
FSDS serialises AirSim structs as maps of field name -> value (Vector3r = {x_val, y_val, z_val}, Quaternionr =
{w_val, x_val, y_val, z_val}). Vehicle kinematics and IMU: x forward, y LEFT, z up (yaw CCW), metres. The referee
cone list is in Unreal centimetres with y to the RIGHT relative to the map origin (converted in referee_cones()).
"""
from __future__ import annotations

import math
import socket
import threading

import msgpack

VEHICLE = "FSCar"


class FsdsClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 41451, timeout: float = 5.0):
        if host not in ("127.0.0.1", "localhost"):
            raise ValueError("FSDS link is local only")
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.unpacker = msgpack.Unpacker(raw=False, strict_map_key=False)
        self.msgid = 0
        self.lock = threading.Lock()

    def call(self, method: str, *params):
        with self.lock:
            self.msgid += 1
            mid = self.msgid
            self.sock.sendall(msgpack.packb([0, mid, method, list(params)], use_bin_type=True))
            while True:
                for msg in self.unpacker:
                    if msg[0] == 1 and msg[1] == mid:
                        if msg[2] is not None:
                            raise RuntimeError(f"FSDS RPC error in {method}: {msg[2]}")
                        return msg[3]
                data = self.sock.recv(1 << 16)
                if not data:
                    raise ConnectionError("FSDS closed the connection")
                self.unpacker.feed(data)

    # ---------------------------------------------------------------- API
    def ping(self):
        return self.call("ping")

    def enable_api_control(self, on: bool = True):
        return self.call("enableApiControl", bool(on), VEHICLE)

    def car_state(self):
        return self.call("getCarState", VEHICLE)

    def imu(self):
        return self.call("getImuData", "Imu", VEHICLE)

    def gss(self):
        return self.call("getGroundSpeedSensorData", VEHICLE)

    def referee(self):
        return self.call("getRefereeState")

    def set_controls(self, throttle: float, steering: float, brake: float = 0.0):
        c = {"throttle": float(throttle), "steering": float(steering), "brake": float(brake), "handbrake": False,
             "is_manual_gear": False, "manual_gear": 0, "gear_immediate": True}
        return self.call("setCarControls", c, VEHICLE)

    def reset(self):
        return self.call("reset")

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


def yaw_from_quat(q) -> float:
    """Yaw of the FSDS vehicle quaternion. FSDS reports vehicle kinematics (and the IMU) in a right-handed frame with
    x forward, y LEFT, z up (yaw counter-clockwise), i.e. already the SGMH convention. Verified in FSDS v2.2: under
    positive steering (a right turn) the reported y and yaw both decrease. Only the referee cones are in Unreal
    centimetres with y to the right (see run_fsds.referee_cones)."""
    w, x, y, z = q["w_val"], q["x_val"], q["y_val"], q["z_val"]
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def pose_from_state(state) -> tuple:
    """(x, y_left, yaw_ccw) in metres/radians, straight from the FSDS vehicle kinematics."""
    k = state["kinematics_estimated"]
    return k["position"]["x_val"], k["position"]["y_val"], yaw_from_quat(k["orientation"])
