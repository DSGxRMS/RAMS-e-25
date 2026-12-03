#!/usr/bin/env python3
"""
pp_lapline.py  -  ROS 2 node for the merged planner (lapline_core.py): pp_tls corridor
(remembered cones for the curvature, clothoid prediction, virtual cones, Delaunay midpoints with
weights, weighted spline) + pp_shadow_only (shadow FOV extension, remembered centreline =
"lapline").

    ros2 run pathplanning pp_lapline
    ros2 launch bringup stack_lapline.launch.py

Same interface as pp_tls: subscribes the SLAM map (eufs_msgs/ConeArrayWithCovariance) and the
odometry, publishes nav_msgs/Path on /path_points (frame "map", first pose = the car), so the
controller cannot tell the difference. Run ONE planner.

Debug: /pp/mode (std_msgs/String, JSON: planner LAPLINE, FOV axis source, cones per side in the
FOV, shadow bands, lapline size and weights) and /pp/debug_markers (lapline coloured by weight,
FOV sector, walls, predicted / virtual cones, midpoints).

Parameters (lapline.*), defaults in lapline_core.LaplineConfig:
    fov_ahead_m 3.0, fov_radius_m 11.0, fov_angle_deg 60.0, tangent_from_lapline True,
    axis_smoothing 0.8, shadow True, shadow_angle_deg 40.0, shadow_max_cones 1,
    shadow_full_when_none True, shadow_full_deg 150.0, memory_window "all", remember_prev 2,
    color_mode "auto", measure_width True, track_width_m 3.0, user_weights True,
    lapline True, publish "extend", overlap_m 1.0, replace_m 1.0, prune_clearance_m 0.6,
    horizon_m 20.0, sample_step_m 0.2, smoothing 0.4, wall_margin_m 0.75, cone_clearance_m 0.5
"""
import json
import math
import threading

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy

from eufs_msgs.msg import ConeArrayWithCovariance
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import String

try:
    from visualization_msgs.msg import Marker, MarkerArray
    _HAS_VIZ = True
except Exception:                                    # pragma: no cover
    _HAS_VIZ = False

from .lapline_core import LaplineConfig, LaplinePlanner

# ROS parameter name -> LaplineConfig field
PARAMS = {
    "fov_ahead_m": "fov_ahead", "fov_radius_m": "fov_radius", "fov_angle_deg": "fov_angle_deg",
    "tangent_from_lapline": "tangent_from_lapline", "axis_smoothing": "axis_smoothing",
    "shadow": "shadow", "shadow_angle_deg": "shadow_angle_deg",
    "shadow_full_when_none": "shadow_full_when_none", "shadow_full_deg": "shadow_full_deg",
    "shadow_max_cones": "shadow_max_cones", "memory_window": "memory_window", "remember_prev": "remember_prev",
    "measure_width": "measure_width", "track_width_m": "default_width", "use_prediction": "use_prediction",
    "use_completion": "use_completion", "user_weights": "user_weights", "smoothing": "smoothing",
    "sample_step_m": "sample_step", "wall_margin_m": "wall_margin", "min_car_dist_m": "min_car_dist",
    "max_hop_m": "max_hop", "lapline": "lapline", "overlap_m": "overlap", "replace_m": "replace",
    "prune_clearance_m": "prune_clearance", "horizon_m": "horizon", "path_hop_m": "path_hop",
    "cone_clearance_m": "cone_clearance", "publish": "publish", "anchor_car": "anchor_car",
    "prefer_lapline": "prefer_lapline", "fov_only": "fov_only",
}


def _yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class LaplineNode(Node):
    def __init__(self):
        super().__init__("pp_lapline")
        dp = self.declare_parameter
        dp("topics.odom_in", "/slam/odom")
        dp("topics.map_in", "/slam/map_cones")
        dp("topics.path_out", "/path_points")
        dp("qos.best_effort", True)
        dp("qos.depth", 50)
        dp("publish.rate_hz", 20.0)
        dp("debug.publish", True)
        dp("lapline.color_mode", "auto")
        d = LaplineConfig()
        for p, f in PARAMS.items():
            dp("lapline." + p, getattr(d, f))
        g = lambda k: self.get_parameter(k).value
        kw = {}
        for p, f in PARAMS.items():
            v, dv = g("lapline." + p), getattr(d, f)
            kw[f] = type(dv)(v) if not isinstance(dv, str) else str(v).strip().lower()
        self.cfg = LaplineConfig(**kw)
        self.planner = LaplinePlanner(self.cfg)
        self.color_mode = str(g("lapline.color_mode")).strip().lower()
        self.blue_left = {"blue_left": True, "blue_right": False}.get(self.color_mode)
        self._votes = 0
        qos = QoSProfile(history=QoSHistoryPolicy.KEEP_LAST, depth=int(g("qos.depth")),
                         reliability=QoSReliabilityPolicy.BEST_EFFORT if bool(g("qos.best_effort"))
                         else QoSReliabilityPolicy.RELIABLE, durability=QoSDurabilityPolicy.VOLATILE)
        pub_qos = QoSProfile(history=QoSHistoryPolicy.KEEP_LAST, depth=int(g("qos.depth")),
                             reliability=QoSReliabilityPolicy.BEST_EFFORT, durability=QoSDurabilityPolicy.VOLATILE)
        self.create_subscription(Odometry, str(g("topics.odom_in")), self.cb_odom, qos)
        self.create_subscription(ConeArrayWithCovariance, str(g("topics.map_in")), self.cb_map, qos)
        self.path_pub = self.create_publisher(Path, str(g("topics.path_out")), pub_qos)
        self.dbg = bool(g("debug.publish"))
        if self.dbg:
            dq = QoSProfile(history=QoSHistoryPolicy.KEEP_LAST, depth=5,
                            reliability=QoSReliabilityPolicy.BEST_EFFORT, durability=QoSDurabilityPolicy.VOLATILE)
            self.mode_pub = self.create_publisher(String, "/pp/mode", dq)
            self.marker_pub = self.create_publisher(MarkerArray, "/pp/debug_markers", dq) if _HAS_VIZ else None
        self.lock = threading.Lock()
        self.car = None
        self.new = {"blue": [], "yellow": []}
        self.n_tick = 0
        self.create_timer(1.0 / max(float(g("publish.rate_hz")), 1e-6), self._tick)
        c = self.cfg
        self.get_logger().info(
            f"lapline planner: FOV origin {c.fov_ahead} m ahead, radius {c.fov_radius} m, {c.fov_angle_deg} deg, "
            f"shadow +{c.shadow_angle_deg} deg when a side has <= {c.shadow_max_cones} cone; walls from "
            f"{c.memory_window} memory ({c.remember_prev} remembered cones before the first visible); "
            f"lapline overlap {c.overlap} m, replace {c.replace} m; path {c.horizon} m")

    def cb_odom(self, m):
        p = m.pose.pose
        with self.lock:
            self.car = (float(p.position.x), float(p.position.y), _yaw(p.orientation))

    def cb_map(self, m):
        xy = lambda arr: [(c.point.x, c.point.y) for c in arr]
        with self.lock:                     # the SLAM map message is the whole local map: keep the latest
            self.new = {"blue": xy(m.blue_cones), "yellow": xy(m.yellow_cones)}

    def _update_colour_side(self, car, blue, yellow):
        """pp_tls: blue left or right, from the cones 0-15 m ahead; latched after 5 agreeing
        frames, flipped only after 40 agreeing frames the other way (then the planner restarts)"""
        if self.color_mode in ("blue_left", "blue_right"):
            return
        c, s_ = math.cos(car[2]), math.sin(car[2])

        def lateral(cones):
            out = []
            for px, py in cones:
                dx, dy = px - car[0], py - car[1]
                fwd, lat = c * dx + s_ * dy, -s_ * dx + c * dy
                if 0.0 < fwd < 15.0 and abs(lat) < 8.0:
                    out.append(lat)
            return out
        lb, ly = lateral(blue), lateral(yellow)
        if len(lb) < 2 or len(ly) < 2:
            return
        vote = float(np.mean(lb)) > float(np.mean(ly))
        if self.blue_left is None:
            self._votes += 1 if vote else -1
            if abs(self._votes) >= 5:
                self.blue_left, self._votes = self._votes > 0, 0
                self.get_logger().info("lapline colours: BLUE is on the " + ("LEFT" if self.blue_left else "RIGHT"))
        elif vote != self.blue_left:
            self._votes += 1
            if self._votes >= 40:
                self.blue_left, self._votes = vote, 0
                self.planner = LaplinePlanner(self.cfg)
                self.get_logger().warn("lapline colours flipped: BLUE is now on the " + ("LEFT" if vote else "RIGHT"))
        else:
            self._votes = 0

    def _tick(self):
        with self.lock:
            car, new = self.car, self.new
            self.new = {"blue": [], "yellow": []}
        if car is None:
            return
        if new["blue"] or new["yellow"]:
            self.last_map = new
        m = getattr(self, "last_map", None)
        path = np.zeros((0, 2))
        if m is not None:
            self._update_colour_side(car, m["blue"], m["yellow"])
            if self.blue_left is not None:
                left, right = (m["blue"], m["yellow"]) if self.blue_left else (m["yellow"], m["blue"])
                try:
                    path = self.planner.plan(left, right, car[:2], (math.cos(car[2]), math.sin(car[2])))
                except Exception as exc:                       # never kill the node
                    self.get_logger().error(f"lapline planner failed: {exc!r}", throttle_duration_sec=2.0)
                    path = np.zeros((0, 2))
        self._publish(car, path)
        self.n_tick += 1
        if self.dbg and self.n_tick % 2 == 0:
            self._publish_debug(car)

    def _publish(self, car, path):
        msg = Path()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "map"
        pts = [tuple(car[:2])] + [tuple(p) for p in np.asarray(path).reshape(-1, 2)]
        if len(pts) < 2:
            pts = []                                            # no path: empty message, as pp_tls
        for x, y in pts:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = float(x), float(y), 0.0
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self.path_pub.publish(msg)

    def _publish_debug(self, car):
        s = String()
        info = self.planner.info()
        info["blue_left"] = self.blue_left
        info["mode"] = "LAPLINE"
        info["left"] = None if self.blue_left is None else ("BLUE" if self.blue_left else "YELLOW")
        f = self.planner.fov_state
        if f.get("origin") is not None:
            info["fov"] = dict(origin=[float(v) for v in f["origin"]], axis=[float(v) for v in f["axis"]],
                               radius=self.cfg.fov_radius, angle=self.cfg.fov_angle_deg,
                               bands=[list(map(float, b)) for b in f.get("bands", [])])
        s.data = json.dumps(info)
        self.mode_pub.publish(s)
        if self.marker_pub is None:
            return
        pl, d = self.planner, self.planner.debug
        stamp = self.get_clock().now().to_msg()
        arr = MarkerArray()
        clr = Marker(); clr.header.frame_id = "map"; clr.header.stamp = stamp; clr.action = Marker.DELETEALL
        arr.markers.append(clr)

        def mk(ns, i, typ, scale, rgba):
            m = Marker(); m.header.frame_id = "map"; m.header.stamp = stamp; m.ns = ns; m.id = i
            m.type = typ; m.action = Marker.ADD; m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = scale
            m.color.r, m.color.g, m.color.b, m.color.a = rgba
            return m

        def pts(m, P):
            for x, y in np.asarray(P).reshape(-1, 2):
                q = Point(); q.x, q.y = float(x), float(y); m.points.append(q)
        # names as the bird view reads them (birdview.py / birdview_lapline.py key on the namespace)
        for i, (name, wv) in enumerate((("lapline_10", 1.0), ("lapline_08", 0.8), ("lapline_06", 0.6), ("lapline_03", 0.3))):
            P = pl.lap[np.isclose(pl.lap_w, wv)]
            if len(P):
                m = mk(name, i, Marker.POINTS, 0.12, (0.2, 0.9, 0.3, 0.9))
                pts(m, P)
                arr.markers.append(m)
        for i, (name, key, typ) in enumerate((("left_wall", "left", Marker.LINE_STRIP), ("right_wall", "right", Marker.LINE_STRIP),
                                              ("prev_cones", None, Marker.SPHERE_LIST), ("shadow_cones", "shadow_cones", Marker.SPHERE_LIST),
                                              ("predicted", None, Marker.SPHERE_LIST), ("virtual", None, Marker.SPHERE_LIST),
                                              ("midpoints", "mids", Marker.SPHERE_LIST), ("centreline", "centreline", Marker.LINE_STRIP))):
            if name == "prev_cones":
                v = np.vstack([np.asarray(d.get("left_prev", np.zeros((0, 2)))).reshape(-1, 2),
                               np.asarray(d.get("right_prev", np.zeros((0, 2)))).reshape(-1, 2)])
            elif name == "predicted":
                v = np.vstack([np.asarray(d.get("left_pred", np.zeros((0, 2)))).reshape(-1, 2),
                               np.asarray(d.get("right_pred", np.zeros((0, 2)))).reshape(-1, 2)])
            elif name == "virtual":
                v = np.vstack([np.asarray(d.get("virt_blue", np.zeros((0, 2)))).reshape(-1, 2),
                               np.asarray(d.get("virt_yellow", np.zeros((0, 2)))).reshape(-1, 2)])
            else:
                v = d.get(key)
            if v is not None and len(v):
                m = mk(name, 10 + i, typ, 0.2, (0.9, 0.9, 0.9, 0.9))
                pts(m, v)
                arr.markers.append(m)
        for i, name in enumerate(("blue", "yellow")):                 # cones the planner remembers (FOV only)
            P = pl.mem[name]
            if len(P):
                m = mk("mem_" + name, 40 + i, Marker.POINTS, 0.15, (1.0, 1.0, 1.0, 1.0))
                pts(m, P)
                arr.markers.append(m)
        mw = d.get("weights")
        if mw is not None and len(mw) and d.get("mids") is not None:
            for i, (name, wv) in enumerate((("mid_10", 1.0), ("mid_08", 0.8), ("mid_06", 0.6), ("mid_03", 0.3))):
                P = np.asarray(d["mids"]).reshape(-1, 2)[np.isclose(mw, wv)]
                if len(P):
                    m = mk(name, 30 + i, Marker.SPHERE_LIST, 0.2, (0.0, 0.9, 0.9, 1.0))
                    pts(m, P)
                    arr.markers.append(m)
        self.marker_pub.publish(arr)


def main():
    rclpy.init()
    node = LaplineNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
