"""
constellation_store.py — per-frame constellation figures (no ROS dependency)

A *figure* is everything the connector produced for one lidar frame:

    cones   (kind 0)  physical cones with persistent ids
    routes  (kind 1)  constellation points: the connector's cone-to-cone paths, resampled at a fixed
                      arc-length spacing, each carrying the unit normal of its segment

The two kinds live in separate arrays on purpose. Only kind-0 data can ever reach `LandmarkMap`;
route points are used as extra ICP correspondences and nothing else, so they cannot be born into
the map as cones.

Frames are stored by frame number (the connector writes one snapshot file per frame, see
slam_core.write_figure), so a figure can never be paired with another frame's pose or cones.

Geometry conventions
  * a Figure keeps its points in the BODY frame of `fig.pose` (the graph pose the connector used);
  * `fig.pose` is the pose that places it in the world. It starts as the ESEKF prior and is replaced
    by the ESEKF posterior (scan-match corrected) once /esekf/update_result arrives;
  * per-hypothesis route sets are converted to the same body frame when the figure is built.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

KIND_CONE = 0
KIND_ROUTE = 1

_EMPTY2 = np.empty((0, 2))


def _rot(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])


def to_world(points, pose) -> np.ndarray:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    return pts @ _rot(float(pose[2])).T + np.asarray(pose[:2], dtype=float)


def to_local(points, pose) -> np.ndarray:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    return (pts - np.asarray(pose[:2], dtype=float)) @ _rot(float(pose[2]))


def resample_route(path, spacing: float = 0.2):
    """
    Interior points of a polyline at (about) fixed arc-length spacing, with segment unit normals.
    The two endpoints are cones and are NOT returned (they belong to kind 0).
    Returns (pts (m,2), normals (m,2)).
    """
    P = np.asarray(path, dtype=float).reshape(-1, 2)
    if len(P) < 2:
        return _EMPTY2.copy(), _EMPTY2.copy()
    seg = np.diff(P, axis=0)
    length = np.hypot(seg[:, 0], seg[:, 1])
    ok = length > 1e-9
    if not ok.any():
        return _EMPTY2.copy(), _EMPTY2.copy()
    seg, length, start = seg[ok], length[ok], P[:-1][ok]
    cum = np.concatenate([[0.0], np.cumsum(length)])
    total = float(cum[-1])
    n_intervals = int(round(total / max(spacing, 1e-3)))
    if n_intervals < 2:
        return _EMPTY2.copy(), _EMPTY2.copy()
    s = np.arange(1, n_intervals) * total / n_intervals
    idx = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(length) - 1)
    frac = (s - cum[idx]) / length[idx]
    pts = start[idx] + frac[:, None] * seg[idx]
    nrm = np.column_stack([-seg[idx, 1], seg[idx, 0]]) / length[idx, None]
    return pts, nrm


@dataclass
class Figure:
    frame: int
    pose: np.ndarray                      # (3,) world pose that places the body-frame geometry
    cone_ids: np.ndarray                  # (n,)            kind 0
    cones: np.ndarray                     # (n,2) body
    route_pts: np.ndarray                 # (m,2) body      kind 1  (main graph)
    route_nrm: np.ndarray                 # (m,2) body
    route_edge: np.ndarray                # (m,2) int  cone-id pair each route point belongs to
    variants: dict = field(default_factory=dict)   # hypothesis index -> (pts, nrm, edge), body frame
    posterior: bool = False
    t: float = math.nan

    # ------------------------------------------------------------- queries
    def route_body(self, index: Optional[int] = None):
        """Route points (body frame) of hypothesis `index`, or of the main graph if it has none."""
        if index is not None and index in self.variants:
            pts, nrm, _ = self.variants[index]
            return pts, nrm
        return self.route_pts, self.route_nrm

    def route_world(self, index: Optional[int] = None):
        pts, nrm = self.route_body(index)
        if len(pts) == 0:
            return _EMPTY2.copy(), _EMPTY2.copy()
        return to_world(pts, self.pose), nrm @ _rot(float(self.pose[2])).T

    def all_route_world(self):
        """Main-graph + every hypothesis route set, placed with the current pose (not deduplicated)."""
        pts, nrm = [], []
        for index in [None] + sorted(self.variants):
            p, n = self.route_world(index)
            if len(p):
                pts.append(p)
                nrm.append(n)
        if not pts:
            return _EMPTY2.copy(), _EMPTY2.copy()
        return np.vstack(pts), np.vstack(nrm)

    def set_posterior(self, pose) -> None:
        self.pose = np.asarray(pose, dtype=float).reshape(3).copy()
        self.posterior = True


def _route_set(routes, spacing, convert=None):
    """routes: [{'edge': [a, b], 'path': [[x, y], ...]}] -> stacked (pts, nrm, edge)."""
    pts, nrm, edge = [], [], []
    for route in routes:
        path = np.asarray(route.get("path", []), dtype=float).reshape(-1, 2)
        if len(path) < 2:
            continue
        if convert is not None:
            path = convert(path)
        p, n = resample_route(path, spacing)
        if len(p) == 0:
            continue
        a, b = route.get("edge", [-1, -1])
        pts.append(p)
        nrm.append(n)
        edge.append(np.tile([int(a), int(b)], (len(p), 1)))
    if not pts:
        return _EMPTY2.copy(), _EMPTY2.copy(), np.empty((0, 2), dtype=int)
    return np.vstack(pts), np.vstack(nrm), np.vstack(edge)


def figure_from_payload(payload: dict, spacing: float = 0.2, t: float = math.nan) -> Optional[Figure]:
    """
    Build a Figure from the connector's per-frame snapshot:
      {frame, graph_pose, cones: [[id,x,y]..], routes: [{edge, path}..],
       hypotheses: [{index, pose, cones, routes}..]}
    Main-graph geometry is already in the body frame of `graph_pose`. Hypothesis geometry is in the
    frame of that hypothesis' pose and is converted back to the graph body frame here.
    """
    if not payload or payload.get("graph_pose") is None:
        return None
    graph_pose = np.asarray(payload["graph_pose"], dtype=float).reshape(3)
    cones = np.asarray(payload.get("cones", []), dtype=float).reshape(-1, 3)
    pts, nrm, edge = _route_set(payload.get("routes", []), spacing)

    variants = {}
    for item in payload.get("hypotheses", []):
        hyp_pose = item.get("pose")
        if hyp_pose is None:
            continue
        hyp_pose = np.asarray(hyp_pose, dtype=float).reshape(3)

        def to_body(path, _h=hyp_pose, _g=graph_pose):
            return to_local(to_world(path, _h), _g)

        v = _route_set(item.get("routes", []), spacing, convert=to_body)
        if len(v[0]):
            variants[int(item["index"])] = v

    return Figure(
        frame=int(payload["frame"]),
        pose=graph_pose.copy(),
        cone_ids=cones[:, 0].astype(int) if len(cones) else np.empty(0, dtype=int),
        cones=cones[:, 1:3].copy() if len(cones) else _EMPTY2.copy(),
        route_pts=pts, route_nrm=nrm, route_edge=edge,
        variants=variants, posterior=False, t=t,
    )


class FigureStore:
    """Ring buffer of recent figures keyed by frame number."""

    def __init__(self, max_frames: int = 40, dedupe: float = 0.08):
        self.max_frames = int(max_frames)
        self.dedupe = float(dedupe)
        self._figs: "OrderedDict[int, Figure]" = OrderedDict()

    def __len__(self) -> int:
        return len(self._figs)

    def add(self, fig: Figure) -> None:
        self._figs[fig.frame] = fig
        self._figs.move_to_end(fig.frame)
        while len(self._figs) > self.max_frames:
            self._figs.popitem(last=False)

    def get(self, frame: int) -> Optional[Figure]:
        return self._figs.get(int(frame))

    def set_posterior(self, frame: int, pose) -> bool:
        fig = self._figs.get(int(frame))
        if fig is None:
            return False
        fig.set_posterior(pose)
        return True

    def route_target(self, exclude_frame: int, last_n: int = 12, only_posterior: bool = True,
                     near=None, radius: float = 30.0, max_points: int = 4000):
        """
        Route points of EARLIER frames placed in the world, as an ICP target.

        * the current frame is always excluded (a frame never matches itself)
        * with only_posterior=True, figures still placed by the ESEKF prior are skipped: they carry
          odometry drift, not a scan-match correction
        * main-graph and hypothesis route sets are merged and de-duplicated on a voxel grid
          (latest frame wins), so near-identical copies do not count several times
        Returns (pts (N,2), normals (N,2), source_frame (N,)).
        """
        pts, nrm, frm = [], [], []
        figs = [f for f in self._figs.values()
                if f.frame < int(exclude_frame) and (f.posterior or not only_posterior)]
        for fig in figs[-int(last_n):]:
            p, n = fig.all_route_world()
            if len(p) == 0:
                continue
            pts.append(p)
            nrm.append(n)
            frm.append(np.full(len(p), fig.frame, dtype=int))
        if not pts:
            return _EMPTY2.copy(), _EMPTY2.copy(), np.empty(0, dtype=int)
        pts, nrm, frm = np.vstack(pts), np.vstack(nrm), np.concatenate(frm)

        if near is not None:
            keep = np.hypot(pts[:, 0] - near[0], pts[:, 1] - near[1]) <= radius
            pts, nrm, frm = pts[keep], nrm[keep], frm[keep]
            if len(pts) == 0:
                return _EMPTY2.copy(), _EMPTY2.copy(), np.empty(0, dtype=int)

        # voxel de-duplication, keeping the most recent frame's point in each cell
        cell = np.floor(pts / max(self.dedupe, 1e-3)).astype(np.int64)
        order = np.argsort(frm, kind="stable")[::-1]          # newest first
        _, first = np.unique(cell[order], axis=0, return_index=True)
        pick = order[np.sort(first)]
        pts, nrm, frm = pts[pick], nrm[pick], frm[pick]

        if len(pts) > max_points:
            sel = np.linspace(0, len(pts) - 1, max_points).astype(int)
            pts, nrm, frm = pts[sel], nrm[sel], frm[sel]
        return pts, nrm, frm
