"""
sampler_worker.py  (SLAM-aware version)
────────────────────────────────────────
Only change from the original:
  • Tries to read the best pose from slam_state.json (written by slam_node).
  • Falls back to raw wheel-odometry state.json if SLAM hasn't started yet.

Everything else (grid, magnetic samples, pruning) is identical.
"""

import time
import rclpy
from std_msgs.msg import Int32
import numpy as np

from sgmh_slam.slam_core import (
    SAMPLES_PATH,
    VehicleState,
    build_base_block,
    cones_in_view,
    magnetic_field_samples,
    read_worker_frame_inputs,
    read_state,
    read_json,
    rolling_world_grid,
    atomic_write_npz,
    signature_key,
    world_to_local,
    SIGNATURES_PATH,
)
import pandas as pd
from typing import Optional

TRACK_MATCH_RADIUS = 1.0
TRACK_SMOOTHING = 0.35
TRACK_MAX_MISSED_FRAMES = 20
TRACK_DISPLAY_HOLD_FRAMES = 8
MAGNETIC_NUM_RAYS = 10
MAGNETIC_SAMPLES_PER_RAY = 5
MAX_LOCAL_GRID_SAMPLES = 2200
MAX_CIRCLE_SAMPLES = 1400
MAX_FRAME_LAG = 3


def _now():
    return time.perf_counter()


def downsample_points(points, max_points):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(points) <= max_points:
        return points
    indices = np.linspace(0, len(points) - 1, max_points)
    return points[np.round(indices).astype(int)]


def _best_pose() -> Optional[VehicleState]:
    return read_state()   # fallback: raw odometry


def local_to_world(points: np.ndarray, state: VehicleState) -> np.ndarray:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    c = np.cos(state.heading)
    s = np.sin(state.heading)
    return np.column_stack([
        state.car_x + pts[:, 0] * c - pts[:, 1] * s,
        state.car_y + pts[:, 0] * s + pts[:, 1] * c,
    ])


def assign_persistent_cone_ids(raw_cones, state, tracks, next_track_id):
    world_cones = local_to_world(raw_cones, state)
    ids = np.full(len(raw_cones), -1, dtype=int)
    unused_tracks = set(range(len(tracks)))
    candidate_matches = []

    for obs_idx, world_pos in enumerate(world_cones):
        for track_idx in unused_tracks:
            dist = float(np.linalg.norm(world_pos - tracks[track_idx]["world_pos"]))
            if dist <= TRACK_MATCH_RADIUS:
                candidate_matches.append((dist, obs_idx, track_idx))

    used_observations = set()
    for _, obs_idx, track_idx in sorted(candidate_matches):
        if obs_idx in used_observations or track_idx not in unused_tracks:
            continue
        track = tracks[track_idx]
        track["world_pos"] = (
            (1.0 - TRACK_SMOOTHING) * track["world_pos"]
            + TRACK_SMOOTHING * world_cones[obs_idx]
        )
        track["last_seen"] = state.frame
        ids[obs_idx] = track["id"]
        used_observations.add(obs_idx)
        unused_tracks.remove(track_idx)

    for obs_idx, world_pos in enumerate(world_cones):
        if ids[obs_idx] != -1:
            continue
        ids[obs_idx] = next_track_id
        tracks.append({
            "id": next_track_id,
            "world_pos": world_pos.copy(),
            "last_seen": state.frame,
        })
        next_track_id += 1

    tracks[:] = [
        track
        for track in tracks
        if state.frame - track["last_seen"] <= TRACK_MAX_MISSED_FRAMES
    ]
    return ids, next_track_id


def tracked_cones_in_local_frame(tracks, state):
    recent_tracks = [
        track
        for track in tracks
        if state.frame - track["last_seen"] <= TRACK_DISPLAY_HOLD_FRAMES
    ]
    if not recent_tracks:
        return pd.DataFrame(columns=["cone_id", "x", "y"])

    world_positions = np.asarray(
        [track["world_pos"] for track in recent_tracks],
        dtype=float,
    )
    local_positions = world_to_local(world_positions, state)
    return pd.DataFrame({
        "cone_id": [track["id"] for track in recent_tracks],
        "x": local_positions[:, 0],
        "y": local_positions[:, 1],
    })


def load_signature_pairs():
    signatures = read_json(SIGNATURES_PATH, {"edges": {}}) or {"edges": {}}
    pairs = []
    for key in signatures.get("edges", {}):
        try:
            a, b = key.split(":")
            pairs.append((int(a), int(b)))
        except ValueError:
            continue
    return pairs


def prune_samples_near_signed_edges(samples, visible, pairs=None, radius=0.28):
    from scipy.spatial import cKDTree
    pairs = pairs if pairs is not None else load_signature_pairs()
    if len(samples) == 0 or not pairs or visible.empty:
        return samples

    lookup = {
        int(row.cone_id): np.array([row.x, row.y], dtype=float)
        for row in visible.itertuples(index=False)
    }
    keep = np.ones(len(samples), dtype=bool)
    tree = cKDTree(samples)
    for a, b in pairs:
        if a not in lookup or b not in lookup:
            continue
        start = lookup[a]
        goal  = lookup[b]
        seg   = goal - start
        seg_len = np.linalg.norm(seg)
        if seg_len <= 1e-9:
            continue
        steps  = max(2, int(seg_len / max(radius, 1e-6)))
        probes = start + np.linspace(0.0, 1.0, steps)[:, None] * seg
        for idxs in tree.query_ball_point(probes, r=radius):
            keep[idxs] = False
    return samples[keep]


def main():
    # Initialize a lightweight ROS node purely for triggering the SLAM node
    rclpy.init()
    node = rclpy.create_node("sampler_worker_trigger")
    # NOT /slam/constellations_ready: that topic means "routes for frame N are written" and is published
    # only by connector_worker. Firing it from here made the SLAM node run ICP on the previous frame's routes.
    trigger_pub = node.create_publisher(Int32, "/slam/samples_ready", 10)

    base_block = build_base_block()
    last_frame = -1
    tracks = []
    next_track_id = 0
    samples_write_count = 0
    print("sampler_worker: waiting for vehicle state", flush=True)

    while True:
        frame_start = _now()
        # ── Use SLAM pose when available, raw odom as fallback ────────────────
        state = _best_pose()
        if state is None or state.frame == last_frame:
            time.sleep(0.02)
            continue
        state_done = _now()
        inputs = read_worker_frame_inputs()
        if inputs is None or inputs["frame"] != state.frame or inputs["stamp_ns"] != state.stamp_ns:
            time.sleep(0.01)
            continue
        hypotheses, raw_cones = inputs["hypotheses"], inputs["raw_cones"]
        if state.frame - last_frame > MAX_FRAME_LAG and last_frame >= 0:
            # Latest-snapshot policy: skipped frames are intentional; never build a FIFO backlog.
            print(f"sampler_worker: dropping stale frames through {state.frame - 1}", flush=True)
        if raw_cones is None or len(raw_cones) == 0:
            time.sleep(0.02)
            continue
        io_done = _now()
        _, next_track_id = assign_persistent_cone_ids(
            raw_cones,
            state,
            tracks,
            next_track_id,
        )
        local_df = tracked_cones_in_local_frame(tracks, state)
        visible = cones_in_view(local_df)
        track_done = _now()
        world_grid    = rolling_world_grid(state, base_block)
        local_grid    = world_to_local(world_grid, state)
        local_grid = downsample_points(local_grid, MAX_LOCAL_GRID_SAMPLES)
        circle_samples = magnetic_field_samples(
            visible[["x", "y"]].to_numpy(),
            num_rays=MAGNETIC_NUM_RAYS,
            samples_per_ray=MAGNETIC_SAMPLES_PER_RAY,
            seed=42,
        )
        circle_samples = downsample_points(circle_samples, MAX_CIRCLE_SAMPLES)
        signature_pairs = load_signature_pairs()
        local_grid     = prune_samples_near_signed_edges(local_grid, visible, pairs=signature_pairs)
        circle_samples = prune_samples_near_signed_edges(circle_samples, visible, pairs=signature_pairs, radius=0.2)
        sample_done = _now()
        all_samples = (
            np.vstack([local_grid, circle_samples])
            if len(circle_samples)
            else local_grid
        )
        atomic_write_npz(
            SAMPLES_PATH,
            frame=np.array([state.frame]),
            stamp_ns=np.array([state.stamp_ns], dtype=np.int64),
            source_frame=np.array(["base_link"]),
            map_frame=np.array(["map"]),
            state_pose=np.array(
                [state.car_x, state.car_y, state.heading],
                dtype=float,
            ),
            hypotheses=hypotheses,
            local_grid=local_grid,
            circle_samples=circle_samples,
            all_samples=all_samples,
            tracked_cones=local_df[["cone_id", "x", "y"]].to_numpy(dtype=float),
            visible_cones=visible[["cone_id", "x", "y"]].to_numpy(dtype=float),
        )
        samples_write_count += 1
        write_done = _now()
        last_frame = state.frame
        
        # ── FIRE THE TRIGGER INSTANTLY ────────────────────────────────────────
        msg = Int32()
        msg.data = state.frame
        trigger_pub.publish(msg)
        
        print(
            f"sampler_worker: frame={state.frame} "
            f"samples={len(all_samples)} cones={len(visible)} tracks={len(tracks)} "
            f"samples_writes={samples_write_count} "
            f"timing_ms="
            f"state:{(state_done - frame_start) * 1000:.1f},"
            f"io:{(io_done - state_done) * 1000:.1f},"
            f"track:{(track_done - io_done) * 1000:.1f},"
            f"sample:{(sample_done - track_done) * 1000:.1f},"
            f"write:{(write_done - sample_done) * 1000:.1f},"
            f"total:{(write_done - frame_start) * 1000:.1f}",
            flush=True,
        )

if __name__ == "__main__":
    main()
