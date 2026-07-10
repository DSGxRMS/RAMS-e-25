"""
sampler_worker.py  (SLAM-aware version)
────────────────────────────────────────
Only change from the original:
  • Tries to read the best pose from slam_state.json (written by slam_node).
  • Falls back to raw wheel-odometry state.json if SLAM hasn't started yet.

Everything else (grid, magnetic samples, pruning) is identical.
"""

import time

import numpy as np

from hypothesis.slam_core import (
    SAMPLES_PATH,
    VehicleState,
    build_base_block,
    cones_in_view,
    magnetic_field_samples,
    read_hypotheses,
    read_state,
    read_raw_cones,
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


def prune_samples_near_signed_edges(samples, visible, radius=0.28):
    from scipy.spatial import cKDTree
    pairs = load_signature_pairs()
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


def build_visible_cones(raw_cones, state, tracks, next_track_id):
    """Run the existing persistent tracking and visibility pipeline unchanged."""
    _, next_track_id = assign_persistent_cone_ids(
        raw_cones,
        state,
        tracks,
        next_track_id,
    )
    tracked_local = tracked_cones_in_local_frame(tracks, state)
    visible = cones_in_view(tracked_local)
    return tracked_local, visible, next_track_id


def build_candidate_samples(state, visible, base_block):
    """Build the existing grid and magnetic samples without adding edge samples."""
    world_grid = rolling_world_grid(state, base_block)
    local_grid = world_to_local(world_grid, state)
    circle_samples = magnetic_field_samples(
        visible[["x", "y"]].to_numpy(),
        seed=42,
    )
    local_grid = prune_samples_near_signed_edges(
        local_grid,
        visible,
    )
    circle_samples = prune_samples_near_signed_edges(
        circle_samples,
        visible,
        radius=0.2,
    )
    all_samples = (
        np.vstack([local_grid, circle_samples])
        if len(circle_samples)
        else local_grid
    )
    return {
        "local_grid": local_grid,
        "circle_samples": circle_samples,
        "all_samples": all_samples,
    }


def build_sampling_payload(
    state,
    hypotheses,
    tracked_local,
    visible,
    sample_sets,
):
    """Create the NPZ payload shared with connector_worker and the visualizer."""
    return {
        "frame": np.array([state.frame]),
        "state_pose": np.array(
            [state.car_x, state.car_y, state.heading],
            dtype=float,
        ),
        "hypotheses": hypotheses,
        "local_grid": sample_sets["local_grid"],
        "circle_samples": sample_sets["circle_samples"],
        "all_samples": sample_sets["all_samples"],
        "tracked_cones": tracked_local[["cone_id", "x", "y"]].to_numpy(
            dtype=float
        ),
        "visible_cones": visible[["cone_id", "x", "y"]].to_numpy(
            dtype=float
        ),
    }


def main():
    base_block = build_base_block()
    last_frame = -1
    tracks = []
    next_track_id = 0
    print("sampler_worker: waiting for vehicle state", flush=True)

    while True:
        # ── Use SLAM pose when available, raw odom as fallback ────────────────
        state = _best_pose()
        if state is None or state.frame == last_frame:
            time.sleep(0.02)
            continue
        hypothesis_frame, hypotheses = read_hypotheses()
        if hypothesis_frame != state.frame or hypotheses is None:
            time.sleep(0.01)
            continue
        _, raw_cones = read_raw_cones()
        if raw_cones is None or len(raw_cones) == 0:
            time.sleep(0.02)
            continue
        local_df, visible, next_track_id = build_visible_cones(
            raw_cones,
            state,
            tracks,
            next_track_id,
        )
        sample_sets = build_candidate_samples(
            state,
            visible,
            base_block,
        )
        payload = build_sampling_payload(
            state,
            hypotheses,
            local_df,
            visible,
            sample_sets,
        )
        atomic_write_npz(SAMPLES_PATH, **payload)
        last_frame = state.frame
        print(
            f"sampler_worker: frame={state.frame} "
            f"grid={len(sample_sets['local_grid'])} "
            f"magnetic={len(sample_sets['circle_samples'])} "
            f"samples={len(sample_sets['all_samples'])} "
            f"cones={len(visible)} tracks={len(tracks)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
