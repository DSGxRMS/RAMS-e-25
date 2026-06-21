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

from recorder.slam_core import (
    SAMPLES_PATH,
    VehicleState,
    build_base_block,
    cones_in_view,
    magnetic_field_samples,
    read_state,
    read_json,
    rolling_world_grid,
    atomic_write_npz,
    signature_key,
    world_to_local,
    CONE_OBS_PATH,
    SIGNATURES_PATH,
    # ── new imports from slam_core additions ──
    read_slam_state,
    SLAM_STATE_PATH,
)

from typing import Optional

def _best_pose() -> Optional[VehicleState]:
    """
    Return the SLAM best-pose estimate when available,
    otherwise fall back to raw wheel odometry.
    """
    slam = read_slam_state()
    if slam is not None:
        return VehicleState(
            frame=int(slam["frame"]),
            car_x=float(slam["best_x"]),
            car_y=float(slam["best_y"]),
            heading=float(slam["best_theta"]),
        )
    return read_state()   # fallback: raw odometry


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

def read_cone_obs():
    try:
        with np.load(CONE_OBS_PATH, allow_pickle=False) as data:
            return data["cones"].copy()
    except (FileNotFoundError, OSError, ValueError):
        return None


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


def main():
    base_block = build_base_block()
    last_frame = -1
    print("sampler_worker: waiting for vehicle state")

    while True:
        # ── Use SLAM pose when available, raw odom as fallback ────────────────
        state = _best_pose()
        if state is None or state.frame == last_frame:
            time.sleep(0.02)
            continue

        raw_cones = read_cone_obs()
        if raw_cones is None or len(raw_cones) == 0:
            time.sleep(0.02)
            continue
        cone_ids  = np.arange(len(raw_cones))
        local_df  = pd.DataFrame({
            "cone_id": cone_ids,
            "x": raw_cones[:, 0],
            "y": raw_cones[:, 1],
        })
        visible = cones_in_view(local_df)
        world_grid    = rolling_world_grid(state, base_block)
        local_grid    = world_to_local(world_grid, state)
        circle_samples = magnetic_field_samples(
            visible[["x", "y"]].to_numpy(),
            seed=42 + state.frame,
        )
        local_grid     = prune_samples_near_signed_edges(local_grid, visible)
        circle_samples = prune_samples_near_signed_edges(circle_samples, visible, radius=0.2)
        all_samples = (
            np.vstack([local_grid, circle_samples])
            if len(circle_samples)
            else local_grid
        )
        atomic_write_npz(
            SAMPLES_PATH,
            frame=np.array([state.frame]),
            local_grid=local_grid,
            circle_samples=circle_samples,
            all_samples=all_samples,
            visible_cones=visible[["cone_id", "x", "y"]].to_numpy(dtype=float),
        )
        last_frame = state.frame
        print(
            f"sampler_worker: frame={state.frame} "
            f"samples={len(all_samples)} cones={len(visible)}"
        )


if __name__ == "__main__":
    main()