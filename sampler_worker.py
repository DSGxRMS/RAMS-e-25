import time

import numpy as np
from scipy.spatial import cKDTree

from slam_core import (
    SAMPLES_PATH,
    build_base_block,
    cones_in_view,
    local_cones,
    load_track,
    magnetic_field_samples,
    read_state,
    read_json,
    rolling_world_grid,
    atomic_write_npz,
    signature_key,
    world_to_local,
    SIGNATURES_PATH,
)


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
        goal = lookup[b]
        seg = goal - start
        seg_len = np.linalg.norm(seg)
        if seg_len <= 1e-9:
            continue
        steps = max(2, int(seg_len / max(radius, 1e-6)))
        probes = start + np.linspace(0.0, 1.0, steps)[:, None] * seg
        for idxs in tree.query_ball_point(probes, r=radius):
            keep[idxs] = False
    return samples[keep]


def main():
    df = load_track()
    base_block = build_base_block()
    last_frame = -1
    print("sampler_worker: waiting for vehicle state")

    while True:
        state = read_state()
        if state is None or state.frame == last_frame:
            time.sleep(0.02)
            continue

        local_df = local_cones(df, state)
        visible = cones_in_view(local_df)
        world_grid = rolling_world_grid(state, base_block)
        local_grid = world_to_local(world_grid, state)
        circle_samples = magnetic_field_samples(
            visible[["x", "y"]].to_numpy(),
            seed=42 + state.frame,
        )
        local_grid = prune_samples_near_signed_edges(local_grid, visible)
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
        print(f"sampler_worker: frame={state.frame} samples={len(all_samples)} cones={len(visible)}")


if __name__ == "__main__":
    main()
