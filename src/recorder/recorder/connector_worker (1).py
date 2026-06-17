import json
import time

import numpy as np

from recorder.connector_algorithms import connect_edge
from recorder.slam_core import (
    ROUTES_PATH,
    SAMPLES_PATH,
    SIGNATURES_PATH,
    atomic_write_text,
    local_nn_edges,
    path_to_json_path,
    read_json,
    signature_key,
)


def load_samples():
    try:
        with np.load(SAMPLES_PATH, allow_pickle=False) as data:
            return {key: data[key].copy() for key in data.files}
    except (FileNotFoundError, OSError, ValueError):
        return None


def encode_signature(path, start, goal):
    path = np.asarray(path, dtype=float)
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    if len(path) == 0:
        path = np.vstack([start, goal])
    else:
        path = path.copy()
        path[0] = start
        path[-1] = goal
    axis = goal - start
    length = np.linalg.norm(axis)
    if length <= 1e-9:
        return []

    unit = axis / length
    normal = np.array([-unit[1], unit[0]])
    rel = path - start
    along = (rel @ unit) / length
    lateral = (rel @ normal) / length
    return [[float(a), float(l)] for a, l in zip(along, lateral)]


def decode_signature(signature, start, goal):
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    axis = goal - start
    length = np.linalg.norm(axis)
    if length <= 1e-9:
        return [start, goal]

    unit = axis / length
    normal = np.array([-unit[1], unit[0]])
    path = [start + length * (a * unit + l * normal) for a, l in signature]
    if not path:
        return [start, goal]
    path[0] = start.copy()
    path[-1] = goal.copy()
    return path


def clamp_path_to_cones(path, start, goal):
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    if not path:
        return [start, goal]
    clamped = [np.asarray(point, dtype=float).copy() for point in path]
    clamped[0] = start
    clamped[-1] = goal
    if len(clamped) == 1:
        clamped.append(goal)
    return clamped


def load_signatures():
    return read_json(SIGNATURES_PATH, {"edges": {}}) or {"edges": {}}


def save_signatures(signatures):
    atomic_write_text(SIGNATURES_PATH, json.dumps(signatures))


def main():
    last_frame = -1
    signatures = load_signatures()
    print("connector_worker: waiting for samples")

    while True:
        data = load_samples()
        if data is None:
            time.sleep(0.02)
            continue

        frame = int(data["frame"][0])
        if frame == last_frame:
            time.sleep(0.02)
            continue

        visible_array = data["visible_cones"]
        if len(visible_array) < 2:
            atomic_write_text(ROUTES_PATH, json.dumps({"frame": frame, "routes": []}))
            last_frame = frame
            continue

        import pandas as pd

        cones = pd.DataFrame(visible_array, columns=["cone_id", "x", "y"])
        edges = local_nn_edges(cones, neighbors=2, max_distance=5.0)
        lookup = {
            int(row.cone_id): np.array([row.x, row.y], dtype=float)
            for row in cones.itertuples(index=False)
        }

        used_indices = set()
        routes = []
        for edge_idx, (a, b) in enumerate(edges):
            key = signature_key(a, b)
            if key in signatures["edges"]:
                mode = "signature"
                path = decode_signature(signatures["edges"][key], lookup[a], lookup[b])
            else:
                mode, path = connect_edge(
                    lookup[a],
                    lookup[b],
                    data["all_samples"],
                    data["circle_samples"],
                    used_indices=used_indices,
                    seed=frame * 1000 + edge_idx,
                )
                path = clamp_path_to_cones(path, lookup[a], lookup[b])
                signatures["edges"][key] = encode_signature(path, lookup[a], lookup[b])
                save_signatures(signatures)
            path = clamp_path_to_cones(path, lookup[a], lookup[b])
            routes.append({"edge": [a, b], "mode": mode, "path": path_to_json_path(path)})

        atomic_write_text(ROUTES_PATH, json.dumps({"frame": frame, "routes": routes}))
        last_frame = frame
        print(f"connector_worker: frame={frame} edges={len(edges)} routes={len(routes)}")


if __name__ == "__main__":
    main()
