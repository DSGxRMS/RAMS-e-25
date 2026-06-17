import json
import time

import numpy as np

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


def edge_key(edge):
    return signature_key(edge[0], edge[1])


def parse_edge_key(key):
    a, b = key.split(":")
    return int(a), int(b)


def load_constellation_memory(signatures):
    learned = set()
    for key in signatures.get("graph_edges", []):
        try:
            learned.add(tuple(sorted(parse_edge_key(key))))
        except ValueError:
            continue
    return learned


def save_constellation_memory(signatures, learned_edges):
    signatures["graph_edges"] = [signature_key(a, b) for a, b in sorted(learned_edges)]


def is_flat_signature(signature, min_lateral=0.035):
    if not signature or len(signature) < 3:
        return True
    lateral = [abs(float(point[1])) for point in signature[1:-1]]
    return not lateral or max(lateral) < min_lateral


def default_signature(a, b):
    sign = 1.0 if ((int(a) * 73856093) ^ (int(b) * 19349663)) & 1 else -1.0
    bend = 0.18 * sign
    return [[0.0, 0.0], [0.33, bend], [0.66, bend], [1.0, 0.0]]


def ensure_signature(signatures, a, b):
    key = signature_key(a, b)
    signature = signatures["edges"].get(key)
    if is_flat_signature(signature):
        signature = default_signature(a, b)
        signatures["edges"][key] = signature
        return signature, True
    return signature, False


def _segment_distance(a, b, c, d):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)
    d = np.asarray(d, dtype=float)
    u = b - a
    v = d - c
    w = a - c
    uu = float(u @ u)
    vv = float(v @ v)
    uv = float(u @ v)
    uw = float(u @ w)
    vw = float(v @ w)
    denom = uu * vv - uv * uv

    if uu <= 1e-12 and vv <= 1e-12:
        return float(np.linalg.norm(a - c))
    if uu <= 1e-12:
        t = np.clip(vw / vv, 0.0, 1.0)
        return float(np.linalg.norm(a - (c + t * v)))
    if vv <= 1e-12:
        s = np.clip(-uw / uu, 0.0, 1.0)
        return float(np.linalg.norm((a + s * u) - c))

    if denom <= 1e-12:
        candidates = [
            np.linalg.norm(a - (c + np.clip(((a - c) @ v) / vv, 0.0, 1.0) * v)),
            np.linalg.norm(b - (c + np.clip(((b - c) @ v) / vv, 0.0, 1.0) * v)),
            np.linalg.norm(c - (a + np.clip(((c - a) @ u) / uu, 0.0, 1.0) * u)),
            np.linalg.norm(d - (a + np.clip(((d - a) @ u) / uu, 0.0, 1.0) * u)),
        ]
        return float(min(candidates))

    s = np.clip((uv * vw - vv * uw) / denom, 0.0, 1.0)
    t = np.clip((uu * vw - uv * uw) / denom, 0.0, 1.0)
    p = a + s * u
    q = c + t * v
    return float(np.linalg.norm(p - q))


def _path_segments(path):
    pts = [np.asarray(point, dtype=float) for point in path]
    return list(zip(pts[:-1], pts[1:]))


def _near_shared_endpoint(a, b, c, d, tolerance=0.08):
    endpoints_a = (a, b)
    endpoints_b = (c, d)
    return any(np.linalg.norm(x - y) <= tolerance for x in endpoints_a for y in endpoints_b)


def path_conflicts(path, routes, clearance=0.1):
    for segment in _path_segments(path):
        a, b = segment
        for route in routes:
            for c, d in _path_segments(route["raw_path"]):
                if _near_shared_endpoint(a, b, c, d):
                    continue
                if _segment_distance(a, b, c, d) < clearance:
                    return True
    return False


def bowed_path_candidates(start, goal):
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    axis = goal - start
    length = np.linalg.norm(axis)
    if length <= 1e-9:
        return [[start, goal]]
    normal = np.array([-axis[1], axis[0]]) / length
    candidates = [[start, goal]]
    for scale in (0.18, -0.18, 0.32, -0.32, 0.5, -0.5):
        bend = normal * min(1.0, max(0.18, length * abs(scale))) * np.sign(scale)
        candidates.append([start, (start + goal) / 2 + bend, goal])
        candidates.append(
            [
                start,
                start + axis * 0.33 + bend,
                start + axis * 0.66 + bend,
                goal,
            ]
        )
    return candidates


def choose_non_conflicting_path(path, start, goal, routes):
    path = clamp_path_to_cones(path, start, goal)
    if not path_conflicts(path, routes):
        return path, False
    for candidate in bowed_path_candidates(start, goal):
        candidate = clamp_path_to_cones(candidate, start, goal)
        if not path_conflicts(candidate, routes):
            return candidate, True
    return path, False


def load_signatures():
    return read_json(SIGNATURES_PATH, {"edges": {}}) or {"edges": {}}


def save_signatures(signatures):
    atomic_write_text(SIGNATURES_PATH, json.dumps(signatures))


def main():
    last_frame = -1
    signatures = load_signatures()
    learned_edges = load_constellation_memory(signatures)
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
        candidate_edges = local_nn_edges(cones, neighbors=2, max_distance=5.0)
        for edge in candidate_edges:
            learned_edges.add(tuple(sorted(edge)))
        save_constellation_memory(signatures, learned_edges)
        lookup = {
            int(row.cone_id): np.array([row.x, row.y], dtype=float)
            for row in cones.itertuples(index=False)
        }
        visible_ids = set(lookup)
        edges = [
            edge
            for edge in sorted(learned_edges)
            if edge[0] in visible_ids and edge[1] in visible_ids
        ]

        routes = []
        signatures_changed = False
        for a, b in edges:
            key = signature_key(a, b)
            signature, created = ensure_signature(signatures, a, b)
            signatures_changed = signatures_changed or created
            mode = "signature"
            path = decode_signature(signature, lookup[a], lookup[b])
            path, repaired = choose_non_conflicting_path(path, lookup[a], lookup[b], routes)
            if repaired:
                signatures["edges"][key] = encode_signature(path, lookup[a], lookup[b])
                signatures_changed = True
            path = clamp_path_to_cones(path, lookup[a], lookup[b])
            routes.append(
                {
                    "edge": [a, b],
                    "mode": mode,
                    "path": path_to_json_path(path),
                    "raw_path": path,
                }
            )

        output_routes = [
            {"edge": route["edge"], "mode": route["mode"], "path": route["path"]}
            for route in routes
        ]
        if signatures_changed or candidate_edges:
            save_signatures(signatures)
        atomic_write_text(ROUTES_PATH, json.dumps({"frame": frame, "routes": output_routes}))
        last_frame = frame
        print(f"connector_worker: frame={frame} edges={len(edges)} routes={len(routes)}")


if __name__ == "__main__":
    main()
