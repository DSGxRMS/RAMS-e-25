import json
import time

import numpy as np
from scipy.spatial import cKDTree

from hypothesis.connector_algorithms import greedy_nn_path
from hypothesis.slam_core import (
    HYPOTHESES_PATH,
    ROUTES_PATH,
    ROUTED_SAMPLES_PATH,
    SAMPLES_PATH,
    SIGNATURES_PATH,
    SLAM_N_PARTICLES,
    atomic_write_text,
    atomic_write_npz,
    local_nn_edges,
    path_to_json_path,
    read_json,
    signature_key,
)

HYPOTHESIS_COUNT = SLAM_N_PARTICLES
MAX_ROUTES_PER_HYPOTHESIS = 32
VIEW_X_MIN = 0.2
VIEW_X_MAX = 15.0
VIEW_Y_MIN = -8.0
VIEW_Y_MAX = 8.0


def load_samples():
    try:
        with np.load(SAMPLES_PATH, allow_pickle=False) as data:
            return {key: data[key].copy() for key in data.files}
    except (FileNotFoundError, OSError, ValueError):
        return None


def load_hypotheses(frame):
    try:
        with np.load(HYPOTHESES_PATH, allow_pickle=False) as data:
            if int(data["frame"][0]) != frame:
                return None
            particles = data["particles"].copy()
            if len(particles) != HYPOTHESIS_COUNT:
                return None
            return particles
    except (FileNotFoundError, OSError, ValueError, KeyError):
        return None


def local_to_world(points, pose):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    c = np.cos(pose[2])
    s = np.sin(pose[2])
    return np.column_stack(
        [
            pose[0] + points[:, 0] * c - points[:, 1] * s,
            pose[1] + points[:, 0] * s + points[:, 1] * c,
        ]
    )


def world_to_local(points, pose):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    dx = points[:, 0] - pose[0]
    dy = points[:, 1] - pose[1]
    c = np.cos(pose[2])
    s = np.sin(pose[2])
    return np.column_stack([dx * c + dy * s, -dx * s + dy * c])


def cones_for_hypothesis(cones, graph_pose, hypothesis_pose):
    if len(cones) == 0:
        return np.empty((0, 3), dtype=float)
    local = world_to_local(local_to_world(cones[:, 1:3], graph_pose), hypothesis_pose)
    transformed = np.column_stack([cones[:, 0], local])
    mask = (
        (local[:, 0] >= VIEW_X_MIN)
        & (local[:, 0] <= VIEW_X_MAX)
        & (local[:, 1] >= VIEW_Y_MIN)
        & (local[:, 1] <= VIEW_Y_MAX)
    )
    return transformed[mask]


def sample_based_routes(visible_array, learned_edges, samples, sample_tree):
    if len(visible_array) < 2 or len(samples) == 0:
        return [], []

    import pandas as pd

    cones = pd.DataFrame(visible_array, columns=["cone_id", "x", "y"])
    candidate_edges = local_nn_edges(cones, neighbors=2, max_distance=5.0)
    learned_edges.update(tuple(sorted(edge)) for edge in candidate_edges)
    lookup = {
        int(row.cone_id): np.array([row.x, row.y], dtype=float)
        for row in cones.itertuples(index=False)
    }
    visible_ids = set(lookup)
    edges = [
        edge
        for edge in learned_edges
        if edge[0] in visible_ids and edge[1] in visible_ids
    ]
    edges.sort(
        key=lambda edge: (
            float(np.linalg.norm(lookup[edge[0]] - lookup[edge[1]])),
            edge,
        )
    )
    edges = edges[:MAX_ROUTES_PER_HYPOTHESIS]

    routes = []
    used_indices = set()
    for a, b in edges:
        start = lookup[a]
        goal = lookup[b]
        path = greedy_nn_path(
            start,
            goal,
            samples,
            sample_tree=sample_tree,
            used_indices=used_indices,
        )
        mode = "greedy_nn"
        if not path or np.linalg.norm(np.asarray(path[-1]) - goal) > 1e-6:
            path = [start, goal]
            mode = "direct"
        path = clamp_path_to_cones(path, start, goal)
        path, _ = choose_non_conflicting_path(path, start, goal, routes)
        if path is None:
            continue
        routes.append(
            {
                "edge": [a, b],
                "mode": mode,
                "path": path_to_json_path(path),
                "raw_path": path,
            }
        )

    return [
        {"edge": route["edge"], "mode": route["mode"], "path": route["path"]}
        for route in routes
    ], candidate_edges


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
    def cross(p, q, r):
        first = q - p
        second = r - p
        return float(first[0] * second[1] - first[1] * second[0])

    def on_segment(p, q, r, epsilon=1e-9):
        return (
            abs(cross(p, q, r)) <= epsilon
            and min(p[0], q[0]) - epsilon <= r[0] <= max(p[0], q[0]) + epsilon
            and min(p[1], q[1]) - epsilon <= r[1] <= max(p[1], q[1]) + epsilon
        )

    c1 = cross(a, b, c)
    c2 = cross(a, b, d)
    c3 = cross(c, d, a)
    c4 = cross(c, d, b)
    intersects = (
        (c1 * c2 < 0.0 and c3 * c4 < 0.0)
        or on_segment(a, b, c)
        or on_segment(a, b, d)
        or on_segment(c, d, a)
        or on_segment(c, d, b)
    )
    if intersects:
        return 0.0

    def point_segment_distance(point, start, end):
        segment = end - start
        length2 = float(segment @ segment)
        if length2 <= 1e-12:
            return float(np.linalg.norm(point - start))
        t = float(np.clip(((point - start) @ segment) / length2, 0.0, 1.0))
        return float(np.linalg.norm(point - (start + t * segment)))

    return min(
        point_segment_distance(a, c, d),
        point_segment_distance(b, c, d),
        point_segment_distance(c, a, b),
        point_segment_distance(d, a, b),
    )


def _path_segments(path):
    pts = [np.asarray(point, dtype=float) for point in path]
    return list(zip(pts[:-1], pts[1:]))


def _trim_shared_endpoint(a, b, c, d, tolerance=0.2):
    first = [np.asarray(a, dtype=float).copy(), np.asarray(b, dtype=float).copy()]
    second = [np.asarray(c, dtype=float).copy(), np.asarray(d, dtype=float).copy()]
    shared = None
    for first_index in range(2):
        for second_index in range(2):
            if np.linalg.norm(first[first_index] - second[second_index]) <= 1e-6:
                shared = (first_index, second_index)
                break
        if shared is not None:
            break
    if shared is None:
        return first[0], first[1], second[0], second[1]

    for segment, endpoint_index in ((first, shared[0]), (second, shared[1])):
        other_index = 1 - endpoint_index
        direction = segment[other_index] - segment[endpoint_index]
        length = float(np.linalg.norm(direction))
        if length > 1e-9:
            segment[endpoint_index] += direction / length * min(tolerance, length * 0.4)
    return first[0], first[1], second[0], second[1]


def path_conflicts(path, routes, clearance=0.1):
    for segment in _path_segments(path):
        a, b = segment
        for route in routes:
            for c, d in _path_segments(route["raw_path"]):
                trimmed = _trim_shared_endpoint(a, b, c, d)
                if _segment_distance(*trimmed) < clearance:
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
    candidates = []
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
    return None, False


def load_signatures():
    return read_json(SIGNATURES_PATH, {"edges": {}}) or {"edges": {}}


def save_signatures(signatures):
    atomic_write_text(SIGNATURES_PATH, json.dumps(signatures))


def main():
    last_frame = -1
    signatures = load_signatures()
    learned_edges = load_constellation_memory(signatures)
    print("connector_worker: waiting for samples", flush=True)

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
        particles = data.get("hypotheses")
        if particles is None:
            particles = load_hypotheses(frame)
        if particles is not None:
            if len(particles) != HYPOTHESIS_COUNT:
                print(
                    f"connector_worker: expected {HYPOTHESIS_COUNT} "
                    f"hypotheses, received {len(particles)}",
                    flush=True,
                )
                particles = None
        graph_pose = data.get("state_pose")
        tracked_cones = data.get("tracked_cones", visible_array)
        shared_samples = data.get("all_samples", np.empty((0, 2)))
        sample_tree = cKDTree(shared_samples) if len(shared_samples) else None
        if sample_tree is not None:
            output_routes, candidate_edges = sample_based_routes(
                visible_array,
                learned_edges,
                shared_samples,
                sample_tree,
            )
        else:
            output_routes, candidate_edges = [], []

        hypothesis_outputs = []
        hypothesis_candidate_count = 0
        if particles is not None and graph_pose is not None and sample_tree is not None:
            for index, particle in enumerate(particles):
                hypothesis_cones = cones_for_hypothesis(
                    tracked_cones,
                    graph_pose,
                    particle,
                )
                hypothesis_routes, new_edges = sample_based_routes(
                    hypothesis_cones,
                    learned_edges,
                    shared_samples,
                    sample_tree,
                )
                hypothesis_candidate_count += len(new_edges)
                hypothesis_outputs.append(
                    {
                        "index": index,
                        "cones": hypothesis_cones.tolist(),
                        "routes": hypothesis_routes,
                    }
                )

        save_constellation_memory(signatures, learned_edges)
        if candidate_edges or hypothesis_candidate_count:
            save_signatures(signatures)
        routed_hypotheses = (
            np.asarray(particles, dtype=float).reshape(-1, 4)
            if particles is not None
            else np.empty((0, 4), dtype=float)
        )
        atomic_write_npz(
            ROUTED_SAMPLES_PATH,
            frame=np.array([frame]),
            all_samples=shared_samples,
            visible_cones=visible_array,
            hypotheses=routed_hypotheses,
        )
        atomic_write_text(
            ROUTES_PATH,
            json.dumps(
                {
                    "frame": frame,
                    "routes": output_routes,
                    "hypotheses": hypothesis_outputs,
                }
            ),
        )
        last_frame = frame
        print(
            f"connector_worker: frame={frame} main_routes={len(output_routes)} "
            f"hypotheses={len(hypothesis_outputs)} "
            f"hypothesis_routes={sum(len(item['routes']) for item in hypothesis_outputs)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
