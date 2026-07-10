from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from hypothesis.slam_core import CONE_FIELD_DENSE_RADIUS


def _segment_filter(points, start, goal, corridor_radius, t_buffer):
    seg = goal - start
    seg_len2 = float(np.dot(seg, seg))
    if seg_len2 <= 1e-12:
        return np.zeros(len(points), dtype=bool)
    t = ((points - start) @ seg) / seg_len2
    projection = start + np.clip(t, 0.0, 1.0)[:, None] * seg
    perp = np.linalg.norm(points - projection, axis=1)
    return (t >= -t_buffer) & (t <= 1.0 + t_buffer) & (perp <= corridor_radius)


def rrt_star_path(
    start,
    goal,
    samples,
    max_iterations=220,
    step_size=0.12,
    search_radius=0.28,
    goal_threshold=0.12,
    goal_bias=0.2,
    seed=None,
):
    samples = np.asarray(samples, dtype=float)
    if len(samples) == 0:
        return None

    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    rng = np.random.default_rng(seed)
    validity_tree = cKDTree(samples)
    nodes = [start.copy()]
    parents = [-1]
    costs = [0.0]

    best_goal_idx = None
    for _ in range(max_iterations):
        target = goal if rng.random() < goal_bias else samples[rng.integers(len(samples))]
        node_array = np.asarray(nodes)
        _, nearest_idx = cKDTree(node_array).query(target)
        nearest = nodes[int(nearest_idx)]

        direction = target - nearest
        distance = np.linalg.norm(direction)
        if distance <= 1e-9:
            continue
        new_node = nearest + direction / distance * min(step_size, distance)

        if not validity_tree.query_ball_point(new_node, r=0.08):
            continue

        near_idxs = cKDTree(np.asarray(nodes)).query_ball_point(new_node, r=search_radius)
        parent_idx = int(nearest_idx)
        parent_cost = costs[parent_idx] + np.linalg.norm(new_node - nodes[parent_idx])
        for idx in near_idxs:
            candidate_cost = costs[idx] + np.linalg.norm(new_node - nodes[idx])
            if candidate_cost < parent_cost:
                parent_idx = idx
                parent_cost = candidate_cost

        nodes.append(new_node)
        parents.append(parent_idx)
        costs.append(parent_cost)
        new_idx = len(nodes) - 1

        for idx in near_idxs:
            rewired_cost = parent_cost + np.linalg.norm(nodes[idx] - new_node)
            if rewired_cost < costs[idx]:
                parents[idx] = new_idx
                costs[idx] = rewired_cost

        if np.linalg.norm(new_node - goal) <= goal_threshold:
            goal_cost = parent_cost + np.linalg.norm(goal - new_node)
            if best_goal_idx is None or goal_cost < costs[best_goal_idx]:
                nodes.append(goal.copy())
                parents.append(new_idx)
                costs.append(goal_cost)
                best_goal_idx = len(nodes) - 1

    if best_goal_idx is None:
        return None

    path = []
    idx = best_goal_idx
    while idx != -1:
        path.append(nodes[idx])
        idx = parents[idx]
    return list(reversed(path))


def greedy_nn_path(
    start,
    goal,
    samples,
    sample_tree=None,
    used_indices=None,
    step_radius=1.2,          # increased from 0.9
    corridor_radius=0.8,      # increased from 0.65
    goal_threshold=0.5,       # increased from 0.28
    max_backtrack=0.3,        # increased from 0.15
    max_iterations=80,        # increased from 45
):
    samples = np.asarray(samples, dtype=float)
    if len(samples) == 0:
        return None

    used_indices = used_indices if used_indices is not None else set()
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    tree = sample_tree if sample_tree is not None else cKDTree(samples)
    path = [start.copy()]
    current = start.copy()
    current_goal_dist = np.linalg.norm(current - goal)

    for _ in range(max_iterations):
        if current_goal_dist <= goal_threshold:
            path.append(goal.copy())
            return path

        candidate_idxs = tree.query_ball_point(current, r=step_radius)
        if not candidate_idxs:
            return path if len(path) > 1 else None

        candidate_idxs = np.asarray(candidate_idxs, dtype=int)
        candidate_pts = samples[candidate_idxs]

        # --- mask is defined unconditionally ---
        mask = _segment_filter(candidate_pts, start, goal, corridor_radius, 0.05)

        goal_dir = goal - current
        goal_norm = np.linalg.norm(goal_dir)
        if goal_norm <= 1e-12:
            path.append(goal.copy())
            return path
        goal_unit = goal_dir / goal_norm

        # Apply used_indices filter
        if used_indices:
            unused_mask = ~np.isin(candidate_idxs, np.fromiter(used_indices, dtype=int))
            mask &= unused_mask

        goal_dist = np.linalg.norm(candidate_pts - goal, axis=1)
        forward = (candidate_pts - current) @ goal_unit
        mask &= goal_dist <= current_goal_dist + max_backtrack
        mask &= forward > 1e-6

        valid_local = np.flatnonzero(mask)
        if len(valid_local) == 0:
            return path if len(path) > 1 else None

        step_dist = np.linalg.norm(candidate_pts[valid_local] - current, axis=1)
        scores = step_dist + 0.1 * goal_dist[valid_local]

        # --- Penalty for reusing already used samples ---
        for i, local_idx in enumerate(valid_local):
            sample_idx = int(candidate_idxs[local_idx])
            if sample_idx in used_indices:
                scores[i] += 0.3   # penalty factor

        winner_local = valid_local[int(np.argmin(scores))]
        sample_idx = int(candidate_idxs[winner_local])
        point = candidate_pts[winner_local]
        current_goal_dist = float(goal_dist[winner_local])
        used_indices.add(sample_idx)
        current = point.copy()
        path.append(current)

    return path if len(path) > 1 else None


def connect_edge(start, goal, grid_samples, circle_samples, used_indices=None, seed=None):
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    if np.linalg.norm(goal - start) <= 2 * CONE_FIELD_DENSE_RADIUS and len(circle_samples) > 0:
        path = rrt_star_path(start, goal, circle_samples, seed=seed)
        if path:
            return "rrt_star", path

    path = greedy_nn_path(start, goal, grid_samples, used_indices=used_indices)
    if path:
        return "greedy_nn", path
    return "direct", [start, goal]