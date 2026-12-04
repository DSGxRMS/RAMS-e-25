from __future__ import annotations

import time
from collections import deque

import matplotlib.pyplot as plt
import numpy as np

from sgmh_slam.slam_core import (
    DATA_ASSOCIATIONS_PATH,
    ICP_SUMMARY_PATH,
    PF_STATE_PATH,
    read_json,
)

MAX_HISTORY_POINTS = 6000
MAX_RESIDUAL_LINES = 80
POLL_SEC = 0.05


def _read_pf_state(last_frame: int):
    data = read_json(PF_STATE_PATH)
    if not data:
        return None, last_frame
    frame = int(data.get("frame", -1))
    if frame == last_frame:
        return None, last_frame
    return data, frame


def _read_icp_summary(frame: int):
    data = read_json(ICP_SUMMARY_PATH, {"frame": -1, "hypotheses": []})
    return data if int(data.get("frame", -1)) == int(frame) else None


def _read_associations(frame: int):
    data = read_json(DATA_ASSOCIATIONS_PATH, {"frame": -1, "hypotheses": []})
    return data if int(data.get("frame", -1)) == int(frame) else None


def _best_hypothesis_index(summary: dict | None) -> int:
    if not summary:
        return 0
    finite = [
        item
        for item in summary.get("hypotheses", [])
        if item.get("rmse") is not None and np.isfinite(float(item.get("rmse")))
    ]
    if not finite:
        return 0
    best = min(
        finite,
        key=lambda item: (
            -float(item.get("fitness", 0.0)),
            float(item.get("rmse", np.inf)),
        ),
    )
    return int(best.get("index", 0))


def _hypothesis_associations(associations: dict | None, index: int) -> list[dict]:
    if not associations:
        return []
    for item in associations.get("hypotheses", []):
        if int(item.get("index", -1)) == int(index):
            return item.get("associations", [])
    return []


def _matched_world_points(associations: list[dict]):
    observed = []
    targets = []
    kinds = []
    for item in associations:
        if item.get("landmark_id") is None:
            continue
        obs = item.get("observed_world")
        target = item.get("landmark_world")
        if obs is None or target is None:
            continue
        observed.append(obs)
        targets.append(target)
        kinds.append(item.get("target_kind") or "unknown")
    if not observed:
        return np.empty((0, 2)), np.empty((0, 2)), []
    return np.asarray(observed, dtype=float), np.asarray(targets, dtype=float), kinds


def _route_world_points(associations: list[dict]):
    """Constellation (route) point matches: kind-1 correspondences, kept apart from cone matches."""
    observed, targets = [], []
    for item in associations:
        if item.get("target_kind") != "constellation_route":
            continue
        obs, target = item.get("observed_world"), item.get("landmark_world")
        if obs is None or target is None:
            continue
        observed.append(obs)
        targets.append(target)
    if not observed:
        return np.empty((0, 2)), np.empty((0, 2))
    return np.asarray(observed, dtype=float), np.asarray(targets, dtype=float)


def _autoscale_equal(ax, points, margin=2.0):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(points) == 0:
        ax.set_xlim(-10, 10)
        ax.set_ylim(-10, 10)
        return
    lo = points.min(axis=0) - margin
    hi = points.max(axis=0) + margin
    span = np.maximum(hi - lo, 1.0)
    center = (hi + lo) * 0.5
    radius = max(span) * 0.5
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)


def main():
    plt.ion()
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=100)
    ax_map, ax_icp, ax_weights, ax_trace = axes.ravel()

    cone_history = deque(maxlen=MAX_HISTORY_POINTS)
    pose_history = deque(maxlen=2000)
    neff_history = deque(maxlen=400)
    frame_history = deque(maxlen=400)
    weight_history = deque(maxlen=400)
    last_frame = -1

    print("slam_tracking_dashboard: waiting for PF/ICP runtime outputs", flush=True)
    while plt.fignum_exists(fig.number):
        pf_data, frame = _read_pf_state(last_frame)
        if pf_data is None:
            time.sleep(POLL_SEC)
            plt.pause(0.01)
            continue
        last_frame = frame

        summary = _read_icp_summary(frame)
        associations = _read_associations(frame)
        best_index = _best_hypothesis_index(summary)
        best_assoc = _hypothesis_associations(associations, best_index)
        observed_world, target_world, target_kinds = _matched_world_points(best_assoc)
        route_obs, route_tgt = _route_world_points(best_assoc)

        for point in observed_world:
            cone_history.append(point)

        state = pf_data.get("state", {})
        pose = np.array(
            [
                float(state.get("x", 0.0)),
                float(state.get("y", 0.0)),
                float(state.get("theta", 0.0)),
            ],
            dtype=float,
        )
        pose_history.append(pose)

        diagnostics = pf_data.get("diagnostics", {})
        weights = np.asarray(diagnostics.get("weights", []), dtype=float)
        frame_history.append(frame)
        neff_history.append(float(diagnostics.get("effective_particle_count", 0.0)))
        weight_history.append(weights)

        for ax in axes.ravel():
            ax.clear()

        cone_points = np.asarray(cone_history, dtype=float).reshape(-1, 2)
        if len(cone_points):
            ax_map.scatter(cone_points[:, 0], cone_points[:, 1], s=5, alpha=0.25, color="tab:blue")
        if len(observed_world):
            ax_map.scatter(observed_world[:, 0], observed_world[:, 1], s=28, color="tab:orange", label="current observed")
        ax_map.set_title("Recorded Cone History")
        ax_map.set_xlabel("map x [m]")
        ax_map.set_ylabel("map y [m]")
        ax_map.grid(True, linestyle=":", alpha=0.5)
        ax_map.set_aspect("equal")
        _autoscale_equal(ax_map, cone_points if len(cone_points) else observed_world)
        ax_map.legend(loc="upper left", fontsize="small")

        if len(observed_world):
            ax_icp.scatter(target_world[:, 0], target_world[:, 1], s=14, color="tab:green", label="matched target")
            ax_icp.scatter(observed_world[:, 0], observed_world[:, 1], s=24, color="tab:orange", label="observed")
            limit = min(len(observed_world), MAX_RESIDUAL_LINES)
            step = max(1, len(observed_world) // max(limit, 1))
            for obs, target in zip(observed_world[::step], target_world[::step]):
                ax_icp.plot([obs[0], target[0]], [obs[1], target[1]], color="tab:red", alpha=0.45, linewidth=0.8)
        if len(route_obs):
            ax_icp.scatter(route_tgt[:, 0], route_tgt[:, 1], s=5, color="tab:cyan", alpha=0.6, label="route target")
            ax_icp.scatter(route_obs[:, 0], route_obs[:, 1], s=5, color="tab:purple", alpha=0.6, label="route observed")
            for obs, target in zip(route_obs[::3], route_tgt[::3]):
                ax_icp.plot([obs[0], target[0]], [obs[1], target[1]], color="tab:purple", alpha=0.25, linewidth=0.5)
        best_summary = None
        if summary:
            for item in summary.get("hypotheses", []):
                if int(item.get("index", -1)) == best_index:
                    best_summary = item
                    break
        rmse = "n/a" if not best_summary or best_summary.get("rmse") is None else f"{float(best_summary['rmse']):.3f}"
        fitness = 0.0 if not best_summary else float(best_summary.get("fitness", 0.0))
        ax_icp.set_title(f"ICP Residuals: H{best_index + 1}, rmse={rmse}, fitness={fitness:.2f}")
        ax_icp.set_xlabel("map x [m]")
        ax_icp.set_ylabel("map y [m]")
        ax_icp.grid(True, linestyle=":", alpha=0.5)
        ax_icp.set_aspect("equal")
        residual_points = np.vstack([observed_world, target_world, route_obs, route_tgt]) if len(observed_world) else np.empty((0, 2))
        _autoscale_equal(ax_icp, residual_points)
        ax_icp.legend(loc="upper left", fontsize="small")

        frames = np.asarray(frame_history, dtype=int)
        if len(weight_history) and len(weight_history[-1]):
            max_particles = max(len(item) for item in weight_history)
            weight_matrix = np.full((len(weight_history), max_particles), np.nan)
            for row, item in enumerate(weight_history):
                weight_matrix[row, : len(item)] = item
            for particle_index in range(weight_matrix.shape[1]):
                ax_weights.plot(frames, weight_matrix[:, particle_index], linewidth=1.0, label=f"H{particle_index + 1}")
        if len(neff_history):
            neff = np.asarray(neff_history, dtype=float)
            max_neff = max(float(np.nanmax(neff)), 1.0)
            ax_weights.plot(
                frames,
                neff / max_neff,
                color="black",
                linewidth=1.2,
                linestyle="--",
                label="N_eff normalized",
            )
        ax_weights.set_title("Particle Weights")
        ax_weights.set_xlabel("frame")
        ax_weights.set_ylabel("weight")
        ax_weights.grid(True, linestyle=":", alpha=0.5)
        ax_weights.legend(loc="upper left", fontsize="small")

        poses = np.asarray(pose_history, dtype=float).reshape(-1, 3)
        if len(poses):
            ax_trace.plot(poses[:, 0], poses[:, 1], color="tab:purple", linewidth=1.4, label="PF-SLAM state")
            heading = poses[-1, 2]
            tip = poses[-1, :2] + np.array([np.cos(heading), np.sin(heading)]) * 0.8
            ax_trace.arrow(poses[-1, 0], poses[-1, 1], tip[0] - poses[-1, 0], tip[1] - poses[-1, 1], width=0.03, color="black")
        ax_trace.set_title("PF-SLAM Pose Trace")
        ax_trace.set_xlabel("map x [m]")
        ax_trace.set_ylabel("map y [m]")
        ax_trace.grid(True, linestyle=":", alpha=0.5)
        ax_trace.set_aspect("equal")
        _autoscale_equal(ax_trace, poses[:, :2] if len(poses) else np.empty((0, 2)))
        ax_trace.legend(loc="upper left", fontsize="small")

        fig.suptitle(
            f"Frame {frame} | best H{best_index + 1} | "
            f"matches={0 if not best_summary else int(best_summary.get('matches', 0))} | "
            f"target points={0 if not best_summary else int(best_summary.get('target_points', 0))} | "
            f"constellation pts src/tgt/matched="
            f"{0 if not best_summary else int(best_summary.get('constellation_points', 0))}/"
            f"{0 if not best_summary else int(best_summary.get('constellation_target_points', 0))}/"
            f"{0 if not best_summary else int(best_summary.get('constellation_matches', 0))}"
        )
        plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
        plt.pause(0.01)


if __name__ == "__main__":
    main()
