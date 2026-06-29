import math
import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from hypothesis.slam_core import (
    CAR_LENGTH,
    CAR_WIDTH,
    HYPOTHESES_PATH,
    ROUTED_SAMPLES_PATH,
    ROUTES_PATH,
    read_json,
)

MAX_HYPOTHESIS_PLOTS = 5
LOCAL_X_LIMITS = (-3.0, 15.0)
LOCAL_Y_LIMITS = (-8.0, 8.0)


def read_samples(last_frame):
    try:
        with np.load(ROUTED_SAMPLES_PATH, allow_pickle=False) as data:
            frame = int(data["frame"][0])
            if frame == last_frame:
                return None, last_frame
            return {key: data[key].copy() for key in data.files}, frame
    except (FileNotFoundError, OSError, ValueError, KeyError):
        return None, last_frame


def read_hypotheses(frame):
    try:
        with np.load(HYPOTHESES_PATH, allow_pickle=False) as data:
            hypothesis_frame = int(data["frame"][0])
            if hypothesis_frame < frame:
                return np.empty((0, 4), dtype=float)
            return data["particles"].copy()
    except (FileNotFoundError, OSError, ValueError, KeyError):
        return np.empty((0, 4), dtype=float)


def read_routes(frame, timeout=1.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        data = read_json(
            ROUTES_PATH,
            {"frame": -1, "routes": [], "hypotheses": []},
        )
        if data.get("frame") == frame:
            return data
        time.sleep(0.01)
    return {"frame": frame, "routes": [], "hypotheses": []}


def vehicle_vertices():
    return np.array(
        [
            [-CAR_LENGTH / 2, -CAR_WIDTH / 2],
            [-CAR_LENGTH / 2, CAR_WIDTH / 2],
            [CAR_LENGTH / 2, 0.0],
        ]
    )


def draw_vehicle(ax, color="black"):
    ax.add_patch(Polygon(vehicle_vertices(), closed=True, color=color, zorder=10))


def route_style(mode):
    color = {
        "rrt_star": "lime",
        "greedy_nn": "cyan",
        "direct": "cyan",
        "signature": "blue",
    }.get(mode, "black")
    return color, "-"


def limited_samples(samples):
    points = samples.get("all_samples", np.empty((0, 2)))
    if len(points) > 2500:
        indices = np.linspace(0, len(points) - 1, 2500, dtype=int)
        return points[indices]
    return points


def draw_graph(
    ax,
    samples,
    routes,
    cones=None,
):
    if cones is None:
        cones = samples.get("visible_cones", np.empty((0, 3)))
    cones = np.asarray(cones, dtype=float).reshape(-1, 3)
    if len(cones):
        points = cones[:, 1:3]
        ax.scatter(
            points[:, 0],
            points[:, 1],
            color="orange",
            s=35,
            zorder=5,
        )

    points = limited_samples(samples)
    if len(points):
        ax.scatter(
            points[:, 0],
            points[:, 1],
            color="magenta",
            s=2,
            alpha=0.15,
            zorder=1,
        )

    for route in routes:
        path = np.asarray(route["path"], dtype=float)
        if len(path) < 2:
            continue
        color, linestyle = route_style(route.get("mode", "signature"))
        ax.plot(
            path[:, 0],
            path[:, 1],
            color=color,
            linewidth=1.4,
            linestyle=linestyle,
            zorder=3,
        )
        if len(path) > 2:
            ax.scatter(
                path[1:-1, 0],
                path[1:-1, 1],
                color=color,
                s=10,
                alpha=0.9,
                zorder=4,
            )

    draw_vehicle(ax)
    ax.set_aspect("equal")
    ax.grid(True, linestyle=":", alpha=0.6)


def main():
    plt.ion()
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=100)
    axes = axes.ravel()
    last_frame = -1

    print("Visualizer: waiting for local frame and hypothesis data...", flush=True)

    while plt.fignum_exists(fig.number):
        samples, new_frame = read_samples(last_frame)
        if samples is None:
            time.sleep(0.05)
            plt.pause(0.01)
            continue

        route_frame = read_routes(new_frame)
        routes = route_frame.get("routes", [])
        hypothesis_graphs = {
            int(item["index"]): item
            for item in route_frame.get("hypotheses", [])
        }
        hypotheses = samples.get("hypotheses")
        if hypotheses is None:
            hypotheses = read_hypotheses(new_frame)
        hypotheses = hypotheses[:MAX_HYPOTHESIS_PLOTS]
        last_frame = new_frame

        for ax in axes:
            ax.clear()

        draw_graph(axes[0], samples, routes)
        axes[0].set_xlim(*LOCAL_X_LIMITS)
        axes[0].set_ylim(*LOCAL_Y_LIMITS)
        axes[0].set_title("Main graph (odometry-local)")
        axes[0].set_xlabel("forward [m]")
        axes[0].set_ylabel("left [m]")

        for index, pose in enumerate(hypotheses):
            ax = axes[index + 1]
            hypothesis_graph = hypothesis_graphs.get(index)
            if hypothesis_graph is None:
                ax.text(
                    0.5,
                    0.5,
                    "Waiting for hypothesis constellation",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                ax.set_axis_off()
                continue
            draw_graph(
                ax,
                samples,
                hypothesis_graph.get("routes", []),
                cones=hypothesis_graph.get("cones", []),
            )
            ax.set_xlim(*LOCAL_X_LIMITS)
            ax.set_ylim(*LOCAL_Y_LIMITS)
            ax.set_title(
                f"H{index + 1}: x={pose[0]:.2f}, y={pose[1]:.2f}, "
                f"yaw={math.degrees(pose[2]):.1f} deg"
            )
            ax.set_xlabel("forward [m]")
            ax.set_ylabel("left [m]")

        for index in range(len(hypotheses) + 1, len(axes)):
            axes[index].set_axis_off()

        cone_count = len(samples.get("visible_cones", []))
        hypothesis_route_count = sum(
            len(item.get("routes", []))
            for item in hypothesis_graphs.values()
        )
        fig.suptitle(
            f"Frame {new_frame} | Cones: {cone_count} | "
            f"Main routes: {len(routes)} | "
            f"Hypothesis routes: {hypothesis_route_count}"
        )
        plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
        plt.pause(0.03)


if __name__ == "__main__":
    main()
