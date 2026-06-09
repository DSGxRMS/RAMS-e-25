import json
import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from slam_core import (
    BOX_LENGTH,
    BOX_WIDTH,
    CAR_LENGTH,
    CAR_WIDTH,
    ROUTES_PATH,
    SAMPLES_PATH,
    VehicleState,
    cones_in_view,
    initial_state,
    local_cones,
    load_track,
    read_json,
    steering_error,
    step_state,
    write_state,
)


COLOR_MAP = {
    "big_orange": "orange",
    "blue": "blue",
    "yellow": "yellow",
}


def read_samples(frame):
    try:
        with np.load(SAMPLES_PATH, allow_pickle=False) as data:
            copied = {key: data[key].copy() for key in data.files}
    except (FileNotFoundError, OSError, ValueError):
        return None
    if int(copied["frame"][0]) != frame:
        return None
    return copied


def read_routes(frame):
    data = read_json(ROUTES_PATH, {"frame": -1, "routes": []})
    if data.get("frame") != frame:
        return []
    return data.get("routes", [])


def wait_for_routes(frame, timeout=1.5):
    deadline = time.time() + timeout
    while time.time() < deadline:
        routes = read_routes(frame)
        if routes:
            return routes
        time.sleep(0.01)
    return read_routes(frame)


def draw_vehicle(global_ax, state: VehicleState):
    rot = np.array(
        [
            [np.cos(state.heading), -np.sin(state.heading)],
            [np.sin(state.heading), np.cos(state.heading)],
        ]
    )
    local_car = np.array(
        [[-CAR_LENGTH / 2, -CAR_WIDTH / 2], [-CAR_LENGTH / 2, CAR_WIDTH / 2], [CAR_LENGTH / 2, 0]]
    )
    local_box = np.array(
        [
            [CAR_LENGTH / 2, -BOX_WIDTH / 2],
            [CAR_LENGTH / 2, BOX_WIDTH / 2],
            [CAR_LENGTH / 2 + BOX_LENGTH, BOX_WIDTH / 2],
            [CAR_LENGTH / 2 + BOX_LENGTH, -BOX_WIDTH / 2],
        ]
    )
    origin = [state.car_x, state.car_y]
    global_ax.add_patch(Polygon(local_car @ rot.T + origin, closed=True, color="black"))
    global_ax.add_patch(
        Polygon(local_box @ rot.T + origin, closed=True, edgecolor="green", facecolor="none", linestyle="--")
    )


def main():
    plt.ion()
    df = load_track()
    state = initial_state(df)
    write_state(state)
    trajectory_x = [state.car_x]
    trajectory_y = [state.car_y]
    fig, (global_ax, local_ax) = plt.subplots(1, 2, figsize=(14, 7), dpi=100)

    while plt.fignum_exists(fig.number):
        local_df = local_cones(df, state)
        error = steering_error(local_df)
        state = step_state(state, error)
        write_state(state)
        trajectory_x.append(state.car_x)
        trajectory_y.append(state.car_y)

        samples = None
        for _ in range(120):
            samples = read_samples(state.frame)
            if samples is not None:
                break
            time.sleep(0.01)

        routes = wait_for_routes(state.frame)
        local_df = local_cones(df, state)
        visible = cones_in_view(local_df)

        global_ax.clear()
        local_ax.clear()
        for label in df["label"].unique():
            subset = df[df["label"] == label]
            global_ax.scatter(subset["x"], subset["y"], color=COLOR_MAP.get(label, "black"), s=20)
        for label in local_df["label"].unique():
            subset = local_df[local_df["label"] == label]
            local_ax.scatter(subset["x"], subset["y"], color=COLOR_MAP.get(label, "black"), s=20)

        if samples is not None:
            pts = samples["all_samples"]
            if len(pts) > 1800:
                idx = np.linspace(0, len(pts) - 1, 1800, dtype=int)
                pts = pts[idx]
            local_ax.scatter(pts[:, 0], pts[:, 1], color="magenta", s=2, alpha=0.12)

        for route in routes:
            path = np.asarray(route["path"], dtype=float)
            if len(path) < 2:
                continue
            color = {
                "rrt_star": "lime",
                "greedy_nn": "cyan",
                "direct": "orange",
                "signature": "black",
            }.get(route["mode"], "white")
            linestyle = "--" if route["mode"] == "direct" else "-"
            local_ax.plot(path[:, 0], path[:, 1], color=color, linewidth=1.3, linestyle=linestyle)
            if len(path) > 2:
                local_ax.scatter(path[1:-1, 0], path[1:-1, 1], color=color, s=8, alpha=0.9)

        draw_vehicle(global_ax, state)
        global_ax.plot(trajectory_x, trajectory_y, color="black", linewidth=1)
        global_ax.set_xlim(df["x"].min() - 5, df["x"].max() + 5)
        global_ax.set_ylim(df["y"].min() - 5, df["y"].max() + 5)
        global_ax.set_title("Global Track View")
        global_ax.set_aspect("equal")

        local_ax.set_xlim(CAR_LENGTH, BOX_LENGTH + CAR_LENGTH)
        local_ax.set_ylim(-BOX_WIDTH / 2, BOX_WIDTH / 2)
        local_ax.set_title(f"Local View | frame={state.frame} visible={len(visible)} routes={len(routes)}")
        local_ax.set_aspect("equal")

        plt.tight_layout()
        plt.pause(0.03)


if __name__ == "__main__":
    main()
