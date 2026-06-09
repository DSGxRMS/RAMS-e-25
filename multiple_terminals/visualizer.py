import numpy as np
from matplotlib.patches import Polygon
import matplotlib.pyplot as plt
import pandas as pd

DT = 0.02         # Physics timestep
SUBSTEPS = 5     # Substeps per frame
SPEED = 15
b_length = 7
b_width = 7
car_length = 1.5
car_width = 1.0
L_d = 4.0        # Lookahead distance

box_length = b_length
box_width = b_width
box_start_x = car_length / 2
box_start_y = -box_width / 2

plt.ion()

# visualizer.py
from multiprocessing.managers import BaseManager
import matplotlib.pyplot as plt

# ... your existing plotting() function stays the same ...

# -----------------------------------
# READ & INITIALIZE TRACK DATA
# -----------------------------------
# Mock creation or replacement for path.csv for verification
try:
    df = pd.read_csv("path.csv")
    df.columns = ["label", "x", "y", "c1", "c2", "c3", "c4"]
except FileNotFoundError:
    # Fallback to structural dummy data if file does not exist locally
    print("path.csv not found, building synthetic track schema...")
    df = pd.DataFrame({
        "label": ["big_orange"]*4 + ["blue"]*10 + ["yellow"]*10,
        "x": list(np.linspace(0, 4, 4)) + list(np.linspace(5, 50, 10)) + list(np.linspace(5, 50, 10)),
        "y": [0.5, -0.5, 0.2, -0.2] + list(np.sin(np.linspace(0, 10, 10)) + 3) + list(np.sin(np.linspace(0, 10, 10)) - 3),
        "c1": 0, "c2": 0, "c3": 0, "c4": 0
    })

df = df[(df["x"] != 0) & (df["y"] != 0)].reset_index(drop=True)
df["cone_id"] = df.index

color_map = {"big_orange": 'orange', "blue": 'blue', "yellow": 'yellow'}

# Initialize Global Car Starting Coordinates
big_orange = df[df["label"] == "big_orange"]

plotted_cones = []

def plotting(car_x, car_y, car_heading, theta_rot, df, cones_in_box, world_grid_points, cone, global_ax, local_ax, local_rng, rng_cone_lookup, trajectory_x, trajectory_y):
    # Global / Local scatter transformations

    for idx_a, idx_b in local_rng.edges():
        if idx_a in rng_cone_lookup and idx_b in rng_cone_lookup:
            p1 = rng_cone_lookup[idx_a]
            p2 = rng_cone_lookup[idx_b]
            local_ax.plot([p1["x"], p2["x"]], [p1["y"], p2["y"]],
                            linewidth=1, alpha=0.7, color='cyan')
    for label in df["label"].unique():
        subset = df[df["label"] == label]
        dx = subset["x"] - car_x
        dy = subset["y"] - car_y
        local_x = dx * np.cos(theta_rot) - dy * np.sin(theta_rot)
        local_y = dx * np.sin(theta_rot) + dy * np.cos(theta_rot)
        
        global_ax.scatter(subset["x"], subset["y"], color=color_map.get(label, "black"), s=20)
        local_ax.scatter(local_x, local_y, color=color_map.get(label, "black"), s=20)

    # Local Seamless Tracking Grid Calculation
    g_dx = world_grid_points[:, 0] - car_x
    g_dy = world_grid_points[:, 1] - car_y
    local_grid_x = g_dx * np.cos(theta_rot) - g_dy * np.sin(theta_rot)
    local_grid_y = g_dx * np.sin(theta_rot) + g_dy * np.cos(theta_rot)

    numeric_cols = ['cone_id', 'x', 'y']
    cones_in_box[numeric_cols] = cones_in_box[numeric_cols].astype(float)

    for i, r in cones_in_box.iterrows():
        local_grid_x = np.concatenate([local_grid_x, cone[:, 0] + r['x']])
        local_grid_y = np.concatenate([local_grid_y, cone[:, 1] + r['y']])
        plotted_cones.append(r['cone_id'])

    local_ax.scatter(local_grid_x, local_grid_y, color='magenta', s=3, alpha=0.5)

    # Vehicle Transformations and Bounding Patches
    R = np.array([[np.cos(car_heading), -np.sin(car_heading)], [np.sin(car_heading), np.cos(car_heading)]])
    local_car_pts = np.array([[-car_length/2, -car_width/2], [-car_length/2, car_width/2], [car_length/2, 0]])
    rotated_car_pts = (local_car_pts @ R.T) + [car_x, car_y]

    local_box_pts = np.array([[box_start_x, box_start_y], [box_start_x, box_width+box_start_y], 
                              [box_start_x + box_length, box_start_y+box_width], [box_start_x + box_length, box_start_y]])
    rotated_box_pts = (local_box_pts @ R.T) + [car_x, car_y]

    global_ax.add_patch(Polygon(rotated_car_pts, closed=True, color="black"))
    global_ax.add_patch(Polygon(rotated_box_pts, closed=True, edgecolor='green', facecolor='none', linestyle='--'))

    # Plot view limits setup
    global_ax.plot(trajectory_x, trajectory_y, color="black", linewidth=1)
    global_ax.set_xlim(df["x"].min() - 5, df["x"].max() + 5)
    global_ax.set_ylim(df["y"].min() - 5, df["y"].max() + 5)
    global_ax.set_title("Global Track View")
    global_ax.set_aspect('equal')

    local_ax.set_xlim(box_start_x, box_length + box_start_x)
    local_ax.set_ylim(box_start_y, box_width + box_start_y)
    local_ax.set_title("Local Planner View (Seamless Tracking)")
    local_ax.set_aspect('equal')

def plotting_loop(plot_queue):
    fig, (global_ax, local_ax) = plt.subplots(1, 2, figsize=(14, 7), dpi=100)
    while True:

        plot_data = plot_queue.get()
        plotting( plot_data['car_x'], plot_data['car_y'], plot_data['car_heading'], plot_data['theta_rot'], df, plot_data['cones_in_box'], plot_data['world_grid_points'], plot_data['cone'], global_ax, local_ax, plot_data['local_rng'], plot_data['rng_cone_lookup'], plot_data['trajectory_x'], plot_data['trajectory_y'] )
        plt.pause(0.001)


class QueueManager(BaseManager):
    pass

QueueManager.register('get_perception_queue')
QueueManager.register('get_env_queue')

if __name__ == '__main__':
    manager = QueueManager(address=('localhost', 50000), authkey=b'racecar')
    manager.connect()
    env_q = manager.get_env_queue()

    fig, (global_ax, local_ax) = plt.subplots(1, 2, figsize=(14, 7))
    plt.ion()
    trajectory_x, trajectory_y = [], []

    while True:
        if not env_q.empty():
            data = env_q.get_nowait()
            v = data['vehicle']
            trajectory_x.append(v['x'])
            trajectory_y.append(v['y'])
            global_ax.clear()
            local_ax.clear()
            plotting(
                v['x'], v['y'], v['yaw'], data['theta_rot'],
                df, data['cones_in_box'], data['world_grid_points'],
                data['cone'], global_ax, local_ax,
                data['local_rng'], data['rng_cone_lookup'],
                trajectory_x, trajectory_y
            )
            plt.pause(0.01)