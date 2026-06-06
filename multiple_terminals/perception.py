import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats.qmc import PoissonDisk
import networkx as nx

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

# perception.py
from multiprocessing.managers import BaseManager
import numpy as np
import pandas as pd
import time

# ... your existing functions stay the same ...


try:
    # In ALL three files: perception.py, environment_model.py, visualizer.py
    df = pd.read_csv("path.csv", header=None,
                 names=["label", "x", "y", "c1", "c2", "c3", "c4"])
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
if not big_orange.empty:
    car_cones = big_orange.iloc[:4]
    car_x = car_cones["x"].mean()
    car_y = car_cones["y"].mean()
else:
    car_x, car_y = df["x"].mean(), df["y"].mean()


def sampling_rng2(df, b_length=7, b_width=7):
    k = 30
    r = np.random.uniform(0.05, 0.5, k)
    theta = np.random.uniform(0, 2*np.pi, k)
    cone = np.column_stack((r * np.cos(theta), r * np.sin(theta)))
    
    global_points = df[["x", "y"]].to_numpy()
    global_rng = nx.Graph()
    seen_cone_ids = set()
    hypothesis_db = {}
    matched_pairs = []
    
    sampler = PoissonDisk(d=2, radius=0.05, seed=42)
    base_block = sampler.fill_space()
    base_block[:, 0] *= b_length
    base_block[:, 1] *= b_width
    base_block[:, 0] -= b_length / 2
    base_block[:, 1] -= b_width / 2
    return global_points, global_rng, seen_cone_ids, hypothesis_db, matched_pairs, base_block, cone

def perception(car_x, car_y, car_heading, seen_cone_ids, df):
    theta_rot = -car_heading 
    local_cones = []

    for label in df["label"].unique():
        subset = df[df["label"] == label]
        dx = subset["x"] - car_x
        dy = subset["y"] - car_y
        local_x = dx * np.cos(theta_rot) - dy * np.sin(theta_rot)
        local_y = dx * np.sin(theta_rot) + dy * np.cos(theta_rot)

        temp_df = pd.DataFrame({
            "cone_id": subset["cone_id"].values,
            "label": subset["label"].values,
            "x": local_x.values,
            "y": local_y.values
        })
        local_cones.append(temp_df)

    local_df = pd.concat(local_cones, ignore_index=True)
    
    cones_in_box = local_df[
        (local_df["x"] >= box_start_x) &
        (local_df["x"] <= box_start_x + box_length) &
        (local_df["y"] >= box_start_y) &
        (local_df["y"] <= box_width + box_start_y)
    ].copy()

    visible_ids = set(cones_in_box["cone_id"])
    newly_seen = visible_ids - seen_cone_ids
    if newly_seen:
        seen_cone_ids.update(newly_seen)

    cone_lookup = local_df.set_index("cone_id")[["x", "y"]].to_dict("index")
    return local_df, cones_in_box, cone_lookup, theta_rot

def detect_cones_fast(local_df, forward_ids, L_d=4.0):
    if not forward_ids:
        return 0.0

    subset = local_df[local_df["cone_id"].isin(forward_ids)]
    blue = subset[subset["label"].str.contains("blue", na=False)]
    yellow = subset[subset["label"].str.contains("yellow", na=False)]

    if not blue.empty:
        blue = blue.nlargest(4, "x")
    if not yellow.empty:
        yellow = yellow.nlargest(4, "x")

    if not blue.empty and not yellow.empty:
        pairs = []
        for _, b in blue.iterrows():
            x_diffs = np.abs(yellow["x"] - b["x"])
            if x_diffs.empty: 
                continue
            nearest_y = yellow.loc[x_diffs.idxmin()]
            mx = (b["x"] + nearest_y["x"]) / 2
            my = (b["y"] + nearest_y["y"]) / 2
            dist = np.hypot(mx, my)
            pairs.append((mx, my, dist))

        if not pairs:
            return 0.0

        target_horizon = L_d * 1.5  
        best = min(pairs, key=lambda p: abs(p[2] - target_horizon))
        
        tx, ty = best[0], best[1]
        alpha = np.arctan2(ty, tx)
        wheelbase = 1.25
        return np.arctan2(2.0 * wheelbase * np.sin(alpha), best[2])

    elif not blue.empty:
        return np.arctan2(blue["y"].mean() - 1.2, blue["x"].mean())
    elif not yellow.empty:
        return np.arctan2(yellow["y"].mean() + 1.2, yellow["x"].mean())
    else:
        return 0.0
    
class Vehicle:
    def __init__(self, x, y, v):
        self.x = x
        self.y = y
        self.yaw = 0.0
        self.v = v
        self.delta = 0.0
        self.L = 1.25          
        self.max_steer = 0.45  

    def update(self, throttle, steering_target, dt):
        substeps = SUBSTEPS
        sub_dt = dt / substeps
        for _ in range(substeps):
            self.delta += 0.25 * (steering_target - self.delta)
            self.delta = np.clip(self.delta, -self.max_steer, self.max_steer)
            yaw_rate = (self.v / self.L) * np.tan(self.delta)
            self.yaw += yaw_rate * sub_dt
            self.x += self.v * np.cos(self.yaw) * sub_dt
            self.y += self.v * np.sin(self.yaw) * sub_dt

# -----------------------------------
# INITIALIZE SIMULATION GRAPHICS & CLASS
# -----------------------------------

class QueueManager(BaseManager):
    pass

QueueManager.register('get_perception_queue')
QueueManager.register('get_env_queue')

if __name__ == '__main__':
    manager = QueueManager(address=('localhost', 50000), authkey=b'racecar')
    manager.connect()
    perception_q = manager.get_perception_queue()

    # Load data
    try:
    # In ALL three files: perception.py, environment_model.py, visualizer.py
        df = pd.read_csv("path.csv", header=None,
                    names=["label", "x", "y", "c1", "c2", "c3", "c4"])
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
    # ... your init code ...
    vehicle_state = {'x': car_x, 'y': car_y, 'yaw': 0.0}
    seen_cone_ids = set()


# perception.py — full working main block

if __name__ == '__main__':
    import time

    while True:
        try:
            manager = QueueManager(address=('localhost', 50000), authkey=b'racecar')
            manager.connect()
            perception_q = manager.get_perception_queue()
            print("Perception connected.")

            vehicle = Vehicle(car_x, car_y, SPEED)
            seen_cone_ids = set()

            while True:
                try:
                    # 1. Run perception
                    local_df, cones_in_box, cone_lookup, theta_rot = perception(
                        vehicle.x, vehicle.y, vehicle.yaw, seen_cone_ids, df
                    )

                    # 2. Compute steering locally (fastest, no round-trip needed)
                    forward_ids = set(
                        row["cone_id"] for _, row in cones_in_box.iterrows()
                        if cone_lookup[row["cone_id"]]["x"] > 0
                    )
                    steering = detect_cones_fast(local_df, forward_ids, L_d=L_d)

                    # 3. Update vehicle
                    vehicle.update(throttle=0, steering_target=steering, dt=DT)

                    # 4. Send data to environment_model
                    perception_q.put({
                        'local_df': local_df,
                        'cones_in_box': cones_in_box,
                        'cone_lookup': cone_lookup,
                        'theta_rot': theta_rot,
                        'vehicle': {
                            'x': vehicle.x,
                            'y': vehicle.y,
                            'yaw': vehicle.yaw
                        }
                    })

                    time.sleep(DT)

                except EOFError:
                    print("Lost connection. Reconnecting...")
                    break

        except ConnectionRefusedError:
            print("Queue server not running. Retrying in 3s...")
            time.sleep(3)
