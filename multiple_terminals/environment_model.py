import numpy as np
import networkx as nx
from scipy.stats.qmc import PoissonDisk
from scipy.spatial.distance import cdist
import pandas as pd
box_length = 7
box_width = 7

# environment_model.py
from multiprocessing.managers import BaseManager
import time

# ... your existing functions stay the same ...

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

def build_rng(points):
    n = len(points)
    D = cdist(points, points)
    G = nx.Graph()
    for i in range(n):
        G.add_node(i)
    for i in range(n):
        for j in range(i+1, n):
            dij = D[i, j]
            keep_edge = True
            for k in range(n):
                if k == i or k == j:
                    continue
                if max(D[i, k], D[j, k]) < dij:
                    keep_edge = False
                    break
            if keep_edge:
                G.add_edge(i, j)
    return G

def rng_and_sampling(car_x, car_y, base_block, cone_lookup, cones_in_box):
    grid_idx_x = int(np.floor(car_x / box_length))
    grid_idx_y = int(np.floor(car_y / box_width))
    local_rng = nx.Graph()
    rng_cone_lookup = {}
    grid_list = []
    for grid_x in range(grid_idx_x - 2, grid_idx_x + 3):
        for grid_y in range(grid_idx_y - 2, grid_idx_y + 3):
            shifted_block = base_block.copy()
            shifted_block[:, 0] += grid_x * box_length
            shifted_block[:, 1] += grid_y * box_width
            grid_list.append(shifted_block)
            
    world_grid_points = np.vstack(grid_list)

    forward_ids = set(
        row["cone_id"] for _, row in cones_in_box.iterrows()
        if cone_lookup[row["cone_id"]]["x"] > 0
    )

    if len(forward_ids) > 1:
        visible_cone_coords = []
        visible_cone_id_map = {}

        for idx, cone_id in enumerate(sorted(forward_ids)):
            cone_pos = cone_lookup[cone_id]
            visible_cone_coords.append([cone_pos["x"], cone_pos["y"]])
            visible_cone_id_map[idx] = cone_id

        visible_cone_coords = np.array(visible_cone_coords)
        local_rng = build_rng(visible_cone_coords)

        rng_cone_lookup = {}
        for idx in range(len(visible_cone_id_map)):
            cone_id = visible_cone_id_map[idx]
            rng_cone_lookup[idx] = {
                "x": cone_lookup[cone_id]["x"],
                "y": cone_lookup[cone_id]["y"]
            }

                
    return world_grid_points, forward_ids, local_rng, rng_cone_lookup


class QueueManager(BaseManager):
    pass

QueueManager.register('get_perception_queue')
QueueManager.register('get_env_queue')

if __name__ == '__main__':
    manager = QueueManager(address=('localhost', 50000), authkey=b'racecar')
    manager.connect()
    perception_q = manager.get_perception_queue()
    env_q = manager.get_env_queue()

    # Init base_block once
    _, _, _, _, _, base_block, cone = sampling_rng2(df)

    while True:
        data = perception_q.get()   # blocks until perception sends data
        world_grid_points, forward_ids, local_rng, rng_cone_lookup = rng_and_sampling(
            data['vehicle']['x'], data['vehicle']['y'],
            base_block, data['cone_lookup'], data['cones_in_box']
        )
        env_q.put({
            **data,                  # pass perception data forward too
            'world_grid_points': world_grid_points,
            'forward_ids': forward_ids,
            'local_rng': local_rng,
            'rng_cone_lookup': rng_cone_lookup,
            'cone': cone
        })