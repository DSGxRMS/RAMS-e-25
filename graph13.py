import pandas as pd
from matplotlib.patches import Polygon, Circle
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats.qmc import PoissonDisk
from scipy.spatial.distance import cdist
import networkx as nx
from scipy.spatial.distance import euclidean
from scipy.linalg import eigh
from collections import deque
from scipy.interpolate import splprep, splev

centerline_x = []
centerline_y = []
MIN_CENTERLINE_POINTS = 5      # need at least this many before trusting it
CENTERLINE_MAX = 500           # cap buffer size
DT = 0.02        # smaller timestep
SUBSTEPS = 5     # run 5 physics steps per visual frame (same real time, more accurate)
smoothed_steering = 0.0 
# -----------------------------------
# INTERACTIVE MODE
# -----------------------------------
plt.ion()

# -----------------------------------
# READ CSV
# -----------------------------------
df = pd.read_csv("path.csv")
df.columns = ["label", "x", "y", "c1", "c2", "c3", "c4"]
df = df[(df["x"] != 0) & (df["y"] != 0)]
df = df.reset_index(drop=True)
df["cone_id"] = df.index

# -----------------------------------
# COLOR MAP
# -----------------------------------
color_map = {
    "big_orange":'orange',
    "blue":'blue',
    "yellow":'yellow'
}

# -----------------------------------
# SIMULATION & VEHICLE PARAMETERS
# -----------------------------------
b_length = 7
b_width = 7
car_length = 1.5
car_width = 1.0
car_heading=0.0
# Before the loop
smoothed_steering = 0.0
SMOOTH_ALPHA = 0.15   # lower = smoother but slower response, 0.1-0.2 is good
L_d = 4.0   # metres — tune this relative to your track scale
SPEED= 15
plotted_cones=[]
smoothed_steering = 0.0
prev_heading=0
# Initialize car position
big_orange = df[df["label"] == "big_orange"]
if not big_orange.empty:
    car_cones = big_orange.iloc[:4]
    car_x = car_cones["x"].mean()
    car_y = car_cones["y"].mean()
else:
    car_x, car_y = df["x"].mean(), df["y"].mean()

trajectory_x = [car_x]
trajectory_y = [car_y]

# -----------------------------------
# HYPOTHESIS STORAGE & RNG INITIALIZATION
# -----------------------------------

global_points = df[["x", "y"]].to_numpy()
global_rng = nx.Graph()
seen_cone_ids = set()
hypothesis_db = {}  # Store hypotheses: {cone_id: {"spectrum": [...], "neighbors": [...], "invariants": {...}}}
matched_pairs = []  # Store matched cone pairs across observations


# -----------------------------------
# STATIC BLOCK GENERATION (Sample Once, Use Everywhere)
# -----------------------------------
sampler = PoissonDisk(d=2, radius=0.05, seed=42)  # Fixed seed for perfect consistency
base_block = sampler.fill_space()
base_block[:, 0] *= b_length
base_block[:, 1] *= b_width

# Center the base block pattern around its own local origin
base_block[:, 0] -= b_length / 2
base_block[:, 1] -= b_width / 2

k = 30

r = np.random.uniform(0.05, 0.5, k)
theta = np.random.uniform(0, 2*np.pi, k)

cone = np.column_stack((
    r * np.cos(theta),
    r * np.sin(theta)
))


# -----------------------------------
# RUNNING GRID INDEXES
# -----------------------------------
# Track which block coordinates the car is currently floating over
current_idx_x = 0
current_idx_y = 0

# -----------------------------------
# CREATE FIGURE
# -----------------------------------
fig, (global_ax, local_ax) = plt.subplots(1, 2, figsize=(14, 7), dpi=100)

# -----------------------------------
# DETECT CONES FUNCTION
# -----------------------------------
def detect_cones(local_df):
    cones_in_box = local_df[
        (local_df["x"] >= box_start_x) &
        (local_df["x"] <= box_start_x + box_length) &
        (local_df["y"] >= box_start_y) &
        (local_df["y"] <= box_width+ box_start_y)
    ]
    blue_cones = cones_in_box[cones_in_box["label"].str.contains("blue", na=False)]
    yellow_cones = cones_in_box[cones_in_box["label"].str.contains("yellow", na=False)]
    
    if not blue_cones.empty and not yellow_cones.empty:
        steering_error = np.arctan2((blue_cones["y"].mean() + yellow_cones["y"].mean()) / 2, 
                                    (blue_cones["x"].mean() + yellow_cones["x"].mean()) / 2)
    elif not blue_cones.empty:
        steering_error = np.arctan2(blue_cones["y"].mean() - 1, blue_cones["x"].mean())
    elif not yellow_cones.empty:
        steering_error = np.arctan2(yellow_cones["y"].mean() + 1, yellow_cones["x"].mean())
    else:
        steering_error = 0
    return steering_error


# -----------------------------------
# BUILD RNG FUNCTION
# -----------------------------------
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

# -----------------------------------
# COMPUTE GRAPH SPECTRUM FUNCTION
# -----------------------------------
def compute_graph_spectrum(graph, num_eigenvalues=5):
    """
    Compute the spectral signature of a graph using Laplacian eigenvalues.
    Returns sorted eigenvalues (graph spectrum) and eigenvectors.
    """
    if len(graph.nodes()) == 0:
        return np.array([]), None
    
    L = nx.laplacian_matrix(graph, nodelist=sorted(graph.nodes())).toarray()
    eigenvalues, eigenvectors = eigh(L)
    
    # Sort by eigenvalues (ascending)
    idx = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    # Return top eigenvalues (skip first trivial zero eigenvalue)
    n_eig = min(num_eigenvalues + 1, len(eigenvalues))
    return eigenvalues[1:n_eig], eigenvectors[:, 1:n_eig]

# -----------------------------------
# COMPUTE LOCAL INVARIANT CONSTELLATION
# -----------------------------------
def compute_local_constellation(graph, cone_id, neighbor_order=2):
    """
    Extract local invariant features around a cone.
    Returns neighborhood cone ids, distances, and local graph spectrum.
    """
    if cone_id not in graph.nodes():
        return [], [], np.array([])
    
    # Get k-hop neighborhood
    neighbors = {cone_id}
    current_layer = {cone_id}
    
    for _ in range(neighbor_order):
        next_layer = set()
        for node in current_layer:
            next_layer.update(graph.neighbors(node))
        neighbors.update(next_layer)
        current_layer = next_layer
    
    neighbor_list = sorted(list(neighbors))
    subgraph = graph.subgraph(neighbor_list).copy()
    
    # Compute spectrum of local subgraph
    spectrum, _ = compute_graph_spectrum(subgraph, num_eigenvalues=5)
    
    return neighbor_list, subgraph, spectrum

# -----------------------------------
# STORE HYPOTHESIS
# -----------------------------------
def store_hypothesis(cone_id, rng_graph, global_df):
    """
    Store constellation hypothesis for a cone.
    """
    if cone_id not in rng_graph.nodes():
        return
    
    neighbor_list, subgraph, spectrum = compute_local_constellation(rng_graph, cone_id)
    
    # Compute relative positions and distances
    cone_pos = global_df.loc[cone_id, ["x", "y"]].values
    relative_positions = {}
    distances = {}
    
    for neighbor_id in neighbor_list:
        if neighbor_id != cone_id:
            neighbor_pos = global_df.loc[neighbor_id, ["x", "y"]].values
            rel_pos = neighbor_pos - cone_pos
            dist = euclidean(cone_pos, neighbor_pos)
            relative_positions[neighbor_id] = rel_pos
            distances[neighbor_id] = dist
    
    hypothesis_db[cone_id] = {
        "spectrum": spectrum,
        "neighbors": neighbor_list,
        "relative_positions": relative_positions,
        "distances": distances,
        "subgraph": subgraph
    }

# -----------------------------------
# MATCH CONSTELLATION WITH HYPOTHESIS
# -----------------------------------
def match_constellation(cone_id, rng_graph, global_df, spectrum_tolerance=0.1, distance_tolerance=0.2):
    """
    Try to match a detected cone's constellation with stored hypotheses.
    Returns list of (hypothesis_id, confidence) tuples.
    """
    if cone_id not in rng_graph.nodes():
        return []
    
    neighbor_list, subgraph, current_spectrum = compute_local_constellation(rng_graph, cone_id)
    
    matches = []
    
    for hypothesis_id, hyp_data in hypothesis_db.items():
        hyp_spectrum = hyp_data["spectrum"]
        
        # Compare spectrum signatures
        if len(current_spectrum) == 0 or len(hyp_spectrum) == 0:
            continue
        
        if len(current_spectrum) != len(hyp_spectrum):
            continue
        
        spectrum_diff = np.mean(np.abs(current_spectrum - hyp_spectrum))
        spectrum_match = spectrum_diff < spectrum_tolerance
        
        if spectrum_match:
            # Validate with distance consistency
            confidence = 1.0 - min(spectrum_diff, 1.0)
            matches.append((hypothesis_id, confidence))
    
    return sorted(matches, key=lambda x: x[1], reverse=True)


def detect_cones_lookahead(local_df, forward_ids, cone_lookup, L_d=4.0):
    """
    Looks further down the horizon as speed climbs to prepare for turns early.
    """
    if not forward_ids:
        return detect_cones(local_df)

    # Scale lookahead distance dynamically with vehicle velocity.
    # Higher speeds need to target corridor midpoints further away.
    dynamic_L_d = max(L_d * 1.5, 6.5)

    target_cones = []
    for cone_id in forward_ids:
        pos = cone_lookup[cone_id]
        dist = np.hypot(pos["x"], pos["y"])
        if abs(dist - dynamic_L_d) < dynamic_L_d * 0.4:
            target_cones.append(cone_id)

    if not target_cones:
        target_cones = list(forward_ids)

    subset = local_df[local_df["cone_id"].isin(target_cones)]
    blue   = subset[subset["label"].str.contains("blue",   na=False)]
    yellow = subset[subset["label"].str.contains("yellow", na=False)]

    if not blue.empty and not yellow.empty:
        tx = (blue["x"].mean() + yellow["x"].mean()) / 2
        ty = (blue["y"].mean() + yellow["y"].mean()) / 2
        
        # Pure Pursuit geometric angle computation
        alpha = np.arctan2(ty, tx)
        wheelbase = 1.25
        return np.arctan2(2.0 * wheelbase * np.sin(alpha), np.hypot(tx, ty))
        
    elif not blue.empty:
        return np.arctan2(blue["y"].mean() - 1.4, blue["x"].mean())
    elif not yellow.empty:
        return np.arctan2(yellow["y"].mean() + 1.4, yellow["x"].mean())
    else:
        return detect_cones(local_df)


def detect_cones_fast(local_df, forward_ids, cone_lookup, L_d=4.0, n_furthest=2):
    """
    Executes the active control pipeline for the main simulation loop.
    """
    if not forward_ids:
        return 0.0

    subset = local_df[local_df["cone_id"].isin(forward_ids)]
    blue   = subset[subset["label"].str.contains("blue",   na=False)]
    yellow = subset[subset["label"].str.contains("yellow", na=False)]

    if not blue.empty:
        blue = blue.nlargest(4, "x")
    if not yellow.empty:
        yellow = yellow.nlargest(4, "x")

    if not blue.empty and not yellow.empty:
        pairs = []
        for _, b in blue.iterrows():
            x_diffs = np.abs(yellow["x"] - b["x"])
            if x_diffs.empty: continue
            nearest_y = yellow.loc[x_diffs.idxmin()]
            mx = (b["x"] + nearest_y["x"]) / 2
            my = (b["y"] + nearest_y["y"]) / 2
            dist = np.hypot(mx, my)
            pairs.append((mx, my, dist))

        if not pairs:
            return 0.0

        # Push target horizon outwards relative to track limits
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
        self.L = 1.25          # Wheelbase
        self.max_steer = 0.45  # Limit steering to ~25 degrees to maintain high-speed traction

    def update(self, throttle, steering_target, dt):
        """
        Sub-stepped kinematic bicycle model.
        Splits the incoming massive dt (0.1s) into smaller chunks 
        to prevent tracking overshoot at maximum velocity.
        """
        # Split heavy physics frames into 5 micro-steps (e.g., 0.1s becomes 0.02s per step)
        substeps = 5
        sub_dt = dt / substeps

        for _ in range(substeps):
            # Model steering actuator rate limit (smoothes out violent snapping/weaving)
            self.delta += 0.25 * (steering_target - self.delta)
            self.delta = np.clip(self.delta, -self.max_steer, self.max_steer)

            # Kinematic equations
            yaw_rate = (self.v / self.L) * np.tan(self.delta)
            self.yaw += yaw_rate * sub_dt
            self.x += self.v * np.cos(self.yaw) * sub_dt
            self.y += self.v * np.sin(self.yaw) * sub_dt
vehicle=Vehicle(car_x, car_y, SPEED)
# -----------------------------------
# MAIN LOOP
# -----------------------------------
while True:
    box_length = (
        b_length
        # + np.random.normal(-0.2,0.2)
    )

    box_width = (
        b_width
        # + np.random.normal(-0.2,0.2)
    )
    x_noise = np.random.normal(0, 0.2)
    y_noise = np.random.normal(0, 0.2)
    box_start_x=car_length/2
    box_start_y=-box_width/2

    if not plt.fignum_exists(fig.number):
        break

    global_ax.clear()
    local_ax.clear()


    trajectory_x.append(car_x)
    trajectory_y.append(car_y)

    # 2. SEAMLESS COUPLING LOGIC (Expanded to 5x5 Grid for Full Rotational Coverage)
    # Determine which grid cell the center of the car is floating over
    grid_idx_x = int(np.floor(car_x / box_length))
    grid_idx_y = int(np.floor(car_y / box_width))

    # Construct a local 5x5 block matrix (2 padding blocks on all sides)
    # This guarantees that a rotated car frame never clips out of the sampled zone.
    grid_list = []
    for grid_x in range(grid_idx_x - 2, grid_idx_x + 3):
        for grid_y in range(grid_idx_y - 2, grid_idx_y + 3):
            shifted_block = base_block.copy()
            # Position the blocks out into world space intervals
            shifted_block[:, 0] += grid_x * box_length
            shifted_block[:, 1] += grid_y * box_width
            grid_list.append(shifted_block)
            
    world_grid_points = np.vstack(grid_list)

    # 3. Transform global cones to vehicle's local frame
    local_cones = []
    theta_rot = -car_heading 

    for label in df["label"].unique():
        subset = df[df["label"] == label]
        dx = subset["x"] - car_x
        dy = subset["y"] - car_y
        local_x = dx * np.cos(theta_rot) - dy * np.sin(theta_rot)
        local_y = dx * np.sin(theta_rot) + dy * np.cos(theta_rot)

        temp_df = pd.DataFrame({"cone_id": subset["cone_id"].values,
                                "label": subset["label"].values,
                                "x": local_x.values,
                                "y": local_y.values
                                })
        local_cones.append(temp_df)

        global_ax.scatter(subset["x"], subset["y"], color=color_map.get(label, "black"), s=20)
        local_ax.scatter(local_x, local_y, color=color_map.get(label, "black"), s=20)

    local_df = pd.concat(local_cones, ignore_index=True)

    # -----------------------------------
    # CONES INSIDE BOUNDING BOX
    # -----------------------------------

    cones_in_box = local_df[
        (local_df["x"] >= box_start_x) &
        (local_df["x"] <= box_start_x + box_length) &
        (local_df["y"] >= box_start_y) &
        (local_df["y"] <= box_width +box_start_y)
    ].copy()

    visible_ids = set(cones_in_box["cone_id"])

    newly_seen = visible_ids - seen_cone_ids
    if newly_seen:
        seen_cone_ids.update(newly_seen)
        observed_ids = sorted(seen_cone_ids)
        observed_coords = df.loc[observed_ids, ["x", "y"]].to_numpy()

        if len(observed_coords) > 1:
            raw_rng = build_rng(observed_coords)
            global_rng = nx.Graph()
            for node_idx in raw_rng.nodes():
                global_rng.add_node(observed_ids[node_idx])
            for idx_a, idx_b in raw_rng.edges():
                global_rng.add_edge(observed_ids[idx_a], observed_ids[idx_b])

    # Fast lookup table
    cone_lookup = (
        local_df
        .set_index("cone_id")[["x", "y"]]
        .to_dict("index")
    )

    # -----------------------------------
    # RNG-BASED CONSTELLATION PIPELINE
    # -----------------------------------
    # After computing visible_ids, filter to only cones ahead of the car
    forward_ids = set(
        row["cone_id"]
        for _, row in cones_in_box.iterrows()
        if cone_lookup[row["cone_id"]]["x"] > 0   # positive x = ahead in local frame
    )

    # 1. BUILD RNG FROM DETECTED CONES
    if len(forward_ids) > 1:
        visible_cone_coords = []
        visible_cone_id_map = {}

        for idx, cone_id in enumerate(sorted(forward_ids)):
            cone_pos = cone_lookup[cone_id]
            visible_cone_coords.append([cone_pos["x"], cone_pos["y"]])
            visible_cone_id_map[idx] = cone_id

        visible_cone_coords = np.array(visible_cone_coords)
        local_rng = build_rng(visible_cone_coords)

        # Draw RNG edges
        rng_cone_lookup = {}
        for idx in range(len(visible_cone_id_map)):
            cone_id = visible_cone_id_map[idx]
            rng_cone_lookup[idx] = {
                "x": cone_lookup[cone_id]["x"],
                "y": cone_lookup[cone_id]["y"]
            }
            p1 = rng_cone_lookup[idx]

        for idx_a, idx_b in local_rng.edges():
            if idx_a in rng_cone_lookup and idx_b in rng_cone_lookup:
                p1 = rng_cone_lookup[idx_a]
                p2 = rng_cone_lookup[idx_b]
                local_ax.plot([p1["x"], p2["x"]], [p1["y"], p2["y"]],
                              linewidth=1, alpha=0.7, color='cyan')

        # Compute midpoints and lookahead
    steering_adjustment = detect_cones_fast(local_df, forward_ids, cone_lookup, n_furthest=2)
    vehicle.update(throttle=0, steering_target=steering_adjustment, dt=0.1)
    car_x = vehicle.x
    car_y = vehicle.y
    car_heading = vehicle.yaw

    # 5. TRANSFORM THE SEAMLESS WORLD GRID TO CAR LOCAL VIEW
    # Translate the dynamic grid patch to the car center, then rotate it
    g_dx = world_grid_points[:, 0] - car_x
    g_dy = world_grid_points[:, 1] - car_y
    
    local_grid_x = g_dx * np.cos(theta_rot) - g_dy * np.sin(theta_rot)
    local_grid_y = g_dx * np.sin(theta_rot) + g_dy * np.cos(theta_rot)
    # Create a list of the columns you actually need to do math on
    numeric_cols = ['cone_id' ,'x', 'y']

    # Convert ONLY those columns, while keeping the rest of the DataFrame as-is
    cones_in_box[numeric_cols] = cones_in_box[numeric_cols].astype(float)

    # Now run your loop without .astype(float) on the entire thing
    for i, r in cones_in_box.iterrows():
        local_grid_x = np.concatenate([local_grid_x, cone[:, 0] + r['x']])
        local_grid_y = np.concatenate([local_grid_y, cone[:, 1] + r['y']])
        plotted_cones.append(r['cone_id'])
    # Plot the perfectly smooth tracking grid
    local_ax.scatter(local_grid_x, local_grid_y, color='magenta', s=3, alpha=0.5)

    # 6. Global Geometry Calculations (Vehicle & Bounding Box)
    R = np.array([[np.cos(car_heading), -np.sin(car_heading)], [np.sin(car_heading), np.cos(car_heading)]])
    local_car_pts = np.array([[-car_length/2, -car_width/2], [-car_length/2, car_width/2], [car_length/2, 0]])
    rotated_car_pts = (local_car_pts @ R.T) + [car_x, car_y]

    local_box_pts = np.array([[box_start_x, box_start_y], [box_start_x, box_width+box_start_y], 
                              [box_start_x + box_length, box_start_y+box_width], [box_start_x + box_length, box_start_y]])
    rotated_box_pts = (local_box_pts @ R.T) + [car_x, car_y]

    # Drawing Patches
    global_ax.add_patch(Polygon(rotated_car_pts, closed=True, color="black"))
    global_ax.add_patch(Polygon(rotated_box_pts, closed=True, edgecolor='green', facecolor='none', linestyle='--'))

    # 7. Plot Styling & Limits
        # After the if/else block, always draw centerline on global view
    if len(centerline_x) > 1:
        global_ax.plot(centerline_x, centerline_y,
                       color='lime', linewidth=1.5,
                       alpha=0.7, label='centerline')
    global_ax.plot(trajectory_x, trajectory_y, color="black", linewidth=1)
    global_ax.set_xlim(df["x"].min() - 5, df["x"].max() + 5)
    global_ax.set_ylim(df["y"].min() - 5, df["y"].max() + 5)
    global_ax.set_title("Global Track View")
    global_ax.set_aspect('equal')

    # Keep viewport tightly locked right in front of the car frame
    local_ax.set_xlim(box_start_x, box_length + box_start_x)
    local_ax.set_ylim(box_start_y, box_width+ box_start_y)
    local_ax.set_title("Local Planner View (Seamless Tracking)")
    local_ax.set_aspect('equal')

    plt.tight_layout()
    plt.pause(0.01)