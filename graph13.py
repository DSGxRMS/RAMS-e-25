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
SPEED= 5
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

def circle_segment_intersect(p1, p2, center, r):
    """
    Returns the intersection point of segment p1->p2
    with a circle at `center` of radius `r`, or None.
    Picks the intersection with the larger t (further along the segment).
    """
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    fx, fy = p1[0] - center[0], p1[1] - center[1]

    a = dx*dx + dy*dy
    b = 2*(fx*dx + fy*dy)
    c = fx*fx + fy*fy - r*r
    disc = b*b - 4*a*c

    if disc < 0 or a == 0:
        return None

    sqrt_disc = np.sqrt(disc)
    t1 = (-b - sqrt_disc) / (2*a)
    t2 = (-b + sqrt_disc) / (2*a)

    # Prefer t2 (further along edge), fallback to t1
    for t in (t2, t1):
        if 0.0 <= t <= 1.0:
            return (p1[0] + t*dx, p1[1] + t*dy)
    return None

def get_midline_segments(local_df, forward_ids, cone_lookup):
    """
    Pairs each blue cone with nearest yellow cone from forward_ids.
    Returns list of (midpoint_x, midpoint_y) sorted by x (distance ahead).
    """
    forward_df = local_df[local_df["cone_id"].isin(forward_ids)].copy()
    blue   = forward_df[forward_df["label"].str.contains("blue",   na=False)]
    yellow = forward_df[forward_df["label"].str.contains("yellow", na=False)]

    if blue.empty or yellow.empty:
        return []

    midpoints = []
    for _, b in blue.iterrows():
        # nearest yellow to this blue cone
        dists = np.sqrt((yellow["x"] - b["x"])**2 + (yellow["y"] - b["y"])**2)
        nearest = yellow.loc[dists.idxmin()]
        mx = (b["x"] + nearest["x"]) / 2
        my = (b["y"] + nearest["y"]) / 2
        midpoints.append((mx, my))

    # Sort by x so segments go forward
    midpoints.sort(key=lambda p: p[0])
    return midpoints

def get_midline_segments(local_df, forward_ids, cone_lookup, lateral_max=6.0, forward_tolerance=2.0):
    """
    Pairs blue cones with yellow cones that are laterally across — not behind or diagonally far.
    lateral_max: max allowed y-separation between a pair
    forward_tolerance: how much x-difference is allowed between paired cones
    """
    forward_df = local_df[local_df["cone_id"].isin(forward_ids)].copy()
    blue   = forward_df[forward_df["label"].str.contains("blue",   na=False)]
    yellow = forward_df[forward_df["label"].str.contains("yellow", na=False)]

    if blue.empty or yellow.empty:
        return []

    midpoints = []
    for _, b in blue.iterrows():
        bx, by = b["x"], b["y"]

        # Only consider yellows that are:
        # 1. At roughly the same x (forward position) — not behind or far ahead
        # 2. Within lateral_max in y separation
        candidates = yellow[
            (np.abs(yellow["x"] - bx) <= forward_tolerance) &
            (np.abs(yellow["y"] - by) <= lateral_max)
        ]

        if candidates.empty:
            # Relax forward constraint but keep lateral constraint
            candidates = yellow[np.abs(yellow["y"] - by) <= lateral_max]

        if candidates.empty:
            continue

        # Among valid candidates pick nearest
        dists = np.sqrt((candidates["x"] - bx)**2 + (candidates["y"] - by)**2)
        nearest = candidates.loc[dists.idxmin()]

        mx = (bx + nearest["x"]) / 2
        my = (by + nearest["y"]) / 2
        midpoints.append((mx, my))

    midpoints.sort(key=lambda p: p[0])

    # Remove duplicate or very close midpoints
    filtered = [midpoints[0]] if midpoints else []
    for pt in midpoints[1:]:
        if np.sqrt((pt[0] - filtered[-1][0])**2 + (pt[1] - filtered[-1][1])**2) > 0.5:
            filtered.append(pt)

    return filtered

def detect_cones_lookahead(local_df, forward_ids, cone_lookup, L_d=4.0):
    """
    Same logic as detect_cones but only uses cones near L_d ahead,
    not all cones in the box.
    """
    if not forward_ids:
        return detect_cones(local_df)

    # Filter to cones roughly at lookahead distance
    target_cones = []
    for cone_id in forward_ids:
        pos = cone_lookup[cone_id]
        dist = np.sqrt(pos["x"]**2 + pos["y"]**2)
        if abs(dist - L_d) < L_d * 0.8:   # within 80% of L_d
            target_cones.append(cone_id)

    if not target_cones:
        # Nothing near L_d, just use all forward cones
        target_cones = list(forward_ids)

    subset = local_df[local_df["cone_id"].isin(target_cones)]
    blue   = subset[subset["label"].str.contains("blue",   na=False)]
    yellow = subset[subset["label"].str.contains("yellow", na=False)]

    if not blue.empty and not yellow.empty:
        tx = (blue["x"].mean() + yellow["x"].mean()) / 2
        ty = (blue["y"].mean() + yellow["y"].mean()) / 2
        return np.arctan2(ty, tx)
    elif not blue.empty:
        return np.arctan2(blue["y"].mean() - 1, blue["x"].mean())
    elif not yellow.empty:
        return np.arctan2(yellow["y"].mean() + 1, yellow["x"].mean())
    else:
        return detect_cones(local_df)


def detect_cones_fast(local_df, forward_ids, cone_lookup, L_d=4.0, n_furthest=2):
    if not forward_ids:
        return 0.0

    subset = local_df[local_df["cone_id"].isin(forward_ids)]
    blue   = subset[subset["label"].str.contains("blue",   na=False)]
    yellow = subset[subset["label"].str.contains("yellow", na=False)]

    if not blue.empty:
        blue = blue.nlargest(n_furthest, "x")
    if not yellow.empty:
        yellow = yellow.nlargest(n_furthest, "x")

    if not blue.empty and not yellow.empty:
        pairs = []
        for _, b in blue.iterrows():
            x_diffs = np.abs(yellow["x"] - b["x"])
            nearest_y = yellow.loc[x_diffs.idxmin()]
            mx = (b["x"] + nearest_y["x"]) / 2
            my = (b["y"] + nearest_y["y"]) / 2
            dist = np.sqrt(mx**2 + my**2)  # distance from car
            pairs.append((mx, my, dist))

        if not pairs:
            return 0.0

        # Pick pair closest to L_d, not the furthest
        best = min(pairs, key=lambda p: abs(p[2] - L_d))
        tx, ty = best[0], best[1]
        return np.arctan2(ty, tx)

    elif not blue.empty:
        return np.arctan2(blue["y"].mean() - 1, blue["x"].mean())
    elif not yellow.empty:
        return np.arctan2(yellow["y"].mean() + 1, yellow["x"].mean())
    else:
        return 0.0

def get_midline_lookahead(midpoints, L_d_min=3.0, L_d_max=20.0, L_d_step=0.5):
    """
    Casts expanding circle from car origin through midpoint segments.
    """
    if len(midpoints) < 2:
        # Only one midpoint — just return it if it's ahead
        if midpoints and midpoints[0][0] > 0:
            return midpoints[0], L_d_min
        return None, None

    center = np.array([0.0, 0.0])

    L_d = L_d_min
    while L_d <= L_d_max:
        candidates = []

        # Intersect circle with each consecutive midpoint segment
        for i in range(len(midpoints) - 1):
            p1 = np.array(midpoints[i])
            p2 = np.array(midpoints[i + 1])
            pt = circle_segment_intersect(p1, p2, center, L_d)
            if pt is not None:
                candidates.append(pt)

        if candidates:
            best = max(candidates, key=lambda p: p[0])
            return best, L_d

        L_d += L_d_step

    # Last resort — return the furthest midpoint directly
    furthest = max(midpoints, key=lambda p: p[0])
    return furthest, L_d_max

def get_rng_lookahead(local_rng, rng_cone_lookup, rng_id_to_label, speed,
                      L_d_min=1.0, L_d_max=20.0, L_d_step=0.5):
    center = np.array([0.0, 0.0])
    # Minimum lookahead scales with speed
    L_d_min = max(1.5, 0.8 * speed)   # e.g. speed=4 → L_d_min=3.2
    L_d = L_d_min
    while L_d <= L_d_max:
        candidates = []

        for idx_a, idx_b in local_rng.edges():
            if idx_a not in rng_cone_lookup or idx_b not in rng_cone_lookup:
                continue

            label_a = rng_id_to_label.get(idx_a, "")
            label_b = rng_id_to_label.get(idx_b, "")

            # Only use cross edges between blue and yellow
            is_cross = (
                ("blue" in label_a and "yellow" in label_b) or
                ("yellow" in label_a and "blue" in label_b)
            )
            if not is_cross:
                continue

            p1 = np.array([rng_cone_lookup[idx_a]["x"], rng_cone_lookup[idx_a]["y"]])
            p2 = np.array([rng_cone_lookup[idx_b]["x"], rng_cone_lookup[idx_b]["y"]])

            pt = circle_segment_intersect(p1, p2, center, L_d)
            if pt is not None:
                candidates.append(pt)

        if candidates:
            avg_x = np.mean([p[0] for p in candidates])
            avg_y = np.mean([p[1] for p in candidates])
            return (avg_x, avg_y), L_d

        L_d += L_d_step

    return None, None

def stanley_steering(car_heading, car_x, car_y, target_x, target_y,
                     next_x, next_y, speed, k=1.0):
    """
    Stanley controller steering.
    k: cross-track error gain — increase for tighter tracking
    """
    # Heading error — difference between car heading and path direction
    path_heading = np.arctan2(next_y - target_y, next_x - target_x)
    heading_error = path_heading - car_heading
    # Normalize to [-pi, pi]
    heading_error = (heading_error + np.pi) % (2 * np.pi) - np.pi

    # Cross-track error — perpendicular distance from car to path
    dx = target_x - car_x
    dy = target_y - car_y
    cross_track = np.cross([np.cos(car_heading), np.sin(car_heading)], [dx, dy])

    # Stanley law
    speed_safe = max(speed, 0.5)   # avoid division by zero
    steer = heading_error + np.arctan2(k * cross_track, speed_safe)
    return np.clip(steer, -np.radians(30), np.radians(30))


class Vehicle:

    def __init__(self, x, y, v):
        self.x = x
        self.y = y
        self.yaw = 0

        self.v = v
        self.delta = 0

        self.L = 1.25

    def update(
        self,
        throttle,
        steering_target,
        dt
    ):

        self.v += throttle*dt

        self.delta += 0.1*(
            steering_target-self.delta
        )

        yaw_rate = (
            self.v/self.L
        )*np.tan(self.delta)

        self.yaw += yaw_rate*dt
        self.x += self.v*np.cos(self.yaw)*dt
        self.y += self.v*np.sin(self.yaw)*dt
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
#         midpoints = get_midline_segments(local_df, forward_ids, cone_lookup)
#         midpoints = [p for p in midpoints if abs(p[1]) <= 3.0]

#         # Convert best midpoint to global frame and store
#         if midpoints:
#             # Take the midpoint closest to L_d ahead
#             best_local = min(midpoints, key=lambda p: abs(
#                 np.sqrt(p[0]**2 + p[1]**2) - max(1.5, 0.8 * vehicle.v)
#             ))

#             # Transform back to global frame
#             lx, ly = best_local
#             gx = car_x + lx * np.cos(car_heading) - ly * np.sin(car_heading)
#             gy = car_y + lx * np.sin(car_heading) + ly * np.cos(car_heading)

#             # Only add if far enough from last stored point (avoid duplicates)
#             if not centerline_x or np.sqrt(
#                 (gx - centerline_x[-1])**2 + (gy - centerline_y[-1])**2
#             ) > 0.3:
#                 centerline_x.append(gx)
#                 centerline_y.append(gy)
#                 if len(centerline_x) > CENTERLINE_MAX:
#                     centerline_x.pop(0)
#                     centerline_y.pop(0)



#         # Draw midpoints
#         for mx, my in midpoints:
#             local_ax.scatter(mx, my, color='lime', s=30, zorder=4)

#         # Draw midpoint path
#         if len(midpoints) > 1:
#             mxs, mys = zip(*midpoints)
#             local_ax.plot(mxs, mys, color='lime', linewidth=1, alpha=0.6)

# # Try centerline steering first if we have enough points
#         used_centerline = False

#         if len(centerline_x) >= MIN_CENTERLINE_POINTS:
#             # Find nearest centerline point to car
#             cl_pts = np.array(list(zip(centerline_x, centerline_y)))
#             dists_to_car = np.sqrt(
#                 (cl_pts[:, 0] - car_x)**2 + (cl_pts[:, 1] - car_y)**2
#             )
#             nearest_idx = np.argmin(dists_to_car)

#             # Walk forward from nearest point until we reach L_d
#             L_d_target = max(1.5, 0.8 * vehicle.v)
#             target_global = None

#             for i in range(nearest_idx, len(cl_pts)):
#                 d = np.sqrt(
#                     (cl_pts[i, 0] - car_x)**2 + (cl_pts[i, 1] - car_y)**2
#                 )
#                 if d >= L_d_target:
#                     target_global = cl_pts[i]
#                     break

#             # Fallback to furthest point if nothing found at L_d
#             if target_global is None and len(cl_pts) > 0:
#                 target_global = cl_pts[min(nearest_idx + 10, len(cl_pts) - 1)]

#             if target_global is not None:
#                 # Find the next centerline point after target for heading reference
#                 target_dist = np.sqrt(
#                     (cl_pts[:, 0] - target_global[0])**2 +
#                     (cl_pts[:, 1] - target_global[1])**2
#                 )
#                 target_idx = np.argmin(target_dist)
#                 next_idx = min(target_idx + 1, len(cl_pts) - 1)
#                 next_global = cl_pts[next_idx]

#                 raw_steering = stanley_steering(
#                     car_heading, car_x, car_y,
#                     target_global[0], target_global[1],
#                     next_global[0], next_global[1],
#                     vehicle.v, k=1.5
#                 )
#                 smoothed_steering += 0.15 * (raw_steering - smoothed_steering)
#                 steering_adjustment = smoothed_steering
#                 used_centerline = True

#                 # Visualise
#                 dx = target_global[0] - car_x
#                 dy = target_global[1] - car_y
#                 tx = dx * np.cos(-car_heading) - dy * np.sin(-car_heading)
#                 ty = dx * np.sin(-car_heading) + dy * np.cos(-car_heading)
#                 local_ax.scatter(tx, ty, color='gold', s=80, zorder=5)
#                 local_ax.plot([0, tx], [0, ty], color='gold', linewidth=1.5, alpha=0.8)

#         # Fallback to midpoint lookahead if centerline not ready
#         if not used_centerline:
#             # Detect sharpness from recent heading change
#             heading_change = abs(car_heading - prev_heading)   # add prev_heading before loop
#             prev_heading = car_heading                          # update each frame

#             # Tighten lookahead on sharp turns
#             if heading_change > np.radians(3):    # actively turning
#                 L_d_min = 1.0
#                 L_d_max = 4.0
#             else:                                  # straight
#                 L_d_min = max(1.5, 0.8 * vehicle.v)
#                 L_d_max = 20.0

#             lookahead_target, L_d_used = get_midline_lookahead(
#                 midpoints, L_d_min=L_d_min, L_d_max=L_d_max
#             )
#             if lookahead_target is not None:
#                 tx, ty = lookahead_target
#                 alpha = np.arctan2(ty, tx)
#                 raw_steering = np.arctan2(
#                     2 * vehicle.L * np.sin(alpha), L_d_used
#                 )
#                 raw_steering = np.clip(raw_steering, -np.radians(30), np.radians(30))
#                 smoothed_steering += 0.15 * (raw_steering - smoothed_steering)
#                 steering_adjustment = smoothed_steering
#             else:
#                 steering_adjustment = detect_cones(local_df)

#     else:
#         steering_adjustment = detect_cones(local_df)

    # MAX_STEER = np.radians(30)  # tune this — 30 degrees is a good start   
    # smoothed_steering += 0.15 * (raw_steering - smoothed_steering)
    # steering_adjustment = smoothed_steering
    steering_adjustment = detect_cones_fast(local_df, forward_ids, cone_lookup, n_furthest=2)
    vehicle.update(throttle=0, steering_target=steering_adjustment, dt=0.1)
    car_x = vehicle.x
    car_y = vehicle.y
    car_heading = vehicle.yaw
    # for _ in range(SUBSTEPS):
    #     vehicle.update(throttle=0, steering_target=steering_adjustment, dt=DT)
    # steer_error = abs(steering_adjustment - vehicle.delta)
    # lag = 0.4 if steer_error > np.radians(10) else 0.1   # respond faster on sharp turns

    # for _ in range(SUBSTEPS):
    #     vehicle.update(throttle=0, steering_target=steering_adjustment, dt=DT, lag=lag)
    # car_x = vehicle.x
    # car_y = vehicle.y
    # car_heading = vehicle.yaw
    # car_x = vehicle.x
    # car_y = vehicle.y
    # car_heading = vehicle.yaw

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