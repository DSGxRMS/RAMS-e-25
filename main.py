import pandas as pd
from matplotlib.patches import Polygon, Circle
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats.qmc import PoissonDisk
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
import networkx as nx
from scipy.spatial.distance import euclidean
from scipy.linalg import eigh

# -----------------------------------
# INTERACTIVE MODE
# -----------------------------------
plt.ion()

# -----------------------------------
# READ CSV
# -----------------------------------
df = pd.read_csv("C:/SGMH-SLAM/track.csv", header=None)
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
box_length = 4.0
box_width = 5.0
car_length = 1.5
car_width = 1.0
car_speed = 0.1
car_heading = 0.0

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
global_rng = None  # Will be computed from detected cones
hypothesis_db = {}  # Store hypotheses: {cone_id: {"spectrum": [...], "neighbors": [...], "invariants": {...}}}
matched_pairs = []  # Store matched cone pairs across observations


# -----------------------------------
# STATIC BLOCK GENERATION (Sample Once, Use Everywhere)
# -----------------------------------
sampler = PoissonDisk(d=2, radius=0.05, seed=42)  # Fixed seed for perfect consistency
base_block = sampler.fill_space()
base_block[:, 0] *= box_length
base_block[:, 1] *= box_width

# Center the base block pattern around its own local origin
base_block[:, 0] -= box_length / 2
base_block[:, 1] -= box_width / 2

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
        (local_df["x"] >= car_length/2) &
        (local_df["x"] <= car_length/2 + box_length) &
        (local_df["y"] >= -box_width/2) &
        (local_df["y"] <= box_width/2)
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


# -----------------------------------
# MAIN LOOP
# -----------------------------------
while True:
    if not plt.fignum_exists(fig.number):
        break

    global_ax.clear()
    local_ax.clear()

    # 1. Update global position
    car_x += car_speed * np.cos(car_heading)
    car_y += car_speed * np.sin(car_heading)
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
        (local_df["x"] >= car_length/2) &
        (local_df["x"] <= car_length/2 + box_length) &
        (local_df["y"] >= -box_width/2) &
        (local_df["y"] <= box_width/2)
    ]

    visible_ids = set(cones_in_box["cone_id"])

    # Fast lookup table
    cone_lookup = (
        local_df
        .set_index("cone_id")[["x", "y"]]
        .to_dict("index")
    )

    # -----------------------------------
    # RNG-BASED CONSTELLATION PIPELINE
    # -----------------------------------

    # 1. BUILD RNG FROM DETECTED CONES
    if len(visible_ids) > 1:
        visible_cone_coords = []
        visible_cone_id_map = {}
        
        for idx, cone_id in enumerate(sorted(visible_ids)):
            cone_pos = cone_lookup[cone_id]
            visible_cone_coords.append([cone_pos["x"], cone_pos["y"]])
            visible_cone_id_map[idx] = cone_id
        
        visible_cone_coords = np.array(visible_cone_coords)
        local_rng = build_rng(visible_cone_coords)
        
        # 2. DRAW RNG EDGES (route via sampled points)
        # Prepare sampled points in local frame for routing
        g_dx = world_grid_points[:, 0] - car_x
        g_dy = world_grid_points[:, 1] - car_y
        local_grid_x = g_dx * np.cos(theta_rot) - g_dy * np.sin(theta_rot)
        local_grid_y = g_dx * np.sin(theta_rot) + g_dy * np.cos(theta_rot)
        local_grid_pts = np.vstack([local_grid_x, local_grid_y]).T

        if len(local_grid_pts) > 0:
            tree = cKDTree(local_grid_pts)

        for edge in local_rng.edges():
            idx_a, idx_b = edge
            cone_id_a = visible_cone_id_map[idx_a]
            cone_id_b = visible_cone_id_map[idx_b]

            p1 = cone_lookup[cone_id_a]
            p2 = cone_lookup[cone_id_b]
            p1_loc = np.array([p1["x"], p1["y"]])
            p2_loc = np.array([p2["x"], p2["y"]])

            # Find sampled points roughly along the line segment p1->p2
            seg_vec = p2_loc - p1_loc
            seg_len2 = np.dot(seg_vec, seg_vec)
            if seg_len2 == 0:
                continue

            # Query candidate samples near the segment midpoint as a quick filter
            mid = (p1_loc + p2_loc) * 0.5
            radius = max(1.0, np.sqrt(seg_len2))  # adaptive radius
            candidate_idx = tree.query_ball_point(mid, r=radius) if len(local_grid_pts) > 0 else []

            samples_on_seg = []
            for ci in candidate_idx:
                s = local_grid_pts[ci]
                # projection parameter t along segment
                t = np.dot(s - p1_loc, seg_vec) / seg_len2
                if t < 0 or t > 1:
                    continue
                # perpendicular distance to segment
                proj = p1_loc + t * seg_vec
                dist_to_line = np.linalg.norm(s - proj)
                if dist_to_line <= 1.0:  # threshold in meters
                    samples_on_seg.append((t, s))

            # Sort by progress along the segment
            samples_on_seg.sort(key=lambda x: x[0])

            # Build polyline: cone -> sampled points -> cone
            xs = [p1_loc[0]]
            ys = [p1_loc[1]]
            for _, s in samples_on_seg:
                xs.append(s[0])
                ys.append(s[1])
            xs.append(p2_loc[0])
            ys.append(p2_loc[1])

            # If no sample points found, fall back to straight connection
            if len(xs) < 2:
                xs = [p1_loc[0], p2_loc[0]]
                ys = [p1_loc[1], p2_loc[1]]

            local_ax.plot(xs, ys, linewidth=1, alpha=0.8, color='cyan')

            # draw small markers for sampled points used
            for _, s in samples_on_seg:
                local_ax.scatter(s[0], s[1], color='magenta', s=6)
        
        # 3. BUILD GLOBAL RNG AND STORE HYPOTHESES
        global_cone_coords = df[["x", "y"]].to_numpy()
        global_rng = build_rng(global_cone_coords)
        
        # Store hypotheses and attempt matching for each visible cone
        for cone_id in visible_ids:
            # Store/update hypothesis
            store_hypothesis(cone_id, global_rng, df)
            
            # Attempt to match constellation
            if len(hypothesis_db) > 1:  # Need at least 2 hypotheses to match
                matches = match_constellation(cone_id, global_rng, df)
                
                # Visualize matches
                if matches and matches[0][1] > 0.7:  # High confidence match
                    matched_id = matches[0][0]
                    if cone_id in visible_ids and matched_id in df["cone_id"].values:
                        matched_pair = (min(cone_id, matched_id), max(cone_id, matched_id))
                        if matched_pair not in matched_pairs:
                            matched_pairs.append(matched_pair)
                            print(f"Match found: Cone {cone_id} <-> Cone {matched_id} (confidence: {matches[0][1]:.3f})")

    # 4. Dynamic Steering Update
    steering_adjustment = detect_cones(local_df)
    car_heading += steering_adjustment 

    # 5. TRANSFORM THE SEAMLESS WORLD GRID TO CAR LOCAL VIEW
    # Translate the dynamic grid patch to the car center, then rotate it
    g_dx = world_grid_points[:, 0] - car_x
    g_dy = world_grid_points[:, 1] - car_y
    
    local_grid_x = g_dx * np.cos(theta_rot) - g_dy * np.sin(theta_rot)
    local_grid_y = g_dx * np.sin(theta_rot) + g_dy * np.cos(theta_rot)

    # Plot the perfectly smooth tracking grid
    local_ax.scatter(local_grid_x, local_grid_y, color='magenta', s=3, alpha=0.5)

    # 6. Global Geometry Calculations (Vehicle & Bounding Box)
    R = np.array([[np.cos(car_heading), -np.sin(car_heading)], [np.sin(car_heading), np.cos(car_heading)]])
    local_car_pts = np.array([[-car_length/2, -car_width/2], [-car_length/2, car_width/2], [car_length/2, 0]])
    rotated_car_pts = (local_car_pts @ R.T) + [car_x, car_y]

    local_box_pts = np.array([[car_length/2, -box_width/2], [car_length/2, box_width/2], 
                              [car_length/2 + box_length, box_width/2], [car_length/2 + box_length, -box_width/2]])
    rotated_box_pts = (local_box_pts @ R.T) + [car_x, car_y]

    # Drawing Patches
    global_ax.add_patch(Polygon(rotated_car_pts, closed=True, color="black"))
    global_ax.add_patch(Polygon(rotated_box_pts, closed=True, edgecolor='green', facecolor='none', linestyle='--'))

    # 7. Plot Styling & Limits
    global_ax.plot(trajectory_x, trajectory_y, color="black", linewidth=1)
    global_ax.set_xlim(df["x"].min() - 5, df["x"].max() + 5)
    global_ax.set_ylim(df["y"].min() - 5, df["y"].max() + 5)
    global_ax.set_title("Global Track View")
    global_ax.set_aspect('equal')

    # Keep viewport tightly locked right in front of the car frame
    local_ax.set_xlim(car_length, box_length + car_length)
    local_ax.set_ylim(-box_width/2, box_width/2)
    local_ax.set_title("Local Planner View (Seamless Tracking)")
    local_ax.set_aspect('equal')

    plt.tight_layout()
    plt.pause(0.01)