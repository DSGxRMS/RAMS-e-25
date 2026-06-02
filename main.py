import pandas as pd
from matplotlib.patches import Polygon
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats.qmc import PoissonDisk
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
import networkx as nx
from scipy.spatial.distance import euclidean

# enable interactive plotting
plt.ion()

# load track data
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

# runtime state used by the planner and sampler
used_sample_indices = set()


# build a reusable sample grid
sampler = PoissonDisk(d=2, radius=0.03, seed=42)  # higher-density global sampling
base_block = sampler.fill_space()
base_block[:, 0] *= box_length
base_block[:, 1] *= box_width

# Center the base block pattern around its own local origin
base_block[:, 0] -= box_length / 2
base_block[:, 1] -= box_width / 2

# Magnetic-field-style sampling parameters around cones
cone_field_num_rays = 24
cone_field_samples_per_ray = 14
cone_field_inner_radius = 0.02
cone_field_dense_radius = 0.18
cone_field_outer_radius = 0.7
cone_field_dense_exponent = 2.0
cone_field_outer_exponent = 6.0


def generate_magnetic_field_samples(centers,
                                    dense_radius=cone_field_dense_radius,
                                    num_rays=cone_field_num_rays,
                                    samples_per_ray=cone_field_samples_per_ray,
                                    inner_radius=cone_field_inner_radius,
                                    outer_radius=cone_field_outer_radius,
                                    dense_exponent=cone_field_dense_exponent,
                                    outer_exponent=cone_field_outer_exponent,
                                    jitter_angle=0.12,
                                    jitter_radius=0.04):
    """
    Generate sample points around cones with a high-density core near each cone,
    and much lower density farther away.
    """
    centers = np.asarray(centers, dtype=float)
    if centers.size == 0:
        return np.empty((0, 2))

    if centers.ndim == 1:
        centers = centers.reshape(1, 2)

    dists = cdist(centers, centers)
    np.fill_diagonal(dists, np.inf)
    nearest_dist = np.min(dists, axis=1)

    samples = []
    dense_angles = np.linspace(0, 2 * np.pi, num_rays, endpoint=False)
    outer_angles = np.linspace(0, 2 * np.pi, max(6, num_rays // 3), endpoint=False)

    for idx, center in enumerate(centers):
        max_radius = outer_radius
        if np.isfinite(nearest_dist[idx]):
            max_radius = min(outer_radius, nearest_dist[idx] * 0.65)

        max_dense = min(dense_radius, max_radius)

        # dense core around the cone
        for angle in dense_angles:
            for step in range(samples_per_ray):
                t = step / max(1, samples_per_ray - 1)
                radius = inner_radius + (max_dense - inner_radius) * (t ** dense_exponent)
                radius += np.random.normal(scale=jitter_radius * (1.0 - t))
                radius = np.clip(radius, inner_radius, max_dense)
                theta = angle + np.random.uniform(-jitter_angle, jitter_angle)
                samples.append(center + np.array([radius * np.cos(theta),
                                                 radius * np.sin(theta)]))

        # sparse outer band beyond the dense core
        if max_radius > max_dense + 1e-6:
            for angle in outer_angles:
                for step in range(samples_per_ray // 3):
                    t = step / max(1, max(1, samples_per_ray // 3) - 1)
                    radius = max_dense + (max_radius - max_dense) * (t ** outer_exponent)
                    radius += np.random.normal(scale=jitter_radius * 0.5 * (1.0 - t))
                    radius = np.clip(radius, max_dense, max_radius)
                    theta = angle + np.random.uniform(-jitter_angle, jitter_angle)
                    samples.append(center + np.array([radius * np.cos(theta),
                                                     radius * np.sin(theta)]))

    return np.vstack(samples)


# create figure layout
fig, (global_ax, local_ax) = plt.subplots(1, 2, figsize=(14, 7), dpi=100)

# local cone detection helper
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


# build a relative neighborhood graph from visible cone points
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


# RRT for high-density regions around cones
def rrt_path_planning(start, goal, samples, max_iterations=150, step_size=0.15, goal_threshold=0.15):
    """
    Rapidly-exploring Random Tree for local path planning within dense radius regions.
    Returns path as list of points, or None if planning fails.
    """
    if len(samples) == 0:
        return None

    tree = cKDTree(samples)
    nodes = [start.copy()]
    parent = {0: None}
    
    for iteration in range(max_iterations):
        # goal-biased sampling
        if np.random.random() < 0.2:
            rand_pt = goal.copy()
        else:
            rand_pt = samples[np.random.randint(len(samples))].copy()
        
        # find nearest node in tree
        dist, nearest_idx = tree.query(rand_pt)
        nearest_node = nodes[nearest_idx]
        
        # extend toward random point
        direction = rand_pt - nearest_node
        dist_to_rand = np.linalg.norm(direction)
        if dist_to_rand > 1e-6:
            new_node = nearest_node + (direction / dist_to_rand) * min(step_size, dist_to_rand)
        else:
            continue
        
        # check if new node is in sample set (validity)
        neighbor_idx = tree.query_ball_point(new_node, r=0.08)
        if len(neighbor_idx) == 0:
            continue
        
        # add to tree
        nodes.append(new_node)
        parent[len(nodes) - 1] = nearest_idx
        
        # check if goal is reachable
        if np.linalg.norm(new_node - goal) <= goal_threshold:
            nodes.append(goal)
            parent[len(nodes) - 1] = len(nodes) - 2
            
            # backtrack to build path
            path = []
            node_idx = len(nodes) - 1
            while node_idx is not None:
                path.append(nodes[node_idx])
                node_idx = parent.get(node_idx)
            path.reverse()
            return path
    
    return None


# main planner loop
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

    # build a seamless 5x5 sample patch around the car
    # determine which grid cell the car center occupies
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

    # find cones inside the local view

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

    # route RNG edges through sampled points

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

        cone_field_points = np.empty((0, 2))
        if not cones_in_box.empty:
            cone_centers = cones_in_box[['x', 'y']].to_numpy()
            cone_field_points = generate_magnetic_field_samples(cone_centers)
            if cone_field_points.size > 0:
                local_grid_pts = np.vstack([local_grid_pts, cone_field_points])

        if len(local_grid_pts) > 0:
            tree = cKDTree(local_grid_pts)

        # Reset used sample indices each frame, but keep it global across edges in the same frame
        used_sample_indices.clear()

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

            # Check if both endpoints are within dense radius of each other
            dist_p1_p2 = np.sqrt(seg_len2)
            both_in_dense = dist_p1_p2 <= (2 * cone_field_dense_radius)
            
            if both_in_dense and cone_field_points.size > 0:
                # Use RRT for dense-radius path
                rrt_result = rrt_path_planning(p1_loc, p2_loc, cone_field_points, 
                                               max_iterations=150, step_size=0.12)
                if rrt_result and len(rrt_result) > 1:
                    xs = [pt[0] for pt in rrt_result]
                    ys = [pt[1] for pt in rrt_result]
                    local_ax.plot(xs, ys, linewidth=1.5, alpha=0.9, color='lime')
                    for pt in rrt_result[1:-1]:
                        local_ax.scatter(pt[0], pt[1], color='cyan', s=5)
                    continue

            # Greedy sampled-point routing from p1_loc -> p2_loc (for outer regions)
            # Parameters
            step_radius = 4.5  # Larger search radius to find nearby samples
            corridor_radius = 3.5  # Wider corridor to accept more viable routing points
            corridor_t_buffer = 0.1  # Allow points slightly beyond endpoints
            goal_threshold = 0.3
            max_backtrack = 1.0  # Allow some lateral/slight backward steps
            max_iterations = 200

            # Precompute for corridor checks (segment defined by p1_loc->p2_loc)
            seg_len = np.sqrt(seg_len2)
            if seg_len == 0:
                continue
            seg_dir = seg_vec / seg_len

            path_pts = [p1_loc.copy()]
            current_pt = p1_loc.copy()
            current_dist_to_goal = np.linalg.norm(current_pt - p2_loc)

            success = False
            iterations = 0

            while iterations < max_iterations:
                iterations += 1

                # If goal is within reach, finish
                if np.linalg.norm(current_pt - p2_loc) <= goal_threshold:
                    success = True
                    break

                # Query nearby sampled points (indices are into local_grid_pts / world_grid_points)
                candidate_idxs = tree.query_ball_point(current_pt, r=step_radius) if len(local_grid_pts) > 0 else []

                best_idx = None
                best_pt = None
                best_score = np.inf
                best_actual_goal_dist = current_dist_to_goal

                for ci in candidate_idxs:
                    # Skip globally used samples
                    if ci in used_sample_indices:
                        continue

                    s = local_grid_pts[ci]

                    # Corridor check: project s onto original segment
                    t = np.dot(s - p1_loc, seg_vec) / seg_len2
                    if t < -corridor_t_buffer or t > 1.0 + corridor_t_buffer:
                        continue
                    proj = p1_loc + np.clip(t, 0.0, 1.0) * seg_vec
                    perp_dist = np.linalg.norm(s - proj)
                    if perp_dist > corridor_radius:
                        continue

                    # Reject if it doesn't move closer to the goal than the current point, allowing slight backtracking only
                    s_goal_dist = np.linalg.norm(s - p2_loc)
                    if s_goal_dist > current_dist_to_goal + max_backtrack:
                        continue

                    # Forward progress toward the goal direction
                    goal_dir = p2_loc - current_pt
                    goal_dir_norm = np.linalg.norm(goal_dir)
                    if goal_dir_norm == 0:
                        continue
                    goal_unit = goal_dir / goal_dir_norm
                    forward_progress = np.dot(s - current_pt, goal_unit)
                    if forward_progress <= 1e-6:
                        continue

                    # Prefer the nearest forward sample that stays near the direct corridor
                    dist_to_current = np.linalg.norm(s - current_pt)
                    score = dist_to_current + 0.4 * perp_dist + 0.05 * s_goal_dist

                    if score < best_score:
                        best_score = score
                        best_idx = ci
                        best_pt = s
                        best_actual_goal_dist = s_goal_dist

                # If no valid candidate, abort the greedy search
                if best_idx is None:
                    break

                # Accept best candidate
                path_pts.append(best_pt.copy())
                used_sample_indices.add(best_idx)
                current_pt = best_pt.copy()
                current_dist_to_goal = best_actual_goal_dist

            # After loop, check if goal reached; append goal if success
            if success:
                path_pts.append(p2_loc.copy())
                xs = [pt[0] for pt in path_pts]
                ys = [pt[1] for pt in path_pts]
                local_ax.plot(xs, ys, linewidth=1, alpha=0.8, color='cyan')
                for pt in path_pts[1:-1]:
                    local_ax.scatter(pt[0], pt[1], color='magenta', s=6)
            elif len(path_pts) > 1:
                # Plot the partial greedy sampled-point route instead of a straight line
                xs = [pt[0] for pt in path_pts]
                ys = [pt[1] for pt in path_pts]
                local_ax.plot(xs, ys, linewidth=1, alpha=0.6, color='orange', linestyle='--')
                for pt in path_pts[1:]:
                    local_ax.scatter(pt[0], pt[1], color='magenta', s=6)
        

    # 4. Dynamic Steering Update
    steering_adjustment = detect_cones(local_df)
    car_heading += steering_adjustment 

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

    if not cones_in_box.empty:
        cone_centers = cones_in_box[['x', 'y']].to_numpy()
        cone_field_points = generate_magnetic_field_samples(cone_centers)
        if cone_field_points.size > 0:
            local_grid_x = np.concatenate([local_grid_x, cone_field_points[:, 0]])
            local_grid_y = np.concatenate([local_grid_y, cone_field_points[:, 1]])

    # Plot the cone-centered sample field
    local_ax.scatter(local_grid_x, local_grid_y, color='magenta', s=3, alpha=0.5)
    print("Visible cones:", len(cones_in_box))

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
    local_ax.set_title("Local View")
    local_ax.set_aspect('equal')

    plt.tight_layout()
    plt.pause(0.01)