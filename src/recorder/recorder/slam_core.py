from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import math
import numpy as np
from scipy.spatial import cKDTree
import pandas as pd
from recorder.connector_algorithms import connect_edge

ROOT = Path(__file__).resolve().parent
TRACK_PATH = ROOT / "track.csv"
RUNTIME_DIR = ROOT / "runtime"
STATE_PATH = RUNTIME_DIR / "state.json"
SAMPLES_PATH = RUNTIME_DIR / "samples.npz"
ROUTES_PATH = RUNTIME_DIR / "routes.json"
LANDMARK_MAP_PATH = RUNTIME_DIR / "landmark_map.json"
SIGNATURES_PATH = RUNTIME_DIR / "signatures.json"

BOX_LENGTH = 4.0
BOX_WIDTH = 5.0
CAR_LENGTH = 1.5
CAR_WIDTH = 1.0
CAR_SPEED = 0.1

CONE_FIELD_DENSE_RADIUS = 0.18
CONE_FIELD_OUTER_RADIUS = 0.7
CONE_FIELD_INNER_RADIUS = 0.02


@dataclass
class VehicleState:
    frame: int
    car_x: float
    car_y: float
    heading: float


def decode_signature(signature, start, goal):
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    axis = goal - start
    length = np.linalg.norm(axis)
    if length <= 1e-9:
        return [start, goal]

    unit = axis / length
    normal = np.array([-unit[1], unit[0]])
    path = [start + length * (a * unit + l * normal) for a, l in signature]
    if not path:
        return [start, goal]
    path[0] = start.copy()
    path[-1] = goal.copy()
    return path

    
def ensure_runtime() -> None:
    RUNTIME_DIR.mkdir(exist_ok=True)

def load_landmark_map():
    return read_json(
        LANDMARK_MAP_PATH,
        {"next_id": 0, "landmarks": []}
    )

def read_routes() -> Optional[np.ndarray]:
    data = read_json(ROUTES_PATH, None)
    if data is None or not data.get("routes"):
        return None
    points = []
    for route in data["routes"]:
        points.extend(route["path"])
    if not points:
        return None
    return np.array(points, dtype=float)

def save_landmark_map(data):
    atomic_write_text(
        LANDMARK_MAP_PATH,
        json.dumps(data)
    )

def atomic_write_text(path: Path, text: str) -> None:
    ensure_runtime()
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(text, encoding="utf-8")
    replace_with_retry(tmp_path, path)


def atomic_write_npz(path: Path, **arrays: np.ndarray) -> None:
    ensure_runtime()
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp_path, **arrays)
    replace_with_retry(tmp_path, path)


def replace_with_retry(tmp_path: Path, path: Path, attempts: int = 200) -> None:
    for attempt in range(attempts):
        try:
            tmp_path.replace(path)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(min(0.01 * (attempt + 1), 0.25))


def read_json(path: Path, default=None, attempts: int = 25):
    for attempt in range(attempts):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return default
        except PermissionError:
            if attempt == attempts - 1:
                return default
            time.sleep(0.02)


def write_state(state: VehicleState) -> None:
    atomic_write_text(STATE_PATH, json.dumps(asdict(state)))


def read_state() -> Optional[VehicleState]:
    data = read_json(STATE_PATH)
    if not data:
        return None
    return VehicleState(**data)


def load_track(path: Path = TRACK_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, header=None)
    df.columns = ["label", "x", "y", "c1", "c2", "c3", "c4"]
    df = df[(df["x"] != 0) & (df["y"] != 0)].reset_index(drop=True)
    df["cone_id"] = df.index
    return df


def initial_state(df: pd.DataFrame) -> VehicleState:
    big_orange = df[df["label"] == "big_orange"]
    if not big_orange.empty:
        car_cones = big_orange.iloc[:4]
        car_x = float(car_cones["x"].mean())
        car_y = float(car_cones["y"].mean())
    else:
        car_x = float(df["x"].mean())
        car_y = float(df["y"].mean())
    return VehicleState(frame=0, car_x=car_x, car_y=car_y, heading=0.0)


def step_state(state: VehicleState, steering_error: float, gain: float = 0.25) -> VehicleState:
    heading = wrap_angle(state.heading + np.clip(steering_error * gain, -0.18, 0.18))
    car_x = state.car_x + CAR_SPEED * math.cos(heading)
    car_y = state.car_y + CAR_SPEED * math.sin(heading)
    return VehicleState(state.frame + 1, car_x, car_y, heading)


def wrap_angle(angle: float) -> float:
    return float((angle + math.pi) % (2 * math.pi) - math.pi)


def world_to_local(points: np.ndarray, state: VehicleState) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    dx = pts[:, 0] - state.car_x
    dy = pts[:, 1] - state.car_y
    theta = -state.heading
    return np.column_stack(
        [
            dx * np.cos(theta) - dy * np.sin(theta),
            dx * np.sin(theta) + dy * np.cos(theta),
        ]
    )


def local_cones(df: pd.DataFrame, state: VehicleState) -> pd.DataFrame:
    coords = world_to_local(df[["x", "y"]].to_numpy(), state)
    return pd.DataFrame(
        {
            "cone_id": df["cone_id"].to_numpy(),
            "label": df["label"].to_numpy(),
            "x": coords[:, 0],
            "y": coords[:, 1],
        }
    )


def cones_in_view(local_df: pd.DataFrame) -> pd.DataFrame:
    mask = (
        (local_df["x"] >= CAR_LENGTH / 2)
        & (local_df["x"] <= CAR_LENGTH / 2 + BOX_LENGTH)
        & (local_df["y"] >= -BOX_WIDTH / 2)
        & (local_df["y"] <= BOX_WIDTH / 2)
    )
    return local_df.loc[mask].copy()


def steering_error(local_df: pd.DataFrame) -> float:
    visible = cones_in_view(local_df)
    blue = visible[visible["label"].str.contains("blue", na=False)]
    yellow = visible[visible["label"].str.contains("yellow", na=False)]
    if not blue.empty and not yellow.empty:
        return float(
            np.arctan2(
                (blue["y"].mean() + yellow["y"].mean()) / 2,
                (blue["x"].mean() + yellow["x"].mean()) / 2,
            )
        )
    if not blue.empty:
        return float(np.arctan2(blue["y"].mean() - 1.0, blue["x"].mean()))
    if not yellow.empty:
        return float(np.arctan2(yellow["y"].mean() + 1.0, yellow["x"].mean()))
    return 0.0


def _poisson_disk_fill_space(d: int, radius: float, seed: int) -> np.ndarray:
    try:
        from scipy.stats.qmc import PoissonDisk

        return PoissonDisk(d=d, radius=radius, seed=seed).fill_space()
    except (ImportError, AttributeError):
        rng = np.random.RandomState(seed)
        points = []
        max_attempts = 20000
        target = max(1, int(0.65 / (radius * radius)))
        while len(points) < target and max_attempts > 0:
            candidate = rng.rand(d)
            if all(np.linalg.norm(candidate - point) >= radius for point in points):
                points.append(candidate)
            max_attempts -= 1
        if not points:
            return rng.rand(1, d)
        return np.asarray(points, dtype=float)


def build_base_block(seed: int = 42) -> np.ndarray:
    base_block = _poisson_disk_fill_space(2, 0.06, seed)
    base_block[:, 0] = base_block[:, 0] * BOX_LENGTH - BOX_LENGTH / 2
    base_block[:, 1] = base_block[:, 1] * BOX_WIDTH - BOX_WIDTH / 2
    return base_block


def rolling_world_grid(state: VehicleState, base_block: np.ndarray) -> np.ndarray:
    grid_idx_x = int(np.floor(state.car_x / BOX_LENGTH))
    grid_idx_y = int(np.floor(state.car_y / BOX_WIDTH))
    blocks = []
    for grid_x in range(grid_idx_x - 2, grid_idx_x + 3):
        for grid_y in range(grid_idx_y - 2, grid_idx_y + 3):
            shifted = base_block.copy()
            shifted[:, 0] += grid_x * BOX_LENGTH
            shifted[:, 1] += grid_y * BOX_WIDTH
            blocks.append(shifted)
    return np.vstack(blocks)


def magnetic_field_samples(
    centers: Iterable[Iterable[float]],
    dense_radius: float = CONE_FIELD_DENSE_RADIUS,
    outer_radius: float = CONE_FIELD_OUTER_RADIUS,
    inner_radius: float = CONE_FIELD_INNER_RADIUS,
    num_rays: int = 14,
    samples_per_ray: int = 8,
    seed: Optional[int] = None,
) -> np.ndarray:
    centers = np.asarray(list(centers), dtype=float)
    if centers.size == 0:
        return np.empty((0, 2))
    centers = centers.reshape(-1, 2)
    rng = np.random.RandomState(seed)

    dists, _ = cKDTree(centers).query(centers, k=min(2, len(centers)))
    nearest = np.full(len(centers), np.inf)
    if len(centers) > 1:
        nearest = dists[:, 1]

    dense_angles = np.linspace(0, 2 * np.pi, num_rays, endpoint=False)
    outer_angles = np.linspace(0, 2 * np.pi, max(6, num_rays // 3), endpoint=False)
    samples = []
    for idx, center in enumerate(centers):
        max_radius = outer_radius
        if np.isfinite(nearest[idx]):
            max_radius = min(max_radius, nearest[idx] * 0.65)
        if max_radius < inner_radius:
            continue

        max_dense = max(inner_radius, min(dense_radius, max_radius))
        for angle in dense_angles:
            for step in range(samples_per_ray):
                t = step / max(1, samples_per_ray - 1)
                radius = inner_radius + (max_dense - inner_radius) * (t**2.0)
                radius += rng.normal(scale=0.04 * (1.0 - t))
                radius = np.clip(radius, inner_radius, max_dense)
                theta = angle + rng.uniform(-0.12, 0.12)
                samples.append(center + [radius * np.cos(theta), radius * np.sin(theta)])

        if max_radius > max_dense + 1e-6:
            for angle in outer_angles:
                for step in range(max(1, samples_per_ray // 3)):
                    t = step / max(1, samples_per_ray // 3 - 1)
                    radius = max_dense + (max_radius - max_dense) * (t**6.0)
                    radius += rng.normal(scale=0.02 * (1.0 - t))
                    radius = np.clip(radius, max_dense, max_radius)
                    theta = angle + rng.uniform(-0.12, 0.12)
                    samples.append(center + [radius * np.cos(theta), radius * np.sin(theta)])

    if not samples:
        return np.empty((0, 2))
    return np.asarray(samples, dtype=float)


def local_nn_edges(cones: pd.DataFrame, neighbors: int = 3, max_distance: float = 6.0) -> List[Tuple[int, int]]:
    if len(cones) < 2:
        return []
    coords = cones[["x", "y"]].to_numpy()
    ids = cones["cone_id"].astype(int).to_numpy()
    tree = cKDTree(coords)
    k = min(neighbors + 1, len(coords))
    dists, idxs = tree.query(coords, k=k)
    edges: Set[Tuple[int, int]] = set()
    for i in range(len(coords)):
        for dist, j in zip(np.atleast_1d(dists[i]), np.atleast_1d(idxs[i])):
            if i == j or not np.isfinite(dist) or dist > max_distance:
                continue
            a, b = sorted((int(ids[i]), int(ids[j])))
            edges.add((a, b))
    return sorted(edges)


def path_to_json_path(path: List[np.ndarray]) -> List[List[float]]:
    return [[float(p[0]), float(p[1])] for p in path]


def signature_key(a: int, b: int) -> str:
    lo, hi = sorted((int(a), int(b)))
    return f"{lo}:{hi}"

# ─────────────────────────────────────────────────────────────────────────────
# SLAM ADDITIONS — append everything below to the bottom of slam_core.py
# Nothing above this line changes.
# ─────────────────────────────────────────────────────────────────────────────

import copy
from dataclasses import dataclass, field

SLAM_STATE_PATH = RUNTIME_DIR / "slam_state.json"

# ── Tuning knobs (edit these, not the algorithm) ─────────────────────────────
SLAM_N_PARTICLES       = 100      # number of hypotheses
SLAM_LINEAR_NOISE      = 0.04     # metres  — spread per frame along x/y
SLAM_ANGULAR_NOISE     = 0.018    # radians — spread per frame in heading
SLAM_PRUNE_RADIUS      = 1.5      # metres  — drop hypotheses this far from odom
SLAM_OBS_SIGMA         = 0.35     # metres  — cone observation noise
SLAM_ROUGHEN_XY        = 0.008    # metres  — jitter after resampling
SLAM_ROUGHEN_THETA     = 0.004    # radians — jitter after resampling
SLAM_MIN_PARTICLES     = 8        # floor: never resample below this many

CONE_OBS_PATH = BASE_DIR / "cone_obs.npz"

def write_cone_obs(cone_obs: np.ndarray, frame: int):
    atomic_write_npz(CONE_OBS_PATH, frame=np.array([frame]), cones=cone_obs)

# ── Hypothesis dataclass ──────────────────────────────────────────────────────
@dataclass
class Hypothesis:
    x:     float
    y:     float
    theta: float
    weight: float = 1.0

    def apply_delta(self, dx: float, dy: float, dtheta: float) -> "Hypothesis":
        """Return a new hypothesis with the motion delta applied."""
        c, s = np.cos(self.theta), np.sin(self.theta)
        # Rotate delta from body frame into world frame before adding
        wx = c * dx - s * dy
        wy = s * dx + c * dy
        return Hypothesis(
            x=self.x + wx,
            y=self.y + wy,
            theta=wrap_angle(self.theta + dtheta),
            weight=self.weight,
        )

    def as_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "theta": self.theta, "weight": self.weight}

    @staticmethod
    def from_dict(d: dict) -> "Hypothesis":
        return Hypothesis(**d)


# ── Particle filter steps ─────────────────────────────────────────────────────

def init_particles(pose: VehicleState, n: int = SLAM_N_PARTICLES) -> List[Hypothesis]:
    """Initialise N particles tightly around the first known pose."""
    rng = np.random.RandomState()
    return [
        Hypothesis(
            x=pose.car_x     + rng.normal(0, SLAM_LINEAR_NOISE * 2),
            y=pose.car_y     + rng.normal(0, SLAM_LINEAR_NOISE * 2),
            theta=pose.heading + rng.normal(0, SLAM_ANGULAR_NOISE * 2),
        )
        for _ in range(n)
    ]


def propagate(
    hypotheses: List[Hypothesis],
    odom_delta: Tuple[float, float, float],          # (dx, dy, dtheta) body-frame
    linear_noise: float  = SLAM_LINEAR_NOISE,
    angular_noise: float = SLAM_ANGULAR_NOISE,
) -> List[Hypothesis]:
    """Add motion delta + process noise to every hypothesis."""
    dx, dy, dtheta = odom_delta
    rng = np.random.RandomState()
    return [
        h.apply_delta(
            dx     + rng.normal(0, linear_noise),
            dy     + rng.normal(0, linear_noise),
            dtheta + rng.normal(0, angular_noise),
        )
        for h in hypotheses
    ]


def prune(
    hypotheses: List[Hypothesis],
    odom_pose: VehicleState,
    max_radius: float = SLAM_PRUNE_RADIUS,
) -> List[Hypothesis]:
    """Drop hypotheses that drifted too far from wheel-odometry position."""
    survivors = [
        h for h in hypotheses
        if np.hypot(h.x - odom_pose.car_x, h.y - odom_pose.car_y) <= max_radius
    ]
    # Never let the filter die completely
    return survivors if len(survivors) >= SLAM_MIN_PARTICLES else hypotheses


def score_hypothesis(
    h: Hypothesis,
    local_poly: np.ndarray,              # (N,2) dense polygon boundary in car frame
    global_poly_tree: Optional[cKDTree], # KDTree of global dense polygon map
    sigma: float = SLAM_OBS_SIGMA,
) -> float:
    """
    Transforms the locally observed polygon boundary into the global frame
    using the particle's hypothesized pose, then computes the Chamfer alignment 
    error against the global map polygon to generate a weight.
    """
    # [Startup Phase Bypass] If map is empty or local frame is empty, return uniform weight
    if global_poly_tree is None or len(local_poly) == 0:
        return 1.0

    # 1. Transform local polygon to global frame using particle's pose (h.x, h.y, h.theta)
    c, s = np.cos(h.theta), np.sin(h.theta)
    R = np.array([[c, -s], [s, c]])
    global_proj = (R @ local_poly.T).T + np.array([h.x, h.y])

    # 2. Compute average nearest-neighbor distance (Alignment Error Score)
    # This evaluates how well this particle's view overlays onto the global map
    dists, _ = global_poly_tree.query(global_proj)
    avg_alignment_error = float(np.mean(dists))

    # 3. Translate alignment error into a particle weight (Gaussian likelihood)
    # Higher matching accuracy (lower error) = higher particle weight
    log_weight = -0.5 * ((avg_alignment_error / sigma) ** 2)
    return float(np.exp(log_weight))


def weigh(
    hypotheses: List[Hypothesis],
    local_poly: np.ndarray,
    global_poly: Optional[np.ndarray],   # (M,2) known polygon boundary in world
    sigma: float = SLAM_OBS_SIGMA,
) -> List[Hypothesis]:
    """
    Score every hypothesis using the constellation polygon matching logic.
    Gracefully defaults to even weights if the global map is empty.
    """
    # Initialize KDTree only if we have enough global polygon points to form a shape
    if global_poly is not None and len(global_poly) >= 3:
        tree = cKDTree(global_poly)
    else:
        tree = None

    scored = []
    total_weight = 0.0

    # Evaluate each particle's hypothesized vehicle pose
    for h in hypotheses:
        w = score_hypothesis(h, local_poly, tree, sigma)
        scored.append(Hypothesis(h.x, h.y, h.theta, weight=w))
        total_weight += w

    # [Safety Check / Odometry Fallback]
    # If the map is so misaligned that all particles get ~0 weight, prevent 
    # division-by-zero crashes by reverting to an even distribution. 
    # This forces the filter to trust odometry until we see a recognizable shape again.
    if total_weight < 1e-12:
        even_weight = 1.0 / len(scored)
        for h in scored:
            h.weight = even_weight

    return scored

def systematic_resample(
    hypotheses: List[Hypothesis],
    n: int = SLAM_N_PARTICLES,
    roughen_xy: float    = SLAM_ROUGHEN_XY,
    roughen_theta: float = SLAM_ROUGHEN_THETA,
) -> List[Hypothesis]:
    """
    Systematic resampling — proportional to weight, with roughening jitter.
    Preserves diversity far better than top-K selection.
    """
    weights = np.array([h.weight for h in hypotheses], dtype=float)
    total = weights.sum()
    if total <= 0:
        weights = np.ones(len(hypotheses)) / len(hypotheses)
    else:
        weights /= total

    cumsum = np.cumsum(weights)
    step   = 1.0 / n
    start  = np.random.uniform(0, step)
    positions = start + step * np.arange(n)

    resampled, i = [], 0
    for pos in positions:
        while i < len(cumsum) - 1 and cumsum[i] < pos:
            i += 1
        resampled.append(copy.deepcopy(hypotheses[i]))

    # Roughen: tiny nudge so duplicate particles immediately diverge
    rng = np.random.RandomState()
    for h in resampled:
        h.x     += rng.normal(0, roughen_xy)
        h.y     += rng.normal(0, roughen_xy)
        h.theta  = wrap_angle(h.theta + rng.normal(0, roughen_theta))
        h.weight = 1.0

    return resampled


def best_hypothesis(hypotheses: List[Hypothesis]) -> Hypothesis:
    """Return the hypothesis with the highest weight."""
    return max(hypotheses, key=lambda h: h.weight)


def weighted_mean_pose(hypotheses: List[Hypothesis]) -> Tuple[float, float, float]:
    """
    Compute the weighted mean pose.  Heading uses circular mean to avoid
    wrap-around artefacts near ±π.
    """
    weights = np.array([h.weight for h in hypotheses], dtype=float)
    weights /= weights.sum()
    x     = float(np.sum([h.x     * w for h, w in zip(hypotheses, weights)]))
    y     = float(np.sum([h.y     * w for h, w in zip(hypotheses, weights)]))
    sin_t = float(np.sum([np.sin(h.theta) * w for h, w in zip(hypotheses, weights)]))
    cos_t = float(np.sum([np.cos(h.theta) * w for h, w in zip(hypotheses, weights)]))
    theta = float(np.arctan2(sin_t, cos_t))
    return x, y, theta


# ── Persistence helpers ───────────────────────────────────────────────────────

def write_slam_state(frame: int, hypotheses: List[Hypothesis]) -> None:
    """Persist the full particle set + best-pose summary for other workers."""
    x, y, theta = weighted_mean_pose(hypotheses)
    payload = {
        "frame":       frame,
        "best_x":      x,
        "best_y":      y,
        "best_theta":  theta,
        "particles":   [h.as_dict() for h in hypotheses],
    }
    atomic_write_text(SLAM_STATE_PATH, json.dumps(payload))


def read_slam_state() -> Optional[dict]:
    return read_json(SLAM_STATE_PATH)

