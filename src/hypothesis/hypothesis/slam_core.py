from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats.qmc import PoissonDisk
import copy
from dataclasses import dataclass, field

ROOT = Path(__file__).resolve().parent
TRACK_PATH = ROOT / "track.csv"
RUNTIME_DIR = ROOT / "runtime"
STATE_PATH = RUNTIME_DIR / "state.json"
RAW_CONES_PATH = RUNTIME_DIR / "raw_cones.npz"
HYPOTHESES_PATH = RUNTIME_DIR / "hypotheses.npz"
SAMPLES_PATH = RUNTIME_DIR / "samples.npz"
ROUTED_SAMPLES_PATH = RUNTIME_DIR / "routed_samples.npz"
ROUTES_PATH = RUNTIME_DIR / "routes.json"
SIGNATURES_PATH = RUNTIME_DIR / "signatures.json"
REPLACEMENT_LOG_PATH = Path.home() / ".ros" / "hypothesis" / "replacement_logs.jsonl"

BOX_LENGTH = 4.0
BOX_WIDTH = 5.0
CAR_LENGTH = 1.5
CAR_WIDTH = 1.0
CAR_SPEED = 0.1

CONE_FIELD_DENSE_RADIUS = 0.18
CONE_FIELD_OUTER_RADIUS = 0.7
CONE_FIELD_INNER_RADIUS = 0.02

SLAM_N_PARTICLES       = 5      # number of hypotheses
SLAM_LINEAR_NOISE      = 0.04     # metres  — spread per frame along x/y
SLAM_ANGULAR_NOISE     = 0.018    # radians — spread per frame in heading
SLAM_PRUNE_RADIUS      = 1.5      # metres  — drop hypotheses this far from odom
SLAM_OBS_SIGMA         = 0.35     # metres  — cone observation noise
SLAM_ROUGHEN_XY        = 0.008    # metres  — jitter after resampling
SLAM_ROUGHEN_THETA     = 0.004    # radians — jitter after resampling
SLAM_MIN_PARTICLES     = 3        # floor: never resample below this many
SLAM_RECOVERY_RADIUS   = 2.5      # metres from odometry before replacement
SLAM_RECOVERY_HEADING  = 0.8      # radians from odometry before replacement

@dataclass
class VehicleState:
    frame: int
    car_x: float
    car_y: float
    heading: float


def ensure_runtime() -> None:
    RUNTIME_DIR.mkdir(exist_ok=True)


def atomic_write_text(path: Path, text: str) -> None:
    ensure_runtime()
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(text, encoding="utf-8")
    replace_with_retry(tmp_path, path)


def append_replacement_log(
    frame: int,
    replacement_events: list[dict],
    particle_count: int,
) -> None:
    REPLACEMENT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    serialized_events = [
        {
            "hypothesis": f"H{event['index'] + 1}",
            "source": (
                "odometry"
                if event["source_index"] is None
                else f"H{event['source_index'] + 1}"
            ),
            "distance_m": float(event["distance"]),
            "heading_error_rad": float(event["heading"]),
            "heading_error_deg": math.degrees(float(event["heading"])),
        }
        for event in replacement_events
    ]
    record = {
        "timestamp": time.time(),
        "frame": int(frame),
        "particle_count": int(particle_count),
        "replacements": serialized_events,
    }
    with REPLACEMENT_LOG_PATH.open("a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(record, separators=(",", ":")) + "\n")
        log_file.flush()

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


def stabilize_hypotheses(
    hypotheses: List[Hypothesis],
    reference: VehicleState,
    recovery_radius: float = SLAM_RECOVERY_RADIUS,
    recovery_heading: float = SLAM_RECOVERY_HEADING,
    roughen_xy: float = SLAM_ROUGHEN_XY,
    roughen_theta: float = SLAM_ROUGHEN_THETA,
) -> tuple[List[Hypothesis], int, list[dict]]:
    """Replace only unusable hypotheses without damping valid hypotheses."""
    stabilized = [
        Hypothesis(
            x=h.x,
            y=h.y,
            theta=h.theta,
            weight=h.weight,
        )
        for h in hypotheses
    ]

    def errors(h):
        distance = math.hypot(h.x - reference.car_x, h.y - reference.car_y)
        heading = abs(wrap_angle(h.theta - reference.heading))
        return distance, heading

    useful = [
        index
        for index, h in enumerate(stabilized)
        if errors(h)[0] <= recovery_radius and errors(h)[1] <= recovery_heading
    ]
    unusable = [index for index in range(len(stabilized)) if index not in useful]
    if not unusable:
        return stabilized, 0, []

    rng = np.random.default_rng()
    recovered_count = len(unusable)
    original_errors = {index: errors(stabilized[index]) for index in unusable}
    replacement_events = []
    if not useful:
        best_index = min(
            range(len(stabilized)),
            key=lambda candidate: (
                errors(stabilized[candidate])[0] / max(recovery_radius, 1e-6)
                + errors(stabilized[candidate])[1] / max(recovery_heading, 1e-6)
            ),
        )
        stabilized[best_index] = Hypothesis(
            x=reference.car_x,
            y=reference.car_y,
            theta=reference.heading,
            weight=stabilized[best_index].weight,
        )
        replacement_events.append(
            {
                "index": best_index,
                "source_index": None,
                "distance": original_errors[best_index][0],
                "heading": original_errors[best_index][1],
            }
        )
        useful = [best_index]
        unusable = [index for index in unusable if index != best_index]

    parent_pool = useful.copy()
    for index in unusable:
        parent_index = min(
            parent_pool,
            key=lambda candidate: (
                errors(stabilized[candidate])[0] / max(recovery_radius, 1e-6)
                + errors(stabilized[candidate])[1] / max(recovery_heading, 1e-6)
            ),
        )
        parent = stabilized[parent_index]
        stabilized[index] = Hypothesis(
            x=parent.x + rng.normal(0.0, roughen_xy),
            y=parent.y + rng.normal(0.0, roughen_xy),
            theta=wrap_angle(parent.theta + rng.normal(0.0, roughen_theta)),
            weight=parent.weight,
        )
        replacement_events.append(
            {
                "index": index,
                "source_index": parent_index,
                "distance": original_errors[index][0],
                "heading": original_errors[index][1],
            }
        )
        parent_pool.append(index)
    return stabilized, recovered_count, replacement_events

def atomic_write_npz(path: Path, **arrays: np.ndarray) -> None:
    ensure_runtime()
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp_path, **arrays)
    replace_with_retry(tmp_path, path)

def _odom_delta(prev: VehicleState, curr: VehicleState):
    dtheta = (curr.heading - prev.heading + math.pi) % (2 * math.pi) - math.pi
    world_dx = curr.car_x - prev.car_x
    world_dy = curr.car_y - prev.car_y
    c = math.cos(-prev.heading)
    s = math.sin(-prev.heading)
    return c * world_dx - s * world_dy, s * world_dx + c * world_dy, dtheta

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


def write_raw_cones(frame: int, cones: np.ndarray) -> None:
    cones = np.asarray(cones, dtype=float).reshape(-1, 2)
    atomic_write_npz(
        RAW_CONES_PATH,
        frame=np.array([int(frame)]),
        cones=cones,
    )


def write_hypotheses(frame: int, hypotheses: Iterable["Hypothesis"]) -> None:
    particles = np.asarray(
        [[h.x, h.y, h.theta, h.weight] for h in hypotheses],
        dtype=float,
    ).reshape(-1, 4)
    atomic_write_npz(
        HYPOTHESES_PATH,
        frame=np.array([int(frame)]),
        particles=particles,
    )


def read_hypotheses():
    try:
        with np.load(HYPOTHESES_PATH, allow_pickle=False) as data:
            return int(data["frame"][0]), data["particles"].copy()
    except (FileNotFoundError, OSError, ValueError, KeyError):
        return None, None


def read_raw_cones():
    try:
        with np.load(RAW_CONES_PATH, allow_pickle=False) as data:
            return int(data["frame"][0]), data["cones"].copy()
    except (FileNotFoundError, OSError, ValueError, KeyError):
        return None, None

def init_particles(pose: VehicleState, n: int = SLAM_N_PARTICLES) -> List[Hypothesis]:
    """Initialise N particles tightly around the first known pose."""
    rng = np.random.RandomState()
    return [
        Hypothesis(
            x=pose.car_x + rng.normal(0, SLAM_LINEAR_NOISE * 2),
            y=pose.car_y + rng.normal(0, SLAM_LINEAR_NOISE * 2),
            theta=pose.heading + rng.normal(0, SLAM_ANGULAR_NOISE * 2),
        )
        for _ in range(n)
    ]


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
        (local_df["x"] >= 0.2)
        & (local_df["x"] <= 15.0)
        & (local_df["y"] >= -8.0)
        & (local_df["y"] <= 8.0)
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


def build_base_block(seed: int = 42) -> np.ndarray:
    sampler = PoissonDisk(d=2, radius=0.06, seed=seed)
    base_block = sampler.fill_space()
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
    seed: int | None = None,
    ) -> np.ndarray:
    centers = np.asarray(list(centers), dtype=float)
    if centers.size == 0:
        return np.empty((0, 2))
    centers = centers.reshape(-1, 2)
    rng = np.random.default_rng(seed)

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


def local_nn_edges(cones: pd.DataFrame, neighbors: int = 3, max_distance: float = 6.0) -> list[tuple[int, int]]:
    if len(cones) < 2:
        return []
    coords = cones[["x", "y"]].to_numpy()
    ids = cones["cone_id"].astype(int).to_numpy()
    tree = cKDTree(coords)
    k = min(neighbors + 1, len(coords))
    dists, idxs = tree.query(coords, k=k)
    edges: set[tuple[int, int]] = set()
    for i in range(len(coords)):
        for dist, j in zip(np.atleast_1d(dists[i]), np.atleast_1d(idxs[i])):
            if i == j or not np.isfinite(dist) or dist > max_distance:
                continue
            a, b = sorted((int(ids[i]), int(ids[j])))
            edges.add((a, b))
    return sorted(edges)


def path_to_json_path(path: list[np.ndarray]) -> list[list[float]]:
    return [[float(p[0]), float(p[1])] for p in path]


def signature_key(a: int, b: int) -> str:
    lo, hi = sorted((int(a), int(b)))
    return f"{lo}:{hi}"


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
