from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional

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
ICP_SUMMARY_PATH = RUNTIME_DIR / "icp_summary.json"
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
SLAM_BETWEEN_NOISE_FRACTION = 0.5
SLAM_INITIAL_COVARIANCE = np.diag([0.10, 0.10, 0.05, 0.25, 0.10])

ICP_MAX_ITERATIONS = 12
ICP_TOLERANCE = 1e-4
ICP_MAX_ASSOCIATION_DISTANCE = 5.0   # was 1.25
ICP_MIN_CORRESPONDENCES = 2          # was 3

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
    odom_delta: Tuple[float, float, float],
    linear_noise: float = SLAM_LINEAR_NOISE,
    angular_noise: float = SLAM_ANGULAR_NOISE,
    dt: float = 1.0,
    between_noise_fraction: float = SLAM_BETWEEN_NOISE_FRACTION,
    rng: Optional[np.random.Generator] = None,
    return_debug: bool = False,
) -> List[Hypothesis] | tuple[List[Hypothesis], np.ndarray]:
    if len(hypotheses) != SLAM_N_PARTICLES:
        raise ValueError(f"Expected exactly {SLAM_N_PARTICLES} hypotheses, received {len(hypotheses)}")

    dx, dy, dtheta = odom_delta
    dt = max(float(dt), 1e-6)
    fraction = float(np.clip(between_noise_fraction, 0.0, 1.0))
    total_body_variance = np.array([linear_noise**2, linear_noise**2, angular_noise**2], dtype=float)
    generator = rng if rng is not None else np.random.default_rng()
    sampled_noise = generator.normal(loc=0.0, scale=np.sqrt(fraction * total_body_variance), size=(SLAM_N_PARTICLES, 3))
    sampled_noise -= sampled_noise.mean(axis=0, keepdims=True)
    sampled_noise *= math.sqrt(SLAM_N_PARTICLES / (SLAM_N_PARTICLES - 1))

    within_body_covariance = np.diag((1.0 - fraction) * total_body_variance)
    propagated = []
    for hypothesis, noise in zip(hypotheses, sampled_noise):
        noisy_dx = dx + float(noise[0])
        noisy_dy = dy + float(noise[1])
        noisy_dtheta = dtheta + float(noise[2])

        c = math.cos(hypothesis.theta)
        s = math.sin(hypothesis.theta)
        world_dx = c * noisy_dx - s * noisy_dy
        world_dy = s * noisy_dx + c * noisy_dy

        state = hypothesis.state_vector()
        state[0] += world_dx
        state[1] += world_dy
        state[2] = wrap_angle(state[2] + noisy_dtheta)
        state[3] = noisy_dx / dt
        state[4] = noisy_dtheta / dt

        vehicle_transition = np.eye(5)
        vehicle_transition[0, 2] = -s * noisy_dx - c * noisy_dy
        vehicle_transition[1, 2] = c * noisy_dx - s * noisy_dy
        vehicle_transition[3, :] = 0.0
        vehicle_transition[4, :] = 0.0

        noise_jacobian = np.array(
            [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0],
             [1.0 / dt, 0.0, 0.0], [0.0, 0.0, 1.0 / dt]],
            dtype=float,
        )
        vehicle_process_covariance = noise_jacobian @ within_body_covariance @ noise_jacobian.T

        # NEW: embed into full joint dimension. Landmarks are static, so
        # their block of the transition is identity and their process noise
        # is zero — only the vehicle 5x5 block moves and gains uncertainty.
        joint_dim = hypothesis.covariance.shape[0]
        full_transition = np.eye(joint_dim)
        full_transition[:5, :5] = vehicle_transition
        full_process_covariance = np.zeros((joint_dim, joint_dim), dtype=float)
        full_process_covariance[:5, :5] = vehicle_process_covariance

        covariance = full_transition @ hypothesis.covariance @ full_transition.T + full_process_covariance
        covariance = 0.5 * (covariance + covariance.T)

        propagated.append(
            Hypothesis.from_state_vector(
                state,
                hypothesis_id=hypothesis.hypothesis_id,
                weight=hypothesis.weight,
                covariance=covariance,
                landmarks=copy.deepcopy(hypothesis.landmarks),
                signatures=copy.deepcopy(hypothesis.signatures),
                graph_edges=set(hypothesis.graph_edges),      # see Bug 2
                route_vertices=hypothesis.route_vertices.copy(),  # see Bug 2
            )
        )

    if return_debug:
        return propagated, sampled_noise.copy()
    return propagated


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
            hypothesis_id=h.hypothesis_id,
            v=h.v,
            omega=h.omega,
            covariance=h.covariance.copy(),
            landmarks=copy.deepcopy(h.landmarks),
            signatures=copy.deepcopy(h.signatures),
            graph_edges=set(h.graph_edges),
            route_vertices=h.route_vertices.copy(),
            route_vertices_world=h.route_vertices_world.copy(),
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
            hypothesis_id=stabilized[best_index].hypothesis_id,
            v=stabilized[best_index].v,
            omega=stabilized[best_index].omega,
            covariance=stabilized[best_index].covariance.copy(),
            landmarks=copy.deepcopy(stabilized[best_index].landmarks),
            signatures=copy.deepcopy(stabilized[best_index].signatures),
            graph_edges=set(stabilized[best_index].graph_edges),
            route_vertices=stabilized[best_index].route_vertices.copy(),
            route_vertices_world=stabilized[best_index].route_vertices_world.copy(),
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
            hypothesis_id=stabilized[index].hypothesis_id,
            v=parent.v,
            omega=parent.omega,
            covariance=parent.covariance.copy(),
            landmarks=copy.deepcopy(parent.landmarks),
            signatures=copy.deepcopy(parent.signatures),
            graph_edges=set(parent.graph_edges),
            route_vertices=parent.route_vertices.copy(),
            route_vertices_world=parent.route_vertices_world.copy(),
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
            if attempt == attempts - 1:
                return default
            time.sleep(0.02)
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
    hypotheses = list(hypotheses)
    if len(hypotheses) != SLAM_N_PARTICLES:
        raise ValueError(
            f"Expected exactly {SLAM_N_PARTICLES} hypotheses, "
            f"received {len(hypotheses)}"
        )
    particles = np.asarray(
        [[h.x, h.y, h.theta, h.weight] for h in hypotheses],
        dtype=float,
    ).reshape(-1, 4)
    states = np.asarray(
        [h.state_vector() for h in hypotheses],
        dtype=float,
    ).reshape(-1, 5)
    # Only the vehicle-pose block is fixed-size across hypotheses; the full
    # joint covariance grows independently per hypothesis as landmarks
    # accumulate (Step 9), so it can't be stacked into one regular ndarray.
    # Consumers of this .npz (sampler_worker, connector_worker, visualizer)
    # only ever needed vehicle-pose uncertainty, never the joint landmark
    # covariance, so this loses nothing for the legacy IPC path.
    vehicle_covariances = np.asarray(
        [h.covariance[:5, :5] for h in hypotheses],
        dtype=float,
    ).reshape(-1, 5, 5)
    landmark_counts = np.asarray(
        [len(h.landmarks) for h in hypotheses], dtype=int
    )
    hypothesis_ids = np.asarray(
        [h.hypothesis_id for h in hypotheses],
        dtype=int,
    )
    atomic_write_npz(
        HYPOTHESES_PATH,
        frame=np.array([int(frame)]),
        particles=particles,
        states=states,
        covariances=vehicle_covariances,
        landmark_counts=landmark_counts,   # NEW: lets consumers know sizes differ
        hypothesis_ids=hypothesis_ids,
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
    """Initialise N particles with larger spread to encourage diversity."""
    if int(n) != SLAM_N_PARTICLES:
        raise ValueError(
            f"This estimator always requires {SLAM_N_PARTICLES} hypotheses; "
            f"requested {n}"
        )
    rng = np.random.RandomState()
    return [
        Hypothesis(
            x=pose.car_x + rng.normal(0, 0.5),          # 0.5 m spread
            y=pose.car_y + rng.normal(0, 0.5),
            theta=pose.heading + rng.normal(0, 0.15),   # ~8.6 deg spread
            weight=1.0 / SLAM_N_PARTICLES,
            hypothesis_id=index,
            covariance=SLAM_INITIAL_COVARIANCE.copy(),
        )
        for index in range(n)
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


def pose_matrix(x: float, y: float, theta: float) -> tuple[np.ndarray, np.ndarray]:
    c = math.cos(theta)
    s = math.sin(theta)
    rotation = np.array([[c, -s], [s, c]], dtype=float)
    translation = np.array([float(x), float(y)], dtype=float)
    return rotation, translation


def transform_points(
    points: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> np.ndarray:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    return pts @ rotation.T + np.asarray(translation, dtype=float).reshape(1, 2)


def _rigid_transform_2d(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source_centroid = source.mean(axis=0)
    target_centroid = target.mean(axis=0)
    source_centered = source - source_centroid
    target_centered = target - target_centroid
    covariance = source_centered.T @ target_centered
    u, _, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0.0:
        vt[-1, :] *= -1.0
        rotation = vt.T @ u.T
    translation = target_centroid - rotation @ source_centroid
    return rotation, translation


def icp_register_points(
    source_points: np.ndarray,
    target_points: np.ndarray,
    initial_rotation: np.ndarray,
    initial_translation: np.ndarray,
    hypothesis_index: int,
    max_iterations: int = ICP_MAX_ITERATIONS,
    tolerance: float = ICP_TOLERANCE,
    max_association_distance: float = ICP_MAX_ASSOCIATION_DISTANCE,
    min_correspondences: int = ICP_MIN_CORRESPONDENCES,
    logger: Callable[[str], None] | None = None,
) -> dict:
    source = np.asarray(source_points, dtype=float).reshape(-1, 2)
    target = np.asarray(target_points, dtype=float).reshape(-1, 2)
    rotation = np.asarray(initial_rotation, dtype=float).reshape(2, 2).copy()
    translation = np.asarray(initial_translation, dtype=float).reshape(2).copy()
    result = {
        "rotation": rotation,
        "translation": translation,
        "rmse": math.inf,
        "fitness": 0.0,
        "iterations": 0,
        "matches": 0,
        "converged": False,
    }

    if len(source) < min_correspondences or len(target) < min_correspondences:
        if logger is not None:
            logger(
                f"[ICP] Hypothesis {hypothesis_index + 1} | skipped | "
                f"source={len(source)} target={len(target)}"
            )
        return result

    tree = cKDTree(target)
    previous_error = math.inf
    for iteration in range(1, max_iterations + 1):
        transformed = transform_points(source, rotation, translation)
        distances, indices = tree.query(
            transformed,
            k=1,
            distance_upper_bound=max_association_distance,
        )
        valid = np.isfinite(distances) & (indices < len(target))
        matches = int(np.count_nonzero(valid))
        if matches < min_correspondences:
            if logger is not None:
                logger(
                    f"[ICP] Hypothesis {hypothesis_index + 1} | Iteration {iteration} | "
                    f"insufficient matches: {matches}"
                )
            break

        # Inside the loop, after you have valid and indices:
        source_matched = transformed[valid]   # or source[valid] if you want original coords
        target_matched = target[indices[valid]]
        delta_rotation, delta_translation = _rigid_transform_2d(
            transformed[valid],
            target[indices[valid]],
        )
        rotation = delta_rotation @ rotation
        translation = delta_rotation @ translation + delta_translation

        corrected = transform_points(source[valid], rotation, translation)
        residuals = corrected - target[indices[valid]]
        rmse = float(np.sqrt(np.mean(np.sum(residuals * residuals, axis=1))))
        fitness = float(matches / max(len(source), 1))
        result.update(
            {
                "rotation": rotation,
                "translation": translation,
                "rmse": rmse,
                "fitness": fitness,
                "iterations": iteration,
                "matches": matches,
                "converged": abs(previous_error - rmse) <= tolerance,
            }
        )
        if logger is not None:
            logger(
                f"[ICP] Hypothesis {hypothesis_index + 1} | Iteration {iteration} | "
                f"Error: {rmse:.4f} | Fitness: {fitness:.2f} | Matches: {matches}"
            )
        if result["converged"]:
            break
        previous_error = rmse

    result.source_points = source_matched
    result.target_points = target_matched

    return result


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

# slam_core.py additions - moved from connector_worker.py, unchanged logic
def local_to_world(points, pose):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return np.column_stack([
        pose[0] + points[:, 0] * c - points[:, 1] * s,
        pose[1] + points[:, 0] * s + points[:, 1] * c,
    ])


def cones_for_hypothesis(cones, graph_pose, hypothesis_pose,
                          view_x=(0.2, 15.0), view_y=(-8.0, 8.0)):
    if len(cones) == 0:
        return np.empty((0, 3), dtype=float)
    local = world_to_local(local_to_world(cones[:, 1:3], graph_pose), 
                            VehicleState(0, hypothesis_pose[0], hypothesis_pose[1], hypothesis_pose[2]))
    transformed = np.column_stack([cones[:, 0], local])
    mask = ((local[:, 0] >= view_x[0]) & (local[:, 0] <= view_x[1])
            & (local[:, 1] >= view_y[0]) & (local[:, 1] <= view_y[1]))
    return transformed[mask]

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


def canonical_signature_key(a: int, b: int) -> tuple[str, bool]:
    """Return (key, flipped).

    `key` is the same sorted-pair string produced by `signature_key`. `flipped`
    tells the caller whether the requested direction (a -> b) runs opposite to
    the canonical stored direction (lo -> hi). Every signature is encoded and
    decoded in the canonical lo -> hi direction; callers reverse the path
    themselves when `flipped` is True. This guarantees edge "3:7" always means
    3 -> 7 in storage, regardless of which direction any hypothesis currently
    traverses it.
    """
    a = int(a)
    b = int(b)
    lo, hi = sorted((a, b))
    return signature_key(lo, hi), (a, b) != (lo, hi)


def encode_signature(path, start, goal) -> list[list[float]]:
    """Project a world-frame path into (along, lateral) coordinates normalized
    to the start->goal axis, so the same signature is meaningful regardless of
    where that edge sits in the world."""
    path = np.asarray(path, dtype=float)
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    if len(path) == 0:
        path = np.vstack([start, goal])
    else:
        path = path.copy()
        path[0] = start
        path[-1] = goal
    axis = goal - start
    length = np.linalg.norm(axis)
    if length <= 1e-9:
        return []

    unit = axis / length
    normal = np.array([-unit[1], unit[0]])
    rel = path - start
    along = (rel @ unit) / length
    lateral = (rel @ normal) / length
    return [[float(a_), float(l_)] for a_, l_ in zip(along, lateral)]


def decode_signature(signature, start, goal) -> list[np.ndarray]:
    """Inverse of encode_signature: reconstruct a world-frame guide path for a
    given start/goal pair from a stored (along, lateral) signature."""
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    axis = goal - start
    length = np.linalg.norm(axis)
    if length <= 1e-9:
        return [start, goal]

    unit = axis / length
    normal = np.array([-unit[1], unit[0]])
    path = [start + length * (a_ * unit + l_ * normal) for a_, l_ in signature]
    if not path:
        return [start, goal]
    path[0] = start.copy()
    path[-1] = goal.copy()
    return path


def signature_distance_cost(path, start, goal, guide_signature) -> float:
    """RMS lateral deviation, in metres, between `path` (already in the
    canonical start->goal direction) and a stored guide signature. Both are
    compared in the same normalized (along, lateral) space so path length
    differences don't distort the score."""
    if not guide_signature:
        return 0.0
    candidate = encode_signature(path, start, goal)
    if not candidate:
        return 0.0

    axis_len = float(np.linalg.norm(np.asarray(goal, dtype=float) - np.asarray(start, dtype=float)))
    if axis_len <= 1e-9:
        return 0.0

    guide_along = np.array([point[0] for point in guide_signature], dtype=float)
    guide_lateral = np.array([point[1] for point in guide_signature], dtype=float)
    order = np.argsort(guide_along)
    guide_along = guide_along[order]
    guide_lateral = guide_lateral[order]

    candidate_along = np.array([point[0] for point in candidate], dtype=float)
    candidate_lateral = np.array([point[1] for point in candidate], dtype=float)
    interpolated_guide_lateral = np.interp(candidate_along, guide_along, guide_lateral)

    deviation_metres = (candidate_lateral - interpolated_guide_lateral) * axis_len
    return float(np.sqrt(np.mean(deviation_metres ** 2)))


def snap_guide_to_samples(guide_path, samples, sample_tree, used_indices=None, radius=0.9):
    """Walk a decoded guide path and replace each interior waypoint with the
    nearest unused existing sample within `radius`. Endpoints are always the
    exact cone positions. Returns None if the guide can't be snapped at all
    (caller should fall back to an unguided search)."""
    if sample_tree is None or len(samples) == 0 or not guide_path:
        return None

    used_indices = used_indices if used_indices is not None else set()
    start = np.asarray(guide_path[0], dtype=float)
    goal = np.asarray(guide_path[-1], dtype=float)
    path = [start.copy()]
    last_point = start

    for waypoint in guide_path[1:-1]:
        waypoint = np.asarray(waypoint, dtype=float)
        candidate_idxs = sample_tree.query_ball_point(waypoint, r=radius)
        candidate_idxs = [idx for idx in candidate_idxs if idx not in used_indices]
        if not candidate_idxs:
            continue
        candidate_points = samples[candidate_idxs]
        distances = np.linalg.norm(candidate_points - waypoint, axis=1)
        winner_local = int(np.argmin(distances))
        point = candidate_points[winner_local]
        if np.linalg.norm(point - last_point) <= 1e-6:
            continue
        used_indices.add(candidate_idxs[winner_local])
        path.append(point.copy())
        last_point = point

    path.append(goal.copy())
    return path


def find_signature_guided_path(
    a,
    b,
    start,
    goal,
    samples,
    sample_tree,
    used_indices,
    hypothesis_signatures,
    hypothesis_label="H?",
    guide_snap_radius=0.9,
):
    """Per-hypothesis signature-guided pathfinder for one cone-cone edge.

    First observation of `edge_key(a, b)` for this hypothesis: run the
    existing greedy pathfinder unguided, store the resulting path as a
    canonical (lo->hi) signature.

    Later observations: decode the stored signature as a guide, snap it onto
    this frame's existing samples (no new points are introduced), and report
    how far the realized path deviated from the guide.

    Returns (path, mode, guide_error). `guide_error` is None on first
    observation, else a float number of metres.
    """
    from hypothesis.connector_algorithms import greedy_nn_path

    key, flipped = canonical_signature_key(a, b)
    stored_signature = hypothesis_signatures.get(key)
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    canonical_start, canonical_goal = (goal, start) if flipped else (start, goal)

    if stored_signature is None:
        path = greedy_nn_path(
            start, goal, samples, sample_tree=sample_tree, used_indices=used_indices
        )
        mode = "greedy_nn"

        # --- NEW: if the greedy path is a straight line, add a bend ---
        if path is None or len(path) <= 2:
            axis_vec = goal - start
            length = np.linalg.norm(axis_vec)
            if length > 0.1:
                normal = np.array([-axis_vec[1], axis_vec[0]]) / length
                mid = (start + goal) / 2.0
                bend_pt = mid + normal * min(0.2, length * 0.08)   # small bend
                path = [start.copy(), bend_pt, goal.copy()]
            else:
                path = [start.copy(), goal.copy()]
            mode = "guided_fallback"

        # Ensure path endpoints are exactly start and goal
        path[0] = start.copy()
        path[-1] = goal.copy()
        
        canonical_path = list(reversed(path)) if flipped else list(path)
        hypothesis_signatures[key] = encode_signature(
            canonical_path, canonical_start, canonical_goal
        )
        if not path or np.linalg.norm(np.asarray(path[-1]) - goal) > 1e-6:
            path = [start, goal]
            mode = "direct"

        canonical_path = list(reversed(path)) if flipped else list(path)
        hypothesis_signatures[key] = encode_signature(
            canonical_path, canonical_start, canonical_goal
        )
        print(
            f"[SIGNATURE:{hypothesis_label}] edge={key} action=created "
            f"vertices={len(path)}",
            flush=True,
        )
        return path, mode, None

    canonical_guide = decode_signature(stored_signature, canonical_start, canonical_goal)
    guide_path = list(reversed(canonical_guide)) if flipped else canonical_guide

    path = snap_guide_to_samples(
        guide_path, samples, sample_tree, used_indices, radius=guide_snap_radius
    )
    mode = "guided"
    if not path or np.linalg.norm(np.asarray(path[-1]) - goal) > 1e-6:
        path = greedy_nn_path(
            start, goal, samples, sample_tree=sample_tree, used_indices=used_indices
        )
        mode = "greedy_nn"
        if not path or np.linalg.norm(np.asarray(path[-1]) - goal) > 1e-6:
            path = [start, goal]
            mode = "direct"

    canonical_path = list(reversed(path)) if flipped else list(path)
    guide_error = signature_distance_cost(
        canonical_path, canonical_start, canonical_goal, stored_signature
    )
    print(
        f"[SIGNATURE:{hypothesis_label}] edge={key} action=reused "
        f"guide_error={guide_error:.3f}",
        flush=True,
    )
    return path, mode, guide_error

def build_constellation_routes(
    hypothesis: "Hypothesis",
    cones: np.ndarray,
    samples: np.ndarray,
    sample_tree,
    max_edges: int = MAX_ROUTES_PER_HYPOTHESIS if 'MAX_ROUTES_PER_HYPOTHESIS' in dir() else 32,
    neighbor_k: int = 2,
    max_distance: float = 5.0,
    guide_snap_radius: float = 0.9,
) -> list[dict]:
    """Build this hypothesis's routes for every candidate cone-cone edge
    visible this frame, using Step 4's signature-guided pathfinder against
    this hypothesis's own persistent graph_edges/signatures memory.

    `cones` is (N, 3): [cone_id, x, y], already in the frame that `samples`
    and `sample_tree` live in (hypothesis-local, consistent with the existing
    connector_worker convention). Mutates hypothesis.graph_edges and
    hypothesis.signatures in place. Does not touch hypothesis.route_vertices —
    that's set by the caller (build_hypothesis_constellation) after
    deduplication.
    """
    hypothesis_label = f"H{hypothesis.hypothesis_id + 1}"
    cones = np.asarray(cones, dtype=float).reshape(-1, 3)
    if len(cones) < 2 or len(samples) == 0 or sample_tree is None:
        route_debug_summary(hypothesis_label, [])
        return []

    cone_frame = pd.DataFrame(cones, columns=["cone_id", "x", "y"])
    candidate_edges = local_nn_edges(
        cone_frame, neighbors=neighbor_k, max_distance=max_distance
    )
    hypothesis.graph_edges.update(tuple(sorted(edge)) for edge in candidate_edges)

    lookup = {
        int(row.cone_id): np.array([row.x, row.y], dtype=float)
        for row in cone_frame.itertuples(index=False)
    }
    visible_ids = set(lookup)
    edges = [
        edge for edge in hypothesis.graph_edges
        if edge[0] in visible_ids and edge[1] in visible_ids
    ]
    edges.sort(
        key=lambda edge: (
            float(np.linalg.norm(lookup[edge[0]] - lookup[edge[1]])),
            edge,
        )
    )
    edges = edges[:max_edges]

    used_indices: set[int] = set()
    routes = []
    for a, b in edges:
        start = lookup[a]
        goal = lookup[b]
        path, mode, guide_error = find_signature_guided_path(
            a, b, start, goal, samples, sample_tree, used_indices,
            hypothesis.signatures, hypothesis_label=hypothesis_label,
            guide_snap_radius=guide_snap_radius,
        )
        routes.append(
            {
                "edge": [a, b],
                "mode": mode,
                "guide_error": guide_error,
                "path": path_to_json_path(path),
                "raw_path": [np.asarray(p, dtype=float) for p in path],
            }
        )

    route_debug_summary(hypothesis_label, routes)
    return routes


def collect_selected_route_vertices(routes: list[dict]) -> np.ndarray:
    """Flatten every route's raw_path into one (N, 2) array — only the points
    the pathfinder actually selected this frame, nothing from the raw
    candidate sample cloud."""
    points = [
        np.asarray(point, dtype=float)
        for route in routes
        for point in route.get("raw_path", [])
    ]
    if not points:
        return np.empty((0, 2), dtype=float)
    return np.vstack(points)


def deduplicate_route_vertices(vertices: np.ndarray, tolerance: float = 0.05) -> np.ndarray:
    """Merge near-duplicate route vertices (shared cone endpoints, overlapping
    guided paths across edges) within `tolerance` metres into single points."""
    vertices = np.asarray(vertices, dtype=float).reshape(-1, 2)
    if len(vertices) == 0:
        return vertices

    tree = cKDTree(vertices)
    claimed = np.zeros(len(vertices), dtype=bool)
    kept = []
    for index in range(len(vertices)):
        if claimed[index]:
            continue
        cluster = np.asarray(tree.query_ball_point(vertices[index], r=tolerance), dtype=int)
        claimed[cluster] = True
        kept.append(vertices[cluster].mean(axis=0))
    return np.asarray(kept, dtype=float)


def build_hypothesis_constellation(
    hypothesis: "Hypothesis",
    cones: np.ndarray,
    samples: np.ndarray,
    sample_tree,
    dedupe_tolerance: float = 0.05,
    **route_kwargs,
) -> tuple[list[dict], np.ndarray]:
    """
    Build routes for one hypothesis and store both local and world-frame vertices.
    Returns (routes, unique_vertices_local).
    """
    hypothesis_label = f"H{hypothesis.hypothesis_id + 1}"
    routes = build_constellation_routes(hypothesis, cones, samples, sample_tree, **route_kwargs)
    raw_vertices = collect_selected_route_vertices(routes)
    unique_vertices = deduplicate_route_vertices(raw_vertices, tolerance=dedupe_tolerance)
    hypothesis.route_vertices = unique_vertices  # local frame

    # ---- NEW: store world frame vertices ----
    R, t = pose_matrix(hypothesis.x, hypothesis.y, hypothesis.theta)
    world_vertices = transform_points(unique_vertices, R, t)
    hypothesis.route_vertices_world = world_vertices
    # -----------------------------------------

    print(
        f"[CONSTELLATION:{hypothesis_label}] candidate_samples={len(samples)} "
        f"routes={len(routes)} icp_points={len(unique_vertices)}",
        flush=True,
    )
    return routes, unique_vertices

def route_debug_summary(hypothesis_label, routes):
    """[ROUTE:Hx] debug line: route count and count of unique selected
    vertices across all of a hypothesis's routes this frame. `routes` is a
    list of dicts each containing a 'raw_path' (or 'path') of points."""
    vertex_set = set()
    for route in routes:
        for point in route.get("raw_path", route.get("path", [])):
            vertex_set.add((round(float(point[0]), 4), round(float(point[1]), 4)))
    print(
        f"[ROUTE:{hypothesis_label}] routes={len(routes)} "
        f"selected_vertices={len(vertex_set)}",
        flush=True,
    )

@dataclass
class Landmark:
    landmark_id: int
    position: np.ndarray
    observation_count: int = 1

    def __post_init__(self) -> None:
        self.landmark_id = int(self.landmark_id)
        self.position = np.asarray(self.position, dtype=float).reshape(2)
        self.observation_count = int(self.observation_count)

    def as_dict(self) -> dict:
        return {
            "landmark_id": self.landmark_id,
            "position": self.position.tolist(),
            "observation_count": self.observation_count,
        }

    @staticmethod
    def from_dict(data: dict) -> "Landmark":
        return Landmark(**data)

@dataclass
class Hypothesis:
    x: float
    y: float
    theta: float
    weight: float = 1.0
    hypothesis_id: int = -1
    v: float = 0.0
    omega: float = 0.0
    covariance: np.ndarray = field(
        default_factory=lambda: SLAM_INITIAL_COVARIANCE.copy()
    )
    landmarks: list[Landmark] = field(default_factory=list)
    signatures: dict = field(default_factory=dict)
    graph_edges: set[tuple[int, int]] = field(default_factory=set)
    route_vertices: np.ndarray = field(
        default_factory=lambda: np.empty((0, 2), dtype=float)
    )
    route_vertices_world: np.ndarray = field(          # NEW
        default_factory=lambda: np.empty((0, 2), dtype=float)
    )

    def __post_init__(self) -> None:
        self.x = float(self.x)
        self.y = float(self.y)
        self.theta = wrap_angle(float(self.theta))
        self.weight = float(self.weight)
        self.hypothesis_id = int(self.hypothesis_id)
        self.v = float(self.v)
        self.omega = float(self.omega)
        self.landmarks = [
            landmark if isinstance(landmark, Landmark) else Landmark.from_dict(landmark)
            for landmark in self.landmarks
        ]
        covariance = np.asarray(self.covariance, dtype=float)
        expected_dim = 5 + 2 * len(self.landmarks)
        if covariance.shape != (expected_dim, expected_dim):
            raise ValueError(
                f"Hypothesis covariance must have shape "
                f"({expected_dim}, {expected_dim}) for {len(self.landmarks)} "
                f"landmarks, received {covariance.shape}"
            )
        if not np.all(np.isfinite(covariance)):
            raise ValueError("Hypothesis covariance contains non-finite values")
        self.covariance = 0.5 * (covariance + covariance.T)
        self.signatures = copy.deepcopy(dict(self.signatures))
        self.graph_edges = {tuple(sorted((int(a), int(b)))) for a, b in self.graph_edges}
        self.route_vertices = np.asarray(self.route_vertices, dtype=float).reshape(-1, 2)
        self.route_vertices_world = np.asarray(self.route_vertices_world, dtype=float).reshape(-1, 2)  # NEW

    def state_vector(self) -> np.ndarray:
        return np.array([self.x, self.y, self.theta, self.v, self.omega], dtype=float)

    def as_dict(self) -> dict:
        return {
            "x": self.x,
            "y": self.y,
            "theta": self.theta,
            "v": self.v,
            "omega": self.omega,
            "weight": self.weight,
            "hypothesis_id": self.hypothesis_id,
            "covariance": self.covariance.tolist(),
            "landmarks": [landmark.as_dict() for landmark in self.landmarks],
            "signatures": copy.deepcopy(self.signatures),
            "graph_edges": sorted([list(edge) for edge in self.graph_edges]),
            "route_vertices": self.route_vertices.tolist(),
            "route_vertices_world": self.route_vertices_world.tolist(),   # NEW
        }

    @classmethod
    def from_state_vector(
        cls,
        state: np.ndarray,
        *,
        hypothesis_id: int,
        weight: float,
        covariance: np.ndarray,
        landmarks: list[Landmark] | None = None,
        signatures: dict | None = None,
        graph_edges: set[tuple[int, int]] | None = None,
        route_vertices: np.ndarray | None = None,
        route_vertices_world: np.ndarray | None = None,    # NEW
    ) -> "Hypothesis":
        vector = np.asarray(state, dtype=float).reshape(5)
        return cls(
            x=vector[0], y=vector[1], theta=vector[2], v=vector[3], omega=vector[4],
            weight=weight, hypothesis_id=hypothesis_id, covariance=covariance,
            landmarks=[] if landmarks is None else landmarks,
            signatures={} if signatures is None else signatures,
            graph_edges=set() if graph_edges is None else graph_edges,
            route_vertices=np.empty((0, 2)) if route_vertices is None else route_vertices,
            route_vertices_world=np.empty((0, 2)) if route_vertices_world is None else route_vertices_world,
        )

    @staticmethod
    def from_dict(d: dict) -> "Hypothesis":
        d = dict(d)
        d["graph_edges"] = {tuple(sorted(edge)) for edge in d.get("graph_edges", [])}
        d["route_vertices"] = np.asarray(
            d.get("route_vertices", []), dtype=float
        ).reshape(-1, 2)
        d["route_vertices_world"] = np.asarray(                     # NEW
            d.get("route_vertices_world", []), dtype=float
        ).reshape(-1, 2)
        return Hypothesis(**d)

@dataclass
class ICPResult:
    rotation: np.ndarray
    translation: np.ndarray
    rmse: float
    fitness: float
    iterations: int
    converged: bool
    route_correspondences: list[tuple[int, int]]
    matches: int = 0                      # NEW
    source_points: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    target_points: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))

    def as_dict(self) -> dict:
        return {
            "rotation": self.rotation.tolist(),
            "translation": self.translation.tolist(),
            "rmse": self.rmse if math.isfinite(self.rmse) else None,
            "fitness": self.fitness,
            "iterations": self.iterations,
            "converged": self.converged,
            "matches": self.matches,
            "source_points": self.source_points.tolist() if len(self.source_points) else [],
            "target_points": self.target_points.tolist() if len(self.target_points) else [],
        }


def icp_register_constellations(
    hypothesis: "Hypothesis",
    source_vertices: np.ndarray,
    target_vertices: np.ndarray,
    predicted_pose: tuple[float, float, float],
    max_iterations: int = ICP_MAX_ITERATIONS,
    tolerance: float = ICP_TOLERANCE,
    max_association_distance: float = ICP_MAX_ASSOCIATION_DISTANCE,
    min_correspondences: int = ICP_MIN_CORRESPONDENCES,
    logger: Callable[[str], None] | None = None,
) -> ICPResult:
    hypothesis_label = f"H{hypothesis.hypothesis_id + 1}"
    source = np.asarray(source_vertices, dtype=float).reshape(-1, 2)
    target = np.asarray(target_vertices, dtype=float).reshape(-1, 2)

    x, y, theta = predicted_pose
    initial_rotation, initial_translation = pose_matrix(x, y, theta)

    if logger is not None:
        logger(f"[ICP:{hypothesis_label}] source={len(source)} target={len(target)}")

    result = ICPResult(
        rotation=initial_rotation.copy(),
        translation=initial_translation.copy(),
        rmse=math.inf,
        fitness=0.0,
        iterations=0,
        converged=False,
        route_correspondences=[],
        matches=0,
        source_points=np.empty((0, 2)),
        target_points=np.empty((0, 2)),
    )

    if len(source) < min_correspondences or len(target) < min_correspondences:
        if logger is not None:
            logger(f"[ICP:{hypothesis_label}] skipped | source={len(source)} target={len(target)}")
        return result

    tree = cKDTree(target)
    rotation = initial_rotation.copy()
    translation = initial_translation.copy()
    prev_rmse = float('inf')

    for iteration in range(1, max_iterations + 1):
        transformed = transform_points(source, rotation, translation)
        distances, indices = tree.query(transformed, k=1, distance_upper_bound=max_association_distance)
        valid = np.isfinite(distances) & (indices < len(target))

        if np.count_nonzero(valid) > min_correspondences:
            dists_valid = distances[valid]
            threshold = np.percentile(dists_valid, 80)
            valid_mask = valid.copy()
            valid_mask[valid] = (distances[valid] <= threshold)
            valid = valid_mask & valid
            matches = int(np.count_nonzero(valid))
            if matches < min_correspondences:
                break
        else:
            matches = int(np.count_nonzero(valid))
            if matches < min_correspondences:
                break

        source_indices = np.flatnonzero(valid)
        target_indices = indices[valid]
        source_matched = transformed[source_indices]
        target_matched = target[target_indices]

        residuals = source_matched - target_matched
        huber_delta = 0.5
        weights = np.ones(len(residuals))
        for i, r in enumerate(residuals):
            norm_r = np.linalg.norm(r)
            if norm_r > huber_delta:
                weights[i] = huber_delta / norm_r

        source_centroid = np.average(source_matched, weights=weights, axis=0)
        target_centroid = np.average(target_matched, weights=weights, axis=0)
        centered_source = source_matched - source_centroid
        centered_target = target_matched - target_centroid
        weighted_cov = centered_source.T @ (weights[:, None] * centered_target)
        U, _, Vt = np.linalg.svd(weighted_cov)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0.0:
            Vt[-1, :] *= -1.0
            R = Vt.T @ U.T
        t = target_centroid - R @ source_centroid

        rotation = R @ rotation
        translation = R @ translation + t

        corrected = transform_points(source_matched, rotation, translation)
        residuals_final = corrected - target_matched
        rmse = float(np.sqrt(np.mean(np.sum(residuals_final ** 2, axis=1))))
        fitness = float(matches / max(len(source), 1))
        converged = abs(prev_rmse - rmse) <= tolerance
        prev_rmse = rmse

        # Store everything in result
        result.rotation = rotation
        result.translation = translation
        result.rmse = rmse
        result.fitness = fitness
        result.iterations = iteration
        result.converged = converged
        result.route_correspondences = list(zip(source_indices.tolist(), target_indices.tolist()))
        result.matches = matches
        result.source_points = source_matched
        result.target_points = target_matched

        if logger is not None:
            logger(
                f"[ICP:{hypothesis_label}] iteration={iteration} "
                f"rmse={rmse:.3f} fitness={fitness:.3f} matches={matches} converged={converged}"
            )

        if converged:
            break

    return result


def validate_icp_result(
    result: ICPResult,
    min_fitness: float = 0.3,
    max_rmse: float = 1.0,
) -> bool:
    """Sanity gate before trusting an ICP result for weighting/measurement
    update. Per Step 10, a failing hypothesis is NOT deleted — it just gets
    prediction-only treatment and a lower weight. This function only reports
    validity; the caller decides what to do with an invalid result."""
    if not math.isfinite(result.rmse):
        return False
    if result.fitness < min_fitness:
        return False
    if result.rmse > max_rmse:
        return False
    return True
def associate_raw_cones_after_icp(
    hypothesis: "Hypothesis",
    raw_cone_obs: np.ndarray,
    icp_result: ICPResult,
    max_association_distance: float = ICP_MAX_ASSOCIATION_DISTANCE,
    logger: Callable[[str], None] | None = None,
) -> tuple[list[tuple[int, int, float]], np.ndarray]:
    """Apply the constellation ICP transform to raw cone centres, then match
    against this hypothesis's own landmark list. One observation per landmark
    (greedy nearest, closest distance wins ties). Returns:
      matched: list of (obs_index, landmark_index, residual_distance)
      unmatched: (M, 2) array of unmatched cone observations (local frame,
                 for Step 9 new-landmark initialization)
    """
    hypothesis_label = f"H{hypothesis.hypothesis_id + 1}"
    cones = np.asarray(raw_cone_obs, dtype=float).reshape(-1, 2)
    landmark_positions = (
        np.asarray([lm.position for lm in hypothesis.landmarks], dtype=float).reshape(-1, 2)
        if hypothesis.landmarks else np.empty((0, 2), dtype=float)
    )

    if len(cones) == 0:
        if logger is not None:
            logger(f"[ASSOC:{hypothesis_label}] observations=0 matched=0 new=0 rejected=0")
        return [], np.empty((0, 2), dtype=float)

    if len(landmark_positions) == 0:
        if logger is not None:
            logger(
                f"[ASSOC:{hypothesis_label}] observations={len(cones)} "
                f"matched=0 new={len(cones)} rejected=0"
            )
        return [], cones

    transformed = transform_points(cones, icp_result.rotation, icp_result.translation)
    tree = cKDTree(landmark_positions)
    distances, indices = tree.query(
        transformed, k=1, distance_upper_bound=max_association_distance
    )

    candidates = []
    for obs_idx in range(len(cones)):
        distance = distances[obs_idx]
        landmark_idx = indices[obs_idx]
        if np.isfinite(distance) and landmark_idx < len(landmark_positions):
            candidates.append((float(distance), obs_idx, int(landmark_idx)))
    candidates.sort()

    matched = []
    used_obs: set[int] = set()
    used_landmarks: set[int] = set()
    for distance, obs_idx, landmark_idx in candidates:
        if obs_idx in used_obs or landmark_idx in used_landmarks:
            continue
        matched.append((obs_idx, landmark_idx, distance))
        used_obs.add(obs_idx)
        used_landmarks.add(landmark_idx)
        if logger is not None:
            logger(
                f"[ASSOC:{hypothesis_label}] obs={obs_idx} -> "
                f"landmark={landmark_idx} residual={distance:.2f}m"
            )

    unmatched_mask = np.array(
        [idx not in used_obs for idx in range(len(cones))], dtype=bool
    )
    unmatched = cones[unmatched_mask]
    rejected = len(cones) - len(matched) - len(unmatched)  # always 0 given greedy logic above

    if logger is not None:
        logger(
            f"[ASSOC:{hypothesis_label}] observations={len(cones)} "
            f"matched={len(matched)} new={len(unmatched)} rejected={max(rejected, 0)}"
        )

    return matched, unmatched

def expected_joint_dim(hypothesis: "Hypothesis") -> int:
    return 5 + 2 * len(hypothesis.landmarks)


def joint_state_vector(hypothesis: "Hypothesis") -> np.ndarray:
    landmark_part = (
        np.concatenate([lm.position for lm in hypothesis.landmarks])
        if hypothesis.landmarks else np.empty((0,), dtype=float)
    )
    return np.concatenate([hypothesis.state_vector(), landmark_part])


def _write_joint_state(hypothesis: "Hypothesis", state: np.ndarray) -> None:
    hypothesis.x = float(state[0])
    hypothesis.y = float(state[1])
    hypothesis.theta = wrap_angle(float(state[2]))   # wrap
    hypothesis.v = float(state[3])
    hypothesis.omega = float(state[4])
    for i, landmark in enumerate(hypothesis.landmarks):
        landmark.position = state[5+2*i : 7+2*i].copy()

def predict_landmark_measurement(vehicle_state: np.ndarray, landmark_position: np.ndarray) -> np.ndarray:
    """z_hat = R(theta)^T (L - p). Consistent with the existing world_to_local
    convention used elsewhere in slam_core (same rotation sign)."""
    x, y, theta = vehicle_state[0], vehicle_state[1], vehicle_state[2]
    dx = landmark_position[0] - x
    dy = landmark_position[1] - y
    c, s = math.cos(theta), math.sin(theta)
    return np.array([c * dx + s * dy, -s * dx + c * dy], dtype=float)


def build_measurement_jacobian(
    vehicle_state: np.ndarray, landmark_position: np.ndarray,
    landmark_slot_index: int, total_dim: int,
) -> np.ndarray:
    x, y, theta = vehicle_state[0], vehicle_state[1], vehicle_state[2]
    dx = landmark_position[0] - x
    dy = landmark_position[1] - y
    c, s = math.cos(theta), math.sin(theta)

    H = np.zeros((2, total_dim), dtype=float)
    H[0, 0], H[0, 1], H[0, 2] = -c, -s, -s * dx + c * dy
    H[1, 0], H[1, 1], H[1, 2] = s, -c, -c * dx - s * dy
    col = 5 + 2 * landmark_slot_index
    H[0, col], H[0, col + 1] = c, s
    H[1, col], H[1, col + 1] = -s, c
    return H


def update_associated_landmark(
    hypothesis: "Hypothesis", landmark_slot_index: int,
    cone_obs_local: np.ndarray, sensor_noise: np.ndarray,
    logger: Callable[[str], None] | None = None,
) -> None:
    """One Joseph-form EKF update for a single matched landmark. Mutates
    hypothesis.x/y/theta/v/omega, hypothesis.landmarks[...].position, and
    hypothesis.covariance in place. Route/constellation points never reach
    here — only cone_obs_local, the raw sensor measurement."""
    hypothesis_label = f"H{hypothesis.hypothesis_id + 1}"
    total_dim = expected_joint_dim(hypothesis)
    state = joint_state_vector(hypothesis)
    landmark_position = hypothesis.landmarks[landmark_slot_index].position

    z_hat = predict_landmark_measurement(state, landmark_position)
    residual = np.asarray(cone_obs_local, dtype=float) - z_hat
    H = build_measurement_jacobian(state, landmark_position, landmark_slot_index, total_dim)
    P = hypothesis.covariance

    S = H @ P @ H.T + sensor_noise
    K = P @ H.T @ np.linalg.inv(S)
    delta = K @ residual

    trace_before = float(np.trace(P))
    state = state + delta
    state[2] = wrap_angle(state[2])

    I = np.eye(total_dim)
    KH = K @ H
    P_new = (I - KH) @ P @ (I - KH).T + K @ sensor_noise @ K.T
    P_new = 0.5 * (P_new + P_new.T)

    _write_joint_state(hypothesis, state)
    hypothesis.covariance = P_new
    trace_after = float(np.trace(P_new))

    if logger is not None:
        logger(
            f"[UPDATE:{hypothesis_label}] landmark={landmark_slot_index} "
            f"innovation=[{residual[0]:.3f},{residual[1]:.3f}]"
        )
        logger(
            f"[UPDATE:{hypothesis_label}] dstate=[{np.array2string(delta[:5], precision=3)}] "
            f"trace(P)={trace_before:.3f}->{trace_after:.3f}"
        )


def update_hypothesis_from_associations(
    hypothesis: "Hypothesis", matched: list[tuple[int, int, float]],
    cone_obs: np.ndarray, sensor_noise: np.ndarray | None = None,
    logger: Callable[[str], None] | None = None,
) -> None:
    """Sequentially apply Step 8's update for each matched (obs_idx,
    landmark_idx, _) pair. Sequential single-landmark updates are used rather
    than one batched update, since matches are one-to-one and effectively
    independent given the shared vehicle state is re-linearized each time —
    order doesn't matter for a converged filter but does introduce a small,
    standard EKF path-dependence; acceptable for this application."""
    if sensor_noise is None:
        sensor_noise = np.diag([SLAM_OBS_SIGMA ** 2, SLAM_OBS_SIGMA ** 2])
    cone_obs = np.asarray(cone_obs, dtype=float).reshape(-1, 2)
    for obs_idx, landmark_idx, _distance in matched:
        update_associated_landmark(
            hypothesis, landmark_idx, cone_obs[obs_idx], sensor_noise, logger=logger
        )

def initialize_landmark(
    hypothesis: "Hypothesis", cone_obs_local: np.ndarray,
    sensor_noise: np.ndarray | None = None,
    merge_radius: float = 0.45,
    logger: Callable[[str], None] | None = None,
) -> Landmark | None:
    """Returns None (and merges into the nearest existing landmark's
    observation count) if cone_obs_local's implied world position falls
    within merge_radius of an existing landmark this hypothesis already
    owns — prevents runaway duplicate landmarks when ICP association
    slightly misses a real match. Otherwise creates and returns a new
    Landmark as before."""
    if sensor_noise is None:
        sensor_noise = np.diag([SLAM_OBS_SIGMA ** 2, SLAM_OBS_SIGMA ** 2])
    hypothesis_label = f"H{hypothesis.hypothesis_id + 1}"

    state = hypothesis.state_vector()
    x, y, theta = state[0], state[1], state[2]
    c, s = math.cos(theta), math.sin(theta)
    zx, zy = float(cone_obs_local[0]), float(cone_obs_local[1])
    world_position = np.array([x + c * zx - s * zy, y + s * zx + c * zy], dtype=float)

    if hypothesis.landmarks:
        existing_positions = np.asarray([lm.position for lm in hypothesis.landmarks])
        distances = np.linalg.norm(existing_positions - world_position, axis=1)
        nearest_idx = int(np.argmin(distances))
        if distances[nearest_idx] <= merge_radius:
            hypothesis.landmarks[nearest_idx].observation_count += 1
            if logger is not None:
                logger(
                    f"[MAP:{hypothesis_label}] merged into existing landmark="
                    f"{hypothesis.landmarks[nearest_idx].landmark_id} "
                    f"distance={distances[nearest_idx]:.2f}m (no new landmark created)"
                )
            return None

    landmark = augment_joint_state(hypothesis, world_position)
    augment_joint_covariance(hypothesis, world_position, cone_obs_local, sensor_noise)
    if logger is not None:
        logger(
            f"[MAP:{hypothesis_label}] initialized landmark={landmark.landmark_id} "
            f"position=[{world_position[0]:.2f},{world_position[1]:.2f}]"
        )
    return landmark


def augment_joint_state(hypothesis: "Hypothesis", world_position: np.ndarray) -> Landmark:
    next_id = max((lm.landmark_id for lm in hypothesis.landmarks), default=-1) + 1
    landmark = Landmark(landmark_id=next_id, position=world_position, observation_count=1)
    hypothesis.landmarks.append(landmark)
    return landmark


def augment_joint_covariance(
    hypothesis: "Hypothesis", world_position: np.ndarray,
    cone_obs_local: np.ndarray, sensor_noise: np.ndarray,
) -> None:
    """Standard EKF-SLAM state augmentation. Assumes augment_joint_state was
    already called (hypothesis.landmarks already includes the new landmark),
    so old_dim below is measured BEFORE this landmark's covariance block is
    appended — i.e. old_dim = new total_dim - 2."""
    P = hypothesis.covariance  # (old_dim, old_dim), old_dim = new_dim - 2
    old_dim = P.shape[0]
    theta = hypothesis.theta
    c, s = math.cos(theta), math.sin(theta)
    zx, zy = float(cone_obs_local[0]), float(cone_obs_local[1])

    J_xr = np.zeros((2, old_dim), dtype=float)
    J_xr[0, 0], J_xr[1, 1] = 1.0, 1.0
    J_xr[0, 2] = -s * zx - c * zy
    J_xr[1, 2] = c * zx - s * zy
    J_z = np.array([[c, -s], [s, c]], dtype=float)

    cross = P @ J_xr.T                      # (old_dim, 2)
    landmark_block = J_xr @ P @ J_xr.T + J_z @ sensor_noise @ J_z.T  # (2, 2)

    new_dim = old_dim + 2
    P_new = np.zeros((new_dim, new_dim), dtype=float)
    P_new[:old_dim, :old_dim] = P
    P_new[:old_dim, old_dim:] = cross
    P_new[old_dim:, :old_dim] = cross.T
    P_new[old_dim:, old_dim:] = landmark_block
    hypothesis.covariance = 0.5 * (P_new + P_new.T)


def update_landmark_metadata(
    landmark: Landmark, confirmed_threshold: int = 2,
) -> bool:
    """Increment observation count; return True if now confirmed."""
    landmark.observation_count += 1
    return landmark.observation_count >= confirmed_threshold


def log_map_summary(hypothesis: "Hypothesis", confirmed_threshold: int = 2,
                     logger: Callable[[str], None] | None = None) -> None:
    hypothesis_label = f"H{hypothesis.hypothesis_id + 1}"
    confirmed = sum(1 for lm in hypothesis.landmarks if lm.observation_count >= confirmed_threshold)
    tentative = len(hypothesis.landmarks) - confirmed
    message = f"[MAP:{hypothesis_label}] total={len(hypothesis.landmarks)} confirmed={confirmed} tentative={tentative}"
    (logger or print)(message)

def update_hypothesis_weight(
    hypothesis: "Hypothesis", icp_result: ICPResult,
    matched: list[tuple[int, int, float]], sensor_sigma: float = SLAM_OBS_SIGMA,
    skip_log_penalty: float = -2.0,   # mild, not annihilating
) -> float:
    if not math.isfinite(icp_result.rmse):
        # No ICP evidence this frame (e.g. too few visible cones) — don't
        # zero the hypothesis out; apply a mild penalty relative to its
        # last known log-weight so a single quiet frame doesn't erase a
        # long track record of good tracking.
        return math.log(max(hypothesis.weight, 1e-6)) + skip_log_penalty

    log_weight = -icp_result.rmse / max(sensor_sigma, 1e-6)
    log_weight += math.log(max(icp_result.fitness, 1e-6))
    log_weight += math.log(1.0 + len(matched))
    variance = sensor_sigma ** 2
    for _obs_idx, _landmark_idx, distance in matched:
        log_weight += -0.5 * (distance ** 2) / variance
    return log_weight

def normalize_five_weights(log_weights: list[float]) -> np.ndarray:
    log_weights = np.asarray(log_weights, dtype=float).reshape(-1)
    if len(log_weights) != SLAM_N_PARTICLES:
        raise ValueError(f"Expected {SLAM_N_PARTICLES} log-weights, received {len(log_weights)}")
    shifted = log_weights - np.max(log_weights)  # log-sum-exp stability
    weights = np.exp(shifted)
    weights /= np.sum(weights)
    return weights


def log_weights_summary(hypotheses: list["Hypothesis"]) -> None:
    parts = " ".join(f"H{h.hypothesis_id + 1}={h.weight:.2f}" for h in hypotheses)
    print(f"[WEIGHTS] {parts}", flush=True)

@dataclass
class FusionResult:
    state: np.ndarray       # [x, y, theta, v, omega]
    covariance: np.ndarray  # 5x5, vehicle-only
    map_index: int
    map_weight: float
    disagreement: float     # meters, MAP position vs fused position


def fuse_vehicle_hypotheses(hypotheses: list["Hypothesis"]) -> FusionResult:
    if len(hypotheses) != SLAM_N_PARTICLES:
        raise ValueError(f"Expected {SLAM_N_PARTICLES} hypotheses, received {len(hypotheses)}")

    weights = np.array([h.weight for h in hypotheses], dtype=float)
    weights = weights / max(np.sum(weights), 1e-12)

    x = float(np.sum(weights * np.array([h.x for h in hypotheses])))
    y = float(np.sum(weights * np.array([h.y for h in hypotheses])))
    v = float(np.sum(weights * np.array([h.v for h in hypotheses])))
    omega = float(np.sum(weights * np.array([h.omega for h in hypotheses])))
    sin_sum = float(np.sum(weights * np.sin(np.array([h.theta for h in hypotheses]))))
    cos_sum = float(np.sum(weights * np.cos(np.array([h.theta for h in hypotheses]))))
    theta = math.atan2(sin_sum, cos_sum)
    fused_state = np.array([x, y, theta, v, omega], dtype=float)

    mixture_covariance = np.zeros((5, 5), dtype=float)
    for weight, hypothesis in zip(weights, hypotheses):
        vehicle_covariance = hypothesis.covariance[:5, :5]
        diff = hypothesis.state_vector() - fused_state
        diff[2] = wrap_angle(diff[2])
        mixture_covariance += weight * (vehicle_covariance + np.outer(diff, diff))
    mixture_covariance = 0.5 * (mixture_covariance + mixture_covariance.T)

    map_index = int(np.argmax(weights))
    map_hypothesis = hypotheses[map_index]
    disagreement = float(math.hypot(map_hypothesis.x - x, map_hypothesis.y - y))

    return FusionResult(
        state=fused_state, covariance=mixture_covariance,
        map_index=map_index, map_weight=float(weights[map_index]),
        disagreement=disagreement,
    )


def log_fusion_summary(fusion: FusionResult) -> None:
    print(
        f"[FUSION] state=[{np.array2string(fusion.state, precision=3)}] "
        f"trace(P)={float(np.trace(fusion.covariance)):.3f}",
        flush=True,
    )
    print(
        f"[FUSION] MAP=H{fusion.map_index + 1} weight={fusion.map_weight:.2f} "
        f"disagreement={fusion.disagreement:.2f}m",
        flush=True,
    )

def log_covariance_growth(
    hypotheses: list["Hypothesis"],
    update_duration_sec: float | None = None,
) -> None:
    """Step 13 instrumentation for the covariance-size question raised during
    Step 9 review. Not part of the estimator — purely observational. Call
    this once per frame, after all landmark augmentation for that frame is
    done, to track whether joint-state growth is actually a problem for this
    track before reaching for marginalization/eviction (see design notes)."""
    dims = [h.covariance.shape[0] for h in hypotheses]
    landmark_counts = [len(h.landmarks) for h in hypotheses]
    max_dim = max(dims)
    max_landmarks = max(landmark_counts)

    timing = f" update_sec={update_duration_sec:.4f}" if update_duration_sec is not None else ""
    print(
        f"[COVGROWTH] dims={dims} landmarks={landmark_counts} "
        f"max_dim={max_dim} max_landmarks={max_landmarks}{timing}",
        flush=True,
    )

    if max_dim > 400:  # ~(5 + 2*198); adjust once you know your real track's cone count
        print(
            f"[COVGROWTH] WARNING: max covariance dim={max_dim} exceeds 400 — "
            f"revisit marginalization if update_duration_sec is growing frame over frame",
            flush=True,
        )