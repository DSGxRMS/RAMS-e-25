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
FIGURES_DIR = RUNTIME_DIR / "figures"          # one immutable snapshot per frame (never overwritten)
FIGURE_KEEP_FRAMES = 60
WORKER_MAX_FRAME_LAG = 3  # latest-snapshot workers drop, rather than queue, older work
ICP_SUMMARY_PATH = RUNTIME_DIR / "icp_summary.json"
DATA_ASSOCIATIONS_PATH = RUNTIME_DIR / "associations.json"
PF_STATE_PATH = RUNTIME_DIR / "pf_state.json"
ESEKF_PROXY_CORRECTION_PATH = RUNTIME_DIR / "esekf_proxy_correction.json"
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

ICP_MAX_ITERATIONS = 12
ICP_TOLERANCE = 1e-4
ICP_MAX_ASSOCIATION_DISTANCE = 1.25
ICP_MIN_CORRESPONDENCES = 3

@dataclass
class VehicleState:
    frame: int
    car_x: float
    car_y: float
    heading: float
    stamp_ns: int = 0
    coordinate_frame: str = "map"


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


def write_raw_cones(frame: int, cones: np.ndarray, stamp_ns: int = 0, coordinate_frame: str = "base_link") -> None:
    cones = np.asarray(cones, dtype=float).reshape(-1, 2)
    atomic_write_npz(
        RAW_CONES_PATH,
        frame=np.array([int(frame)]),
        stamp_ns=np.array([int(stamp_ns)], dtype=np.int64),
        coordinate_frame=np.array([coordinate_frame]),
        cones=cones,
    )


def write_hypotheses(frame: int, hypotheses: Iterable["Hypothesis"], stamp_ns: int = 0,
                     coordinate_frame: str = "map") -> None:
    particles = np.asarray(
        [[h.x, h.y, h.theta, h.weight] for h in hypotheses],
        dtype=float,
    ).reshape(-1, 4)
    atomic_write_npz(
        HYPOTHESES_PATH,
        frame=np.array([int(frame)]),
        stamp_ns=np.array([int(stamp_ns)], dtype=np.int64),
        coordinate_frame=np.array([coordinate_frame]),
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


def read_worker_frame_inputs():
    """Atomically-read snapshots and enforce the worker handoff frame contract.

    The files are individually atomic but written separately; this check prevents a
    transient mixture of frame N pose/hypotheses and frame N+1 observations.
    """
    try:
        with np.load(RAW_CONES_PATH, allow_pickle=False) as raw, np.load(HYPOTHESES_PATH, allow_pickle=False) as hyp:
            frame = int(raw["frame"][0])
            stamp_ns = int(raw["stamp_ns"][0])
            if (int(hyp["frame"][0]) != frame or int(hyp["stamp_ns"][0]) != stamp_ns
                    or str(raw["coordinate_frame"][0]) != "base_link" or str(hyp["coordinate_frame"][0]) != "map"):
                return None
            return {"frame": frame, "stamp_ns": stamp_ns, "raw_cones": raw["cones"].copy(),
                    "hypotheses": hyp["particles"].copy()}
    except (FileNotFoundError, OSError, ValueError, KeyError, IndexError):
        return None


def read_routed_constellations(frame: int) -> dict[int, dict]:
    """Read per-hypothesis route/constellation output from connector_worker."""
    data = read_json(ROUTES_PATH, {"hypotheses": []}) or {"hypotheses": []}
    if int(data.get("frame", -1)) != int(frame):
        return {}
    output = {}
    for item in data.get("hypotheses", []):
        try:
            index = int(item["index"])
        except (KeyError, TypeError, ValueError):
            continue
        output[index] = item
    return output


def figure_path(frame: int) -> Path:
    return FIGURES_DIR / f"figure_{int(frame):08d}.json"


def write_figure(frame: int, payload: dict, keep: int = FIGURE_KEEP_FRAMES) -> None:
    """Per-frame constellation snapshot (main graph + every hypothesis). Unlike routes.json it is keyed
    by frame and never overwritten, so a slow reader still gets exactly the frame it asks for."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_text(figure_path(frame), json.dumps(payload, separators=(",", ":")))
    cutoff = int(frame) - int(keep)
    for old in FIGURES_DIR.glob("figure_*.json"):
        try:
            if int(old.stem.split("_")[1]) < cutoff:
                old.unlink()
        except (ValueError, OSError):
            continue


def read_figure(frame: int) -> Optional[dict]:
    data = read_json(figure_path(frame), None)
    if not data or int(data.get("frame", -1)) != int(frame):
        return None
    return data


def _local_to_world_pose(points: np.ndarray, pose: Iterable[float]) -> np.ndarray:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    x, y, theta = [float(value) for value in pose]
    c = math.cos(theta)
    s = math.sin(theta)
    return np.column_stack([x + pts[:, 0] * c - pts[:, 1] * s, y + pts[:, 0] * s + pts[:, 1] * c])


def build_constellation_icp_target(
    base_landmarks_world: np.ndarray,
    constellation: dict | None,
    hypothesis: "Hypothesis",
    max_route_points: int = 256,
) -> tuple[np.ndarray, list[dict]]:
    """
    Build a dense ICP target for one hypothesis.

    The target includes the existing landmark centers plus the hypothesis-local
    constellation cones/routes converted to world frame. Metadata keeps a
    landmark identity attached to every target point where possible.
    """
    points = []
    metadata = []
    landmarks = np.asarray(base_landmarks_world, dtype=float).reshape(-1, 2)
    for landmark_id, point in enumerate(landmarks):
        points.append(point)
        metadata.append(
            {
                "landmark_id": int(landmark_id),
                "kind": "map_landmark",
                "edge": None,
            }
        )

    if constellation:
        pose = (hypothesis.x, hypothesis.y, hypothesis.theta)
        cones = np.asarray(constellation.get("cones", []), dtype=float)
        local_cone_lookup = {}
        if cones.size:
            cones = cones.reshape(-1, 3)
            cone_world = _local_to_world_pose(cones[:, 1:3], pose)
            for row, world_point in zip(cones, cone_world):
                cone_id = int(row[0])
                local_cone_lookup[cone_id] = np.asarray(row[1:3], dtype=float)
                points.append(world_point)
                metadata.append(
                    {
                        "landmark_id": cone_id,
                        "kind": "constellation_cone",
                        "edge": None,
                    }
                )

        route_points_added = 0
        for route in constellation.get("routes", []):
            edge = route.get("edge")
            local_path = np.asarray(route.get("path", []), dtype=float)
            if local_path.size == 0:
                continue
            local_path = local_path.reshape(-1, 2)
            if len(local_path) > 24:
                idx = np.linspace(0, len(local_path) - 1, 24).round().astype(int)
                local_path = local_path[idx]
            world_path = _local_to_world_pose(local_path, pose)
            edge_ids = [int(value) for value in edge] if edge and len(edge) == 2 else []
            for local_point, world_point in zip(local_path, world_path):
                if route_points_added >= max_route_points:
                    break
                nearest_id = None
                if edge_ids:
                    candidates = [
                        (cone_id, local_cone_lookup[cone_id])
                        for cone_id in edge_ids
                        if cone_id in local_cone_lookup
                    ]
                    if candidates:
                        nearest_id = min(
                            candidates,
                            key=lambda item: float(np.linalg.norm(local_point - item[1])),
                        )[0]
                points.append(world_point)
                metadata.append(
                    {
                        "landmark_id": int(nearest_id) if nearest_id is not None else None,
                        "kind": "constellation_route",
                        "edge": edge,
                    }
                )
                route_points_added += 1
            if route_points_added >= max_route_points:
                break

    if not points:
        return np.empty((0, 2), dtype=float), []
    return np.asarray(points, dtype=float).reshape(-1, 2), metadata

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

    return result


def associate_observations_to_landmarks(
    observed_local: np.ndarray,
    landmarks_world: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    max_distance: float = ICP_MAX_ASSOCIATION_DISTANCE,
    target_metadata: list[dict] | None = None,
) -> list[dict]:
    """Assign each observed cone to the nearest known landmark under a pose."""
    observed = np.asarray(observed_local, dtype=float).reshape(-1, 2)
    landmarks = np.asarray(landmarks_world, dtype=float).reshape(-1, 2)
    if len(observed) == 0:
        return []

    observed_world = transform_points(observed, rotation, translation)
    if len(landmarks) == 0:
        return [
            {
                "observation_index": int(index),
                "landmark_id": None,
                "distance": None,
                "observed_local": point_local.tolist(),
                "observed_world": point_world.tolist(),
                "landmark_world": None,
            }
            for index, (point_local, point_world) in enumerate(
                zip(observed, observed_world)
            )
        ]

    tree = cKDTree(landmarks)
    distances, indices = tree.query(
        observed_world,
        k=1,
        distance_upper_bound=max_distance,
    )
    associations = []
    for index, (point_local, point_world, distance, landmark_index) in enumerate(
        zip(observed, observed_world, distances, indices)
    ):
        matched = np.isfinite(distance) and landmark_index < len(landmarks)
        metadata = (
            target_metadata[int(landmark_index)]
            if matched and target_metadata is not None and int(landmark_index) < len(target_metadata)
            else {}
        )
        associations.append(
            {
                "observation_index": int(index),
                "landmark_id": metadata.get("landmark_id", int(landmark_index))
                if matched
                else None,
                "target_index": int(landmark_index) if matched else None,
                "target_kind": metadata.get("kind") if matched else None,
                "edge": metadata.get("edge") if matched else None,
                "distance": float(distance) if matched else None,
                "observed_local": point_local.tolist(),
                "observed_world": point_world.tolist(),
                "landmark_world": landmarks[int(landmark_index)].tolist()
                if matched
                else None,
            }
        )
    return associations


def _normalized_weights(weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=float)
    weights = np.where(np.isfinite(weights) & (weights > 0.0), weights, 0.0)
    total = float(weights.sum())
    if total <= 0.0:
        return np.full(len(weights), 1.0 / max(len(weights), 1), dtype=float)
    return weights / total


def _systematic_resample_indices(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    count = len(weights)
    if count == 0:
        return np.empty(0, dtype=int)
    positions = (rng.random() + np.arange(count)) / count
    cumulative = np.cumsum(weights)
    indices = np.zeros(count, dtype=int)
    source_index = 0
    for sample_index, position in enumerate(positions):
        while source_index < count - 1 and position > cumulative[source_index]:
            source_index += 1
        indices[sample_index] = source_index
    return indices


def particle_filter_correction(
    hypotheses: Iterable["Hypothesis"],
    obs_sigma: float = SLAM_OBS_SIGMA,
    roughen_xy: float = SLAM_ROUGHEN_XY,
    roughen_theta: float = SLAM_ROUGHEN_THETA,
    resample_neff_ratio: float = 0.65,
) -> tuple[list["Hypothesis"], VehicleState, dict]:
    """Normalize ICP likelihoods, estimate car pose, and resample if degenerate."""
    particles = list(hypotheses)
    if not particles:
        raise ValueError("particle_filter_correction requires at least one hypothesis")

    raw_weights = np.array([particle.weight for particle in particles], dtype=float)
    weights = _normalized_weights(raw_weights)
    for particle, weight in zip(particles, weights):
        particle.weight = float(weight)

    xs = np.array([particle.x for particle in particles], dtype=float)
    ys = np.array([particle.y for particle in particles], dtype=float)
    sin_theta = np.array([math.sin(particle.theta) for particle in particles])
    cos_theta = np.array([math.cos(particle.theta) for particle in particles])
    approx_theta = math.atan2(float(weights @ sin_theta), float(weights @ cos_theta))
    approx_state = VehicleState(
        frame=0,
        car_x=float(weights @ xs),
        car_y=float(weights @ ys),
        heading=wrap_angle(approx_theta),
    )

    neff = float(1.0 / np.sum(weights * weights))
    best_index = int(np.argmax(weights))
    resampled = False
    corrected = particles
    if neff < max(1.0, len(particles) * float(resample_neff_ratio)):
        rng = np.random.default_rng()
        indices = _systematic_resample_indices(weights, rng)
        uniform = 1.0 / len(indices)
        corrected = []
        for index in indices:
            parent = particles[int(index)]
            corrected.append(
                Hypothesis(
                    x=parent.x + rng.normal(0.0, roughen_xy),
                    y=parent.y + rng.normal(0.0, roughen_xy),
                    theta=wrap_angle(parent.theta + rng.normal(0.0, roughen_theta)),
                    weight=uniform,
                )
            )
        resampled = True

    diagnostics = {
        "weights": weights.tolist(),
        "effective_particle_count": neff,
        "best_index": best_index,
        "resampled": resampled,
        "obs_sigma": float(obs_sigma),
    }
    return corrected, approx_state, diagnostics


def write_data_associations(frame: int, associations: list[dict]) -> None:
    payload = {"frame": int(frame), "hypotheses": associations}
    atomic_write_text(DATA_ASSOCIATIONS_PATH, json.dumps(payload, indent=2))


def write_pf_state(frame: int, state: VehicleState, diagnostics: dict) -> None:
    payload = {
        "frame": int(frame),
        "state": {
            "x": float(state.car_x),
            "y": float(state.car_y),
            "theta": float(state.heading),
        },
        "diagnostics": diagnostics,
    }
    atomic_write_text(PF_STATE_PATH, json.dumps(payload, indent=2))


def write_esekf_proxy_correction(frame: int, payload: dict) -> None:
    record = {"frame": int(frame), **payload}
    atomic_write_text(ESEKF_PROXY_CORRECTION_PATH, json.dumps(record, indent=2))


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
