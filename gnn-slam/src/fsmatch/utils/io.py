"""Scene and cache I/O using pickle-free NumPy archives."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np


_METADATA_KEY = "__fsmatch_metadata__"
_PATH_TYPES = (str, Path)


def _to_json_safe(value: Any) -> Any:
    """Recursively convert supported values into JSON-compatible objects."""

    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu().numpy()

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, Mapping):
        return {
            str(key): _to_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_to_json_safe(item) for item in value]

    if isinstance(value, Path):
        return str(value)

    if value is None or isinstance(value, (str, bool, int, float)):
        return value

    raise TypeError(
        f"Unsupported value inside JSON metadata: {type(value).__name__}"
    )

def _to_numpy(value: Any) -> tuple[np.ndarray, str]:
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu().numpy()
        return np.asarray(value), "ndarray"
    if isinstance(value, np.ndarray):
        return value, "ndarray"
    if isinstance(value, np.generic):
        return np.asarray(value.item()), "scalar"
    if isinstance(value, (str, bool, int, float)):
        return np.asarray(value), "scalar"
    if value is None:
        return np.asarray(""), "none"
    if isinstance(value, (list, tuple)):
        safe_value = _to_json_safe(value)
        return np.asarray(
            json.dumps(safe_value, ensure_ascii=False)
        ), "json"
    if isinstance(value, Mapping):
        raise TypeError("Mappings must be flattened before saving")
    raise TypeError(
        f"Unsupported scene value type {type(value).__name__}; "
        "use arrays, scalars, strings, lists, tuples, or mappings"
    )


def _flatten_scene(
    scene: Mapping[str, Any],
    prefix: str = "",
) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    for key, value in scene.items():
        if not isinstance(key, str):
            raise TypeError("Scene keys must be strings")
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, Mapping):
            arrays.update(_flatten_scene(value, full_key))
        else:
            array, _ = _to_numpy(value)
            arrays[full_key] = array
    return arrays


def save_scene(
    scene_or_path: Mapping[str, Any] | str | Path | None = None,
    path_or_scene: Mapping[str, Any] | str | Path | None = None,
    *,
    scene: Mapping[str, Any] | None = None,
    path: str | Path | None = None,
) -> Path:
    """Save a scene mapping to a compressed `.npz` archive.

    Both ``save_scene(path, scene)`` and ``save_scene(scene, path)`` are
    accepted. Values may be NumPy arrays, tensors, mappings, scalars, strings,
    lists, or tuples. Custom objects are rejected.
    """

    if scene is not None or path is not None:
        if scene is None:
            if isinstance(scene_or_path, Mapping):
                scene = scene_or_path
            else:
                raise TypeError("scene must be a mapping")
        if path is None:
            if isinstance(path_or_scene, _PATH_TYPES):
                path = path_or_scene
            elif isinstance(scene_or_path, _PATH_TYPES):
                path = scene_or_path
            else:
                raise TypeError("path must be a string or Path")
    elif isinstance(scene_or_path, Mapping) and not isinstance(path_or_scene, Mapping):
        scene = scene_or_path
        path = path_or_scene
    elif isinstance(path_or_scene, Mapping) and isinstance(scene_or_path, _PATH_TYPES):
        path = scene_or_path
        scene = path_or_scene
    else:
        raise TypeError("save_scene expects (path, scene) or (scene, path)")

    if not isinstance(scene, Mapping):
        raise TypeError("scene must be a mapping")
    if path is None:
        raise TypeError("path must be provided")
    path = Path(path)
    if path.suffix.lower() != ".npz":
        path = path.with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)

    metadata: dict[str, str] = {}
    archive: dict[str, np.ndarray] = {}
    for key, value in _flatten_items(scene):
        array, type_name = _to_numpy(value)
        archive[key] = array
        metadata[key] = type_name
    archive[_METADATA_KEY] = np.asarray(
        json.dumps(metadata, ensure_ascii=False, sort_keys=True)
    )
    np.savez_compressed(path, **archive)
    return path


def _flatten_items(
    scene: Mapping[str, Any],
    prefix: str = "",
) -> list[tuple[str, Any]]:
    items: list[tuple[str, Any]] = []
    for key, value in scene.items():
        if not isinstance(key, str):
            raise TypeError("Scene keys must be strings")
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, Mapping):
            items.extend(_flatten_items(value, full_key))
        else:
            items.append((full_key, value))
    return items


def load_scene(path: str | Path) -> dict[str, Any]:
    """Load a scene archive written by :func:`save_scene`."""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as archive:
        if _METADATA_KEY not in archive:
            return {key: archive[key].copy() for key in archive.files}

        metadata = json.loads(str(archive[_METADATA_KEY].item()))
        scene: dict[str, Any] = {}
        for key in archive.files:
            if key == _METADATA_KEY:
                continue
            type_name = metadata.get(key)
            value = archive[key]
            if type_name == "none":
                converted: Any = None
            elif type_name == "scalar":
                converted = value.item()
            elif type_name == "json":
                converted = json.loads(str(value.item()))
            else:
                converted = value.copy()
            parts = key.split(".")
            cursor = scene
            for part in parts[:-1]:
                cursor = cursor.setdefault(part, {})
            cursor[parts[-1]] = converted
        return scene


def cache_path(cfg_hash: str, scene_id: str | int) -> Path:
    """Return the canonical cache path for a configuration and scene."""

    if not cfg_hash or not str(cfg_hash).strip():
        raise ValueError("cfg_hash must be non-empty")
    if isinstance(scene_id, bool) or scene_id is None:
        raise ValueError("scene_id must be a string or integer")
    return Path("data") / "cache" / str(cfg_hash) / f"{scene_id}.npz"


__all__ = ["save_scene", "load_scene", "cache_path"]