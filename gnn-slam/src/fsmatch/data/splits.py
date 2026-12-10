"""Leak-free track-level dataset splits and split diagnostics."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


def split_tracks_by_id(
    track_ids: Iterable[str | int],
    train: float = 0.8,
    val: float = 0.1,
    test: float = 0.1,
    seed: int = 42,
    *,
    train_ratio: float | None = None,
    val_ratio: float | None = None,
    test_ratio: float | None = None,
    ratios: Sequence[float] | None = None,
) -> dict[str, list[str | int]]:
    """Randomly partition whole track IDs into train, val, and test lists."""

    if train_ratio is not None:
        train = train_ratio
    if val_ratio is not None:
        val = val_ratio
    if test_ratio is not None:
        test = test_ratio
    if ratios is not None:
        if len(ratios) != 3:
            raise ValueError("ratios must contain train, val, and test ratios")
        train, val, test = map(float, ratios)

    proportions = np.asarray([train, val, test], dtype=np.float64)
    if np.any(proportions < 0) or not np.isclose(proportions.sum(), 1.0):
        raise ValueError("train, val, and test ratios must be non-negative and sum to 1")

    unique_ids = list(dict.fromkeys(track_ids))
    rng = np.random.default_rng(seed)
    shuffled = np.asarray(unique_ids, dtype=object)
    rng.shuffle(shuffled)
    count = len(shuffled)
    train_count = int(round(count * train))
    val_count = int(round(count * val))
    test_count = count - train_count - val_count
    if count and test_count < 0:
        raise ValueError("Split ratios produce a negative test count")

    result = {
        "train": shuffled[:train_count].tolist(),
        "val": shuffled[train_count : train_count + val_count].tolist(),
        "test": shuffled[train_count + val_count :].tolist(),
    }
    if test_count == 0 and test > 0 and count > 0:
        result["test"] = []
    return result


def _centreline(window: Any) -> np.ndarray:
    if hasattr(window, "centreline"):
        return np.asarray(window.centreline, dtype=np.float64)
    if hasattr(window, "centerline"):
        return np.asarray(window.centerline, dtype=np.float64)
    if isinstance(window, Mapping):
        value = window.get("centreline", window.get("centerline"))
        if value is None:
            raise ValueError("Window mapping must contain 'centreline' or 'centerline'")
        return np.asarray(value, dtype=np.float64)
    if isinstance(window, np.ndarray) or isinstance(window, (list, tuple)):
        return np.asarray(window, dtype=np.float64)
    raise TypeError("Unsupported window type")


def _window_ids(windows: Any) -> list[Any]:
    if isinstance(windows, Mapping):
        ids = windows.keys()
    elif isinstance(windows, Sequence) and not isinstance(windows, (str, bytes)):
        ids = range(len(windows))
    else:
        ids = [0]
        windows = [windows]
    return list(ids)


def segment_overlap_check(
    train_windows: Iterable[Any],
    test_windows: Iterable[Any],
    threshold: float = 0.1,
    *,
    distance_m: float = 1.0,
    overlap_threshold: float | None = None,
) -> list[dict[str, Any]]:
    """Flag train/test window pairs whose centreline overlap exceeds a threshold."""

    if overlap_threshold is not None:
        threshold = overlap_threshold
    if threshold < 0 or threshold > 1:
        raise ValueError("threshold must be in [0, 1]")
    if distance_m < 0:
        raise ValueError("distance_m must be non-negative")

    train_items = list(train_windows)
    test_items = list(test_windows)
    overlaps: list[dict[str, Any]] = []

    for train_index, train_window in enumerate(train_items):
        train_line = _centreline(train_window)
        train_key = (
            train_window.get("segment_id")
            if isinstance(train_window, Mapping) and "segment_id" in train_window
            else train_index
        )
        if train_line.ndim != 2 or train_line.shape[1] != 2 or len(train_line) == 0:
            raise ValueError("Centreline must be an (N, 2) array")

        for test_index, test_window in enumerate(test_items):
            test_line = _centreline(test_window)
            test_key = (
                test_window.get("segment_id")
                if isinstance(test_window, Mapping) and "segment_id" in test_window
                else test_index
            )
            if test_line.ndim != 2 or test_line.shape[1] != 2 or len(test_line) == 0:
                raise ValueError("Centreline must be an (N, 2) array")

            distances = np.linalg.norm(
                train_line[:, None, :] - test_line[None, :, :],
                axis=2,
            )
            train_match = np.mean(np.min(distances, axis=1) <= distance_m)
            test_match = np.mean(np.min(distances, axis=0) <= distance_m)
            overlap = float(min(train_match, test_match))
            if overlap > threshold:
                overlaps.append(
                    {
                        "train_window": train_key,
                        "test_window": test_key,
                        "overlap": overlap,
                    }
                )
    return overlaps


def geometry_signature(
    points: Any,
    num_bins: int = 24,
) -> np.ndarray:
    """Create a translation-resistant, length-normalized centreline signature."""

    line = _centreline(points)
    if line.ndim != 2 or line.shape[1] != 2 or len(line) < 2:
        raise ValueError("Geometry signature requires at least two 2-D points")

    line = line - line[0]
    cumulative = np.concatenate(
        ([0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1)))
    )
    target = np.linspace(0.0, cumulative[-1], num_bins)
    resampled = np.column_stack(
        (
            np.interp(target, cumulative, line[:, 0]),
            np.interp(target, cumulative, line[:, 1]),
        )
    )
    length = float(cumulative[-1])
    if length > 0:
        resampled /= length
    return resampled.reshape(-1)


def near_duplicate_check(
    signatures_or_windows: Iterable[Any] | None = None,
    threshold: float = 0.05,
    *,
    pairs: Iterable[tuple[Any, Any]] | None = None,
    distance_threshold: float | None = None,
) -> list[dict[str, Any]]:
    """Compare geometry signatures and return pairs below a distance threshold."""

    if distance_threshold is not None:
        threshold = distance_threshold
    if threshold < 0:
        raise ValueError("threshold must be non-negative")

    if pairs is None:
        if signatures_or_windows is None:
            return []
        items = list(signatures_or_windows)
        signatures = [
            np.asarray(item, dtype=np.float64)
            if isinstance(item, np.ndarray) and item.ndim == 1
            else geometry_signature(item)
            for item in items
        ]
        pairs = [
            (items[i], items[j])
            for i in range(len(items))
            for j in range(i + 1, len(items))
        ]

    duplicates: list[dict[str, Any]] = []
    if signatures_or_windows is not None:
        items = list(signatures_or_windows)
        prepared = {
            id(item): (
                np.asarray(item, dtype=np.float64)
                if isinstance(item, np.ndarray) and item.ndim == 1
                else geometry_signature(item)
            )
            for item in items
        }
    else:
        prepared = {}

    for left, right in pairs:
        left_signature = prepared.get(id(left))
        right_signature = prepared.get(id(right))
        if left_signature is None:
            left_signature = (
                np.asarray(left, dtype=np.float64)
                if isinstance(left, np.ndarray) and left.ndim == 1
                else geometry_signature(left)
            )
        if right_signature is None:
            right_signature = (
                np.asarray(right, dtype=np.float64)
                if isinstance(right, np.ndarray) and right.ndim == 1
                else geometry_signature(right)
            )
        distance = float(
            np.linalg.norm(left_signature - right_signature)
            / max(len(left_signature), 1)
        )
        if distance <= threshold:
            duplicates.append(
                {
                    "first": left,
                    "second": right,
                    "distance": distance,
                }
            )
    return duplicates


def split_hash(split: Mapping[str, Any]) -> str:
    """Return a deterministic SHA-256 hash of a split mapping."""

    canonical = json.dumps(
        split,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def persist_split(
    path: str | Path,
    split: Mapping[str, Sequence[str | int]],
) -> Path:
    """Persist a track split and its hash as JSON."""

    payload = {
        "train": list(split.get("train", [])),
        "val": list(split.get("val", [])),
        "test": list(split.get("test", [])),
    }
    payload["hash"] = split_hash(payload)
    output = Path(path)
    if output.suffix.lower() != ".json":
        output = output.with_suffix(".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output


save_split = persist_split


def load_split(path: str | Path) -> dict[str, Any]:
    """Load a persisted split and verify its hash."""

    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    stored_hash = payload.pop("hash", None)
    if stored_hash is None:
        raise ValueError("Split JSON has no hash")
    if split_hash(payload) != stored_hash:
        raise ValueError("Split JSON hash mismatch")
    payload["hash"] = stored_hash
    return payload


__all__ = [
    "split_tracks_by_id",
    "segment_overlap_check",
    "near_duplicate_check",
    "geometry_signature",
    "split_hash",
    "persist_split",
    "save_split",
    "load_split",
]