"""Checkpoint persistence and integrity verification."""

from __future__ import annotations

import json
import subprocess
import hashlib
from dataclasses import asdict, is_dataclass
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

try:
    import torch
except (ImportError, OSError, RuntimeError, SyntaxError):
    torch = None  # type: ignore[assignment]

from fsmatch.config import config_hash
from fsmatch.data.splits import split_hash


def _config_hash(cfg: Any) -> str:
    if isinstance(cfg, Mapping):
        canonical = dict(cfg)
    elif is_dataclass(cfg):
        canonical = asdict(cfg)
    elif hasattr(cfg, "__dict__"):
        canonical = dict(vars(cfg))
    else:
        canonical = cfg
    encoded = json.dumps(
        canonical,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def git_sha() -> str:
    """Return the current repository commit SHA, or 'unknown' outside Git."""

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        sha = result.stdout.strip()
        return sha or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _normalise_feature_list(feature_list: Sequence[str] | None) -> list[str] | None:
    if feature_list is None:
        return None
    return [str(feature) for feature in feature_list]


def _scaler_feature_list(scaler: Any) -> list[str] | None:
    if scaler is None:
        return None
    for name in ("feature_names_in_", "feature_names"):
        value = getattr(scaler, name, None)
        if value is not None:
            return [str(feature) for feature in value]
    if isinstance(scaler, Mapping):
        value = scaler.get("feature_names_in_", scaler.get("feature_names"))
        if value is not None:
            return [str(feature) for feature in value]
    return None


def _model_payload(model: Any) -> Any:
    if hasattr(model, "state_dict"):
        return model.state_dict()
    return model


def save_checkpoint(
    path: str | Path,
    *,
    model: Any,
    optimiser: Any = None,
    optimizer: Any = None,
    cfg: Any,
    cfg_hash: str | None = None,
    split_hash_value: Any = None,
    split: Mapping[str, Any] | None = None,
    feature_list: Sequence[str] | None = None,
    scaler: Any = None,
    git_sha_value: str | None = None,
    seed: int = 42,
) -> Path:
    """Save a complete, reproducible training checkpoint."""

    if torch is None:
        raise ImportError("PyTorch is required to save checkpoints")
    if optimiser is None:
        optimiser = optimizer

    if cfg_hash is None:
        cfg_hash = _config_hash(cfg)
    if not isinstance(cfg_hash, str) or not cfg_hash.strip():
        raise ValueError("cfg_hash must be a non-empty string")

    if split_hash_value is None:
        if split is not None:
            split_hash_value = split_hash(split)
        else:
            raise ValueError("split_hash or split is required")
    split_hash_value = str(split_hash_value)
    if not split_hash_value.strip():
        raise ValueError("split_hash must be non-empty")

    normalised_features = _normalise_feature_list(feature_list)
    scaler_features = _scaler_feature_list(scaler)
    if normalised_features is not None and scaler_features is not None:
        if normalised_features != scaler_features:
            raise ValueError("feature_list and scaler feature names do not match")

    output = Path(path)
    if output.suffix.lower() != ".pt" and output.suffix.lower() != ".pth":
        output = output.with_suffix(".pt")
    output.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "model": _model_payload(model),
        "optimiser": optimiser.state_dict() if hasattr(optimiser, "state_dict") else optimiser,
        "cfg": cfg,
        "cfg_hash": cfg_hash,
        "split_hash": split_hash_value,
        "feature_list": normalised_features if normalised_features is not None else scaler_features,
        "scaler": scaler,
        "git_sha": git_sha_value if git_sha_value is not None else git_sha(),
        "seed": int(seed),
    }
    torch.save(payload, output)
    return output


save_checkpoint = save_checkpoint


def load_checkpoint(
    path: str | Path,
    *,
    model: Any | None = None,
    optimiser: Any = None,
    optimizer: Any = None,
    cfg: Any = None,
    expected_cfg_hash: str | None = None,
    split_hash_value: str | None = None,
    feature_list: Sequence[str] | None = None,
    scaler: Any = None,
    map_location: Any = None,
) -> dict[str, Any]:
    """Load a checkpoint and verify config, split, feature, and scaler metadata."""

    if torch is None:
        raise ImportError("PyTorch is required to load checkpoints")
    input_path = Path(path)
    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    try:
        payload = torch.load(input_path, map_location=map_location, weights_only=False)
    except TypeError:
        payload = torch.load(input_path, map_location=map_location)
    if not isinstance(payload, Mapping):
        raise ValueError("Checkpoint payload must be a mapping")

    required = {
        "model",
        "optimiser",
        "cfg",
        "cfg_hash",
        "split_hash",
        "feature_list",
        "scaler",
        "git_sha",
        "seed",
    }
    missing = sorted(required - set(payload.keys()))
    if missing:
        raise ValueError(f"Checkpoint is missing required fields: {', '.join(missing)}")

    cfg_hash_value = str(payload["cfg_hash"]).strip()
    if not cfg_hash_value:
        raise ValueError("Checkpoint cfg_hash must be non-empty")
    if cfg is not None:
        actual_cfg_hash = _config_hash(cfg)
        if actual_cfg_hash != cfg_hash_value:
            raise ValueError("Config hash mismatch")
    if expected_cfg_hash is not None:
        if str(expected_cfg_hash) != cfg_hash_value:
            raise ValueError("Expected config hash mismatch")

    checkpoint_features = payload["feature_list"]
    if checkpoint_features is not None:
        checkpoint_features = [str(feature) for feature in checkpoint_features]
    normalised_features = _normalise_feature_list(feature_list)
    if normalised_features is not None and normalised_features != checkpoint_features:
        raise ValueError("Feature list mismatch")

    if scaler is not None:
        scaler_features = _scaler_feature_list(scaler)
        if scaler_features is not None and scaler_features != checkpoint_features:
            raise ValueError("Scaler feature names do not match checkpoint feature list")
    checkpoint_scaler_features = _scaler_feature_list(payload["scaler"])
    if checkpoint_features is not None and checkpoint_scaler_features is not None:
        if checkpoint_features != checkpoint_scaler_features:
            raise ValueError("Checkpoint scaler and feature list do not match")

    if split_hash_value is not None:
        if str(split_hash_value) != str(payload["split_hash"]):
            raise ValueError("Split hash mismatch")

    if model is not None:
        model_payload = payload["model"]
        if not hasattr(model, "load_state_dict"):
            raise TypeError("model must expose load_state_dict")
        model.load_state_dict(model_payload)

    if optimiser is None:
        optimiser = optimizer
    optimiser_payload = payload["optimiser"]
    if optimiser is not None and hasattr(optimiser, "load_state_dict"):
        optimiser.load_state_dict(optimiser_payload)

    return dict(payload)


load_checkpoint = load_checkpoint


__all__ = [
    "save_checkpoint",
    "load_checkpoint",
    "git_sha",
]