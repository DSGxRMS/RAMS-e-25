"""Config-driven training and evaluation for model ablation arms."""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from fsmatch.config import load_config
from fsmatch.evaluation.metrics import bootstrap_confidence_interval
from fsmatch.models.ablation_variants import build_model


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except (ImportError, OSError, RuntimeError, SyntaxError):
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_trainer(model: Any, loaders: Any, cfg: Any) -> Any:
    from fsmatch.training.trainer import Trainer

    return Trainer(model, loaders, cfg)


def _load_arms(
    config_dir: str | Path,
    base_config_paths: Sequence[str | Path],
) -> list[tuple[str, Any]]:
    root = Path(config_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Ablation config directory not found: {root}")
    paths = sorted(root.glob("*.yaml")) + sorted(root.glob("*.yml"))
    if not paths:
        raise FileNotFoundError(f"No ablation YAML files found in {root}")

    arms = []
    names: set[str] = set()
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            document = yaml.safe_load(handle) or {}
        if not isinstance(document, Mapping):
            raise ValueError(f"Ablation config must contain a YAML mapping: {path}")
        name = path.stem
        if name in names:
            raise ValueError(f"Duplicate ablation arm name: {name}")
        names.add(name)
        arms.append((name, load_config([*base_config_paths, path])))
    return arms


def run_ablations(
    *,
    config_dir: str | Path = "configs/ablations",
    seeds: Sequence[int],
    scene_factory: Callable[[int], Iterable[Any]],
    loaders_factory: Callable[[Any, int, Sequence[Any]], Any],
    base_config_paths: Sequence[str | Path] = (),
    model_factory: Callable[[Any], Any] = build_model,
    evaluator: Callable[[Any, Any, Sequence[Any]], Mapping[str, float]] | None = None,
    trainer_factory: Callable[[Any, Any, Any], Any] = _build_trainer,
    n_bootstrap: int = 2000,
) -> dict[str, Any]:
    """Train each configured arm on identical per-seed scenes and aggregate metrics.

    ``scene_factory`` is called once per seed; its exact returned scenes are passed
    to every arm's ``loaders_factory`` and ``evaluator`` for that seed.
    """

    if not seeds:
        raise ValueError("At least one seed is required")
    if len(set(int(seed) for seed in seeds)) != len(seeds):
        raise ValueError("seeds must be unique")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")

    arms = _load_arms(config_dir, base_config_paths)
    per_arm: dict[str, list[dict[str, Any]]] = {
        name: [] for name, _ in arms
    }

    for seed_value in seeds:
        seed = int(seed_value)
        scenes = tuple(scene_factory(seed))
        if not scenes:
            raise ValueError(f"scene_factory returned no scenes for seed {seed}")

        for name, cfg in arms:
            _seed_everything(seed)
            model = model_factory(cfg)
            loaders = loaders_factory(cfg, seed, scenes)
            trainer = trainer_factory(model, loaders, cfg)
            history = trainer.fit()
            if evaluator is None:
                metrics = trainer.validate()
            else:
                metrics = evaluator(trainer.model, cfg, scenes)
            if not isinstance(metrics, Mapping):
                raise TypeError("evaluator must return a metric mapping")
            numeric_metrics = {
                str(key): float(value)
                for key, value in metrics.items()
            }
            if not all(np.isfinite(value) for value in numeric_metrics.values()):
                raise ValueError(f"Arm {name!r} produced a non-finite metric")
            per_arm[name].append({
                "seed": seed,
                "scene_count": len(scenes),
                "metrics": numeric_metrics,
                "best_spearman": float(trainer.best_spearman),
                "history": history,
            })

    summaries = []
    for name, _ in arms:
        runs = per_arm[name]
        metric_names = sorted({
            metric
            for run in runs
            for metric in run["metrics"]
        })
        metrics: dict[str, dict[str, Any]] = {}
        for metric in metric_names:
            metric_runs = [run for run in runs if metric in run["metrics"]]
            if len(metric_runs) != len(runs):
                raise ValueError(
                    f"Arm {name!r} did not produce metric {metric!r} for every seed"
                )
            values = np.asarray([run["metrics"][metric] for run in metric_runs], dtype=np.float64)
            interval = bootstrap_confidence_interval(
                values,
                n_bootstrap=n_bootstrap,
                seed=42,
            )
            metrics[metric] = {
                "mean": float(np.mean(values)),
                "ci": [float(interval[0]), float(interval[1])],
                "ci_resampling": "seeds",
                "n_seeds": int(len(values)),
            }
        summaries.append({
            "name": name,
            "per_seed": runs,
            "metrics": metrics,
        })

    return {
        "seeds": [int(seed) for seed in seeds],
        "arms": summaries,
    }


__all__ = ["run_ablations"]