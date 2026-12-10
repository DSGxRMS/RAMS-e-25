"""Automated checks for metadata, permutation, split, and import leakage."""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest


def _result(passed: bool, **details: Any) -> dict[str, Any]:
    return {
        "status": "pass" if passed else "fail",
        "passed": bool(passed),
        **details,
    }


def _sample_value(sample: Any, name: str, default: Any = None) -> Any:
    if isinstance(sample, Mapping):
        return sample.get(name, default)
    return getattr(sample, name, default)


def _perturb_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _perturb_value(item)
            for key, item in value.items()
        }
    if isinstance(value, np.ndarray):
        if np.issubdtype(value.dtype, np.number):
            return value + 100003.0
        return np.full(value.shape, "perturbed", dtype="<U9")
    if isinstance(value, (bool, np.bool_)):
        return not bool(value)
    if isinstance(value, (int, float, np.number)):
        return value + 100003
    if isinstance(value, str):
        return f"perturbed:{value}"
    if isinstance(value, list):
        return [_perturb_value(item) for item in value] or ["perturbed"]
    if isinstance(value, tuple):
        return tuple(_perturb_value(item) for item in value) or ("perturbed",)
    if value is None:
        return "perturbed"
    return f"perturbed:{type(value).__name__}"


def _perturb_meta(sample: Any) -> Any:
    mutated = copy.deepcopy(sample)
    if isinstance(mutated, Mapping):
        result = dict(mutated)
        if "meta" not in result:
            raise ValueError("sample must contain a meta field")
        metadata = result.get("meta", {})
        result["meta"] = _perturb_value(metadata)
        return result
    if not hasattr(mutated, "meta"):
        raise ValueError("sample must expose a meta field")
    mutated.meta = _perturb_value(mutated.meta)
    return mutated


def _same_inputs(left: Any, right: Any) -> bool:
    if hasattr(left, "detach"):
        left = left.detach().cpu().numpy()
    if hasattr(right, "detach"):
        right = right.detach().cpu().numpy()
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(
            _same_inputs(left[key], right[key])
            for key in left
        )
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return (
            len(left) == len(right)
            and all(_same_inputs(a, b) for a, b in zip(left, right))
        )
    try:
        left_array = np.asarray(left)
        right_array = np.asarray(right)
        if np.issubdtype(left_array.dtype, np.number) and np.issubdtype(
            right_array.dtype,
            np.number,
        ):
            return bool(np.array_equal(left_array, right_array, equal_nan=True))
        return bool(np.array_equal(left_array, right_array))
    except (TypeError, ValueError):
        try:
            return bool(left == right)
        except (TypeError, ValueError):
            return False


def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _feature_inputs_from_graph(graph: Any, cfg: Any = None) -> dict[str, np.ndarray]:
    from fsmatch.features.edge_features import compute_edge_features
    from fsmatch.features.node_features import compute_node_features

    positions = getattr(graph, "positions", getattr(graph, "pos", None))
    node_values = getattr(graph, "x", None)
    edge_values = getattr(graph, "edge_attr", None)
    if positions is not None and node_values is not None:
        return {
            "x": _as_numpy(node_values),
            "edge_index": _as_numpy(graph.edge_index),
            "edge_attr": (
                np.empty((0, 0), dtype=np.float64)
                if edge_values is None
                else _as_numpy(edge_values)
            ),
            "pos": _as_numpy(positions),
        }

    node_values, node_mask, node_names = compute_node_features(graph, cfg)
    edge_values, edge_mask, edge_names = compute_edge_features(graph, cfg)
    return {
        "x": node_values,
        "node_mask": node_mask,
        "node_feature_names": np.asarray(node_names),
        "edge_index": np.asarray(graph.edge_index),
        "edge_attr": edge_values,
        "edge_mask": edge_mask,
        "edge_feature_names": np.asarray(edge_names),
        "pos": np.asarray(graph.positions),
    }


def _default_model_inputs(sample: Any, cfg: Any = None) -> Any:
    reference = _sample_value(sample, "reference")
    hypotheses = _sample_value(sample, "hypotheses")
    if reference is None or hypotheses is None:
        raise ValueError("sample must contain reference and hypotheses")

    if hasattr(reference, "positions") and not hasattr(reference, "xy"):
        return {
            "reference": _feature_inputs_from_graph(reference, cfg),
            "hypotheses": [
                _feature_inputs_from_graph(graph, cfg)
                for graph in hypotheses
            ],
        }

    from fsmatch.graph.builder import ConstellationBuilder
    from fsmatch.sampling.shared_field import SharedField

    domain = (-10.0, 10.0, -10.0, 10.0)
    base_rate = 0.02
    if isinstance(cfg, Mapping):
        sampling_cfg = cfg.get("sampling", {})
        if isinstance(sampling_cfg, Mapping):
            domain = sampling_cfg.get("domain", cfg.get("domain", domain))
            base_rate = sampling_cfg.get(
                "base_rate",
                sampling_cfg.get("lambda_max", base_rate),
            )
    elif cfg is not None:
        sampling_cfg = getattr(cfg, "sampling", None)
        domain = getattr(sampling_cfg, "domain", getattr(cfg, "domain", domain))
        base_rate = getattr(
            sampling_cfg,
            "base_rate",
            getattr(sampling_cfg, "lambda_max", base_rate),
        )

    field = SharedField.create(
        domain=domain,
        base_rate=float(base_rate),
        rng=np.random.default_rng(1907),
    )
    builder = ConstellationBuilder(cfg, field)
    return {
        "reference": _feature_inputs_from_graph(builder.build(reference), cfg),
        "hypotheses": [
            _feature_inputs_from_graph(builder.build(frame), cfg)
            for frame in hypotheses
        ],
    }


def audit_meta_independence(
    sample: Any,
    *,
    feature_builder: Callable[[Any], Any] | None = None,
    cfg: Any = None,
) -> dict[str, Any]:
    """Perturb sample metadata and compare the resulting model inputs."""

    builder = feature_builder or (
        lambda value: _default_model_inputs(value, cfg)
    )
    original_inputs = builder(sample)
    perturbed_inputs = builder(_perturb_meta(sample))
    identical = _same_inputs(original_inputs, perturbed_inputs)
    return _result(
        identical,
        description="model inputs are unchanged after metadata perturbation",
        identical_inputs=identical,
    )


def audit_permutation_chance(
    permutation_model: Callable[[np.ndarray], Any],
    *,
    permutation_inputs: Any = None,
    labels: Any = None,
    n_scenes: int = 2000,
    n_hypotheses: int = 5,
    seed: int = 42,
    alpha: float = 0.01,
) -> dict[str, Any]:
    """Check that a permutation-only predictor is not above random chance.

    Explicit ``permutation_inputs`` and ``labels`` test supplied observations.
    If omitted, the function builds independent synthetic labels as a sanity
    check for the predictor's chance-level behavior.
    """

    if n_scenes < 1 or n_hypotheses < 2:
        raise ValueError("n_scenes must be positive and n_hypotheses at least 2")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if permutation_inputs is None:
        if labels is not None:
            raise ValueError("labels require explicit permutation_inputs")
        rng = np.random.default_rng(seed)
        permutations = np.vstack(
            [rng.permutation(n_hypotheses) for _ in range(n_scenes)]
        )
        target_labels = rng.integers(0, n_hypotheses, size=n_scenes)
    else:
        permutations = np.asarray(permutation_inputs)
        if (
            permutations.ndim != 2
            or permutations.shape[1] != n_hypotheses
        ):
            raise ValueError(
                "permutation_inputs must have shape (scenes, n_hypotheses)"
            )
        n_scenes = len(permutations)
        if n_scenes == 0:
            raise ValueError("permutation_inputs must contain at least one scene")
        expected_permutation = np.arange(n_hypotheses)
        if any(
            not np.array_equal(np.sort(row), expected_permutation)
            for row in permutations
        ):
            raise ValueError("each permutation_inputs row must be a valid permutation")
        if labels is None:
            raise ValueError("labels are required with explicit permutation_inputs")
        target_labels = np.asarray(labels)
        if target_labels.shape != (n_scenes,):
            raise ValueError("labels must contain one index per scene")
        if not np.all(np.isfinite(target_labels)):
            raise ValueError("labels must be finite")
        if not np.array_equal(target_labels, target_labels.astype(np.int64)):
            raise ValueError("labels must contain integer hypothesis indices")
        target_labels = target_labels.astype(np.int64)
        if np.any(target_labels < 0) or np.any(target_labels >= n_hypotheses):
            raise ValueError("labels contain an invalid hypothesis index")

    output = permutation_model(permutations.copy())
    if hasattr(output, "detach"):
        output = output.detach().cpu().numpy()
    try:
        predictions = np.asarray(output, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("permutation_model output must be numeric") from error
    if predictions.ndim == 2:
        if predictions.shape != (n_scenes, n_hypotheses):
            raise ValueError(
                "permutation_model scores must have shape (n_scenes, n_hypotheses)"
            )
        predictions = np.argmax(predictions, axis=1)
    else:
        predictions = predictions.reshape(-1)
    if predictions.shape != (n_scenes,):
        raise ValueError(
            "permutation_model must return one class or score row per scene"
        )
    if not np.all(np.isfinite(predictions)):
        raise ValueError("permutation_model output must be finite")
    if not np.array_equal(predictions, predictions.astype(np.int64)):
        raise ValueError("permutation_model class predictions must be integers")
    predictions = predictions.astype(np.int64)
    if np.any(predictions < 0) or np.any(predictions >= n_hypotheses):
        raise ValueError("permutation_model predicted an invalid hypothesis index")

    correct = int(np.count_nonzero(predictions == target_labels))
    accuracy = correct / n_scenes
    chance = 1.0 / n_hypotheses
    p_value = float(
        binomtest(
            correct,
            n_scenes,
            p=chance,
            alternative="greater",
        ).pvalue
    )
    return _result(
        p_value >= alpha,
        accuracy=float(accuracy),
        chance=float(chance),
        correct=correct,
        n_scenes=int(n_scenes),
        p_value=p_value,
        alpha=float(alpha),
    )


def audit_position_label_uniformity(
    positions_or_permutations: Any,
    labels: Any = None,
    *,
    n_labels: int | None = None,
    alpha: float = 0.01,
) -> dict[str, Any]:
    """Chi-square goodness-of-fit check for uniform position/label frequencies.

    Pass one permutation row per scene (each element is the source label at
    that shuffled position), or explicit equally-shaped position/label arrays.
    """

    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    values = np.asarray(positions_or_permutations)
    if labels is None:
        if values.ndim != 2 or values.shape[1] < 2:
            raise ValueError("permutations must have shape (scenes, hypotheses>=2)")
        position_values = np.broadcast_to(
            np.arange(values.shape[1]),
            values.shape,
        ).reshape(-1)
        label_values = values.reshape(-1)
        if any(
            len(np.unique(row)) != values.shape[1]
            for row in values
        ):
            raise ValueError("each row must be a permutation without duplicates")
    else:
        position_values = values.reshape(-1)
        label_array = np.asarray(labels)
        if label_array.shape != values.shape:
            raise ValueError("positions and labels must have matching shapes")
        label_values = label_array.reshape(-1)
    if len(position_values) == 0:
        raise ValueError("position/label inputs must not be empty")

    positions = np.unique(position_values)
    label_classes = np.unique(label_values)
    if n_labels is not None:
        if n_labels < 2:
            raise ValueError("n_labels must be at least 2")
        label_classes = np.arange(n_labels)
    if len(positions) < 2 or len(label_classes) < 2:
        raise ValueError("at least two positions and two labels are required")

    table = np.zeros((len(positions), len(label_classes)), dtype=np.int64)
    position_index = {value: index for index, value in enumerate(positions)}
    label_index = {value: index for index, value in enumerate(label_classes)}
    try:
        for position, label in zip(position_values, label_values):
            table[position_index[position], label_index[label]] += 1
    except KeyError as error:
        raise ValueError("labels are outside the configured label range") from error

    expected_count = float(table.sum()) / table.size
    expected = np.full(table.shape, expected_count, dtype=np.float64)
    if expected_count <= 0:
        raise ValueError("position/label table must have observations")
    statistic = float(np.sum(np.square(table - expected) / expected))
    degrees_freedom = int(table.size - 1)
    from scipy.stats import chi2

    p_value = float(chi2.sf(statistic, degrees_freedom))
    return _result(
        float(p_value) >= alpha,
        chi_square=float(statistic),
        p_value=float(p_value),
        degrees_freedom=int(degrees_freedom),
        expected_count=expected_count,
        alpha=float(alpha),
        positions=positions.tolist(),
        labels=label_classes.tolist(),
        contingency=table.tolist(),
        expected=expected.tolist(),
    )


def audit_split_overlap(
    split: Mapping[str, Sequence[Any]],
    *,
    windows: Mapping[str, Sequence[Any]] | None = None,
    threshold: float = 0.1,
    distance_m: float = 1.0,
) -> dict[str, Any]:
    """Check track-ID disjointness and optional geometric segment overlap."""

    split_names = ("train", "val", "test")
    groups = {
        name: list(split.get(name, []))
        for name in split_names
    }
    duplicate_ids: list[dict[str, Any]] = []
    seen: dict[Any, str] = {}
    for name, ids in groups.items():
        within_split_seen: set[Any] = set()
        within_split_duplicates: list[Any] = []
        for track_id in ids:
            if track_id in within_split_seen and track_id not in within_split_duplicates:
                within_split_duplicates.append(track_id)
            within_split_seen.add(track_id)
        if within_split_duplicates:
            duplicate_ids.append(
                {"split": name, "track_ids": within_split_duplicates}
            )
        for track_id in ids:
            if track_id in seen:
                duplicate_ids.append(
                    {
                        "track_id": track_id,
                        "first_split": seen[track_id],
                        "second_split": name,
                    }
                )
            else:
                seen[track_id] = name

    geometric_overlaps: list[dict[str, Any]] = []
    if windows is not None:
        from fsmatch.data.splits import segment_overlap_check

        for first, second in (
            ("train", "val"),
            ("train", "test"),
            ("val", "test"),
        ):
            left = list(windows.get(first, []))
            right = list(windows.get(second, []))
            for overlap in segment_overlap_check(
                left,
                right,
                threshold=threshold,
                distance_m=distance_m,
            ):
                geometric_overlaps.append(
                    {
                        "first_split": first,
                        "second_split": second,
                        **overlap,
                    }
                )

    return _result(
        not duplicate_ids and not geometric_overlaps,
        track_id_overlaps=duplicate_ids,
        geometric_overlaps=geometric_overlaps,
        track_counts={name: len(ids) for name, ids in groups.items()},
    )


def _source_module(path: Path, package_root: Path) -> str:
    relative = path.relative_to(package_root).with_suffix("")
    parts = list(relative.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(("fsmatch", *parts))


def _resolve_imports(
    path: Path,
    module: str,
    modules: set[str],
) -> set[str]:
    source = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    imports: set[str] = set()

    for node in ast.walk(source):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                for candidate in modules:
                    if name == candidate or name.startswith(candidate + "."):
                        imports.add(candidate)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                relative_name = "." * node.level + base
                try:
                    base = importlib.util.resolve_name(relative_name, package)
                except (ImportError, ValueError):
                    continue
            if base:
                for candidate in modules:
                    if base == candidate or base.startswith(candidate + "."):
                        imports.add(candidate)
            for alias in node.names:
                if alias.name == "*":
                    continue
                child = f"{base}.{alias.name}" if base else alias.name
                if child in modules:
                    imports.add(child)
    return imports



def audit_pose_error_import_paths(
    package_root: str | Path | None = None,
) -> dict[str, Any]:
    """Find direct or transitive imports from features/models to pose_error."""

    if package_root is None:
        package_root = Path(__file__).resolve().parents[1]

    root = Path(package_root).resolve()

    module_files = {
        _source_module(path, root): path
        for path in root.rglob("*.py")
    }

    modules = set(module_files)

    graph: dict[str, set[str]] = {
        module: _resolve_imports(path, module, modules)
        for module, path in module_files.items()
    }

    target = "fsmatch.data.pose_error"

    if target not in modules:
        raise FileNotFoundError(
            f"Could not locate {target} under {root}"
        )

    paths: list[list[str]] = []

    starts = sorted(
        module
        for module in modules
        if (
            module == "fsmatch.features"
            or module.startswith("fsmatch.features.")
            or module == "fsmatch.models"
            or module.startswith("fsmatch.models.")
        )
    )

    for start in starts:
        queue: deque[tuple[str, list[str]]] = deque(
            [(start, [start])]
        )
        visited = {start}

        while queue:
            current, chain = queue.popleft()

            if current == target:
                paths.append(chain)
                break

            for dependency in sorted(graph.get(current, ())):
                if dependency not in visited:
                    visited.add(dependency)
                    queue.append(
                        (dependency, [*chain, dependency])
                    )

    return _result(
        not paths,
        import_paths=paths,
        inspected_modules=len(modules),
        target=target,
        diagnostic=(
            "No pose_error import paths detected."
            if not paths
            else "Pose-error dependency paths detected: "
            + "; ".join(
                " -> ".join(path) for path in paths
            )
        ),
    )



def _format_detail(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def write_audit_report(
    results: Mapping[str, Any],
    path: str | Path | None = None,
) -> Path:
    """Write audit outcomes as a Markdown report."""

    if path is None:
        path = Path(__file__).resolve().parents[3] / "docs" / "04_leakage_audit.md"
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Leakage audit",
        "",
        f"Audit generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "| Check | Status | Details |",
        "| --- | --- | --- |",
    ]
    for name, result in results.items():
        if not isinstance(result, Mapping):
            continue
        status = str(result.get("status", "unknown"))
        detail = {
            key: value
            for key, value in result.items()
            if key not in {"status", "passed"}
        }
        rendered_detail = _format_detail(detail).replace("|", "\\|")
        lines.append(
            f"| {name} | {status} | `{rendered_detail}` |"
        )
    lines.append("")
    output.write_text("\n".join(lines), encoding="utf-8")
    return output


def run_leakage_audit(
    *,
    sample: Any = None,
    feature_builder: Callable[[Any], Any] | None = None,
    cfg: Any = None,
    permutation_model: Callable[[np.ndarray], Any] | None = None,
    permutations: Any = None,
    split: Mapping[str, Sequence[Any]] | None = None,
    windows: Mapping[str, Sequence[Any]] | None = None,
    audit_context: str | None = None,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run available checks and write their outcomes to the audit report."""

    results: dict[str, Any] = {}
    if sample is None:
        results["meta_independence"] = {
            "status": "skipped",
            "passed": None,
            "reason": "provide a sample to compare model inputs after metadata perturbation",
        }
    else:
        results["meta_independence"] = audit_meta_independence(
            sample,
            feature_builder=feature_builder,
            cfg=cfg,
        )

    if permutation_model is None:
        results["permutation_chance"] = {
            "status": "skipped",
            "passed": None,
            "reason": "provide a predictor that receives only permutation-derived inputs",
        }
    else:
        results["permutation_chance"] = audit_permutation_chance(
            permutation_model
        )

    if permutations is None:
        results["position_label_uniformity"] = {
            "status": "skipped",
            "passed": None,
            "reason": "provide hypothesis permutations from the validation data",
        }
    else:
        results["position_label_uniformity"] = audit_position_label_uniformity(
            permutations
        )

    if split is None:
        results["split_overlap"] = {
            "status": "skipped",
            "passed": None,
            "reason": "provide train/val/test track IDs",
        }
    else:
        results["split_overlap"] = audit_split_overlap(
            split,
            windows=windows,
        )

    results["pose_error_import_paths"] = audit_pose_error_import_paths()
    results["complete"] = all(
        result.get("status") != "skipped"
        for name, result in results.items()
    )
    results["passed"] = all(
        result.get("passed") is not False
        for name, result in results.items()
        if isinstance(result, Mapping)
    )
    results["summary"] = {
        "status": "pass" if results["passed"] else "fail",
        "passed": results["passed"],
        "complete": results["complete"],
    }
    if audit_context is not None:
        results["context"] = {
            "status": "info",
            "passed": True,
            "description": str(audit_context),
        }
    output_path = write_audit_report(results, report_path)
    results["report_path"] = str(output_path)
    return results


__all__ = [
    "audit_meta_independence",
    "audit_permutation_chance",
    "audit_position_label_uniformity",
    "audit_split_overlap",
    "audit_pose_error_import_paths",
    "write_audit_report",
    "run_leakage_audit",
]