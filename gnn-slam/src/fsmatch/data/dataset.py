"""Lazy scene graph dataset and scene batching helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

try:
    import torch
except (ImportError, OSError, RuntimeError, SyntaxError):
    torch = None  # type: ignore[assignment]

try:
    from torch.utils.data import Dataset as TorchDataset
except (ImportError, OSError, RuntimeError, SyntaxError):
    class TorchDataset:
        pass

try:
    from torch_geometric.data import Batch as PyGBatch
except (ImportError, OSError, RuntimeError, SyntaxError):
    PyGBatch = None

from fsmatch.data.perception import Frame
from fsmatch.data.scene_sample import SceneSample
from fsmatch.utils.io import load_scene, save_scene


@dataclass
class Graph:
    """Minimal graph representation used when PyG is unavailable."""

    x: np.ndarray
    edge_index: np.ndarray
    edge_attr: np.ndarray | None = None
    pos: np.ndarray | None = None
    ids: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x)
        self.edge_index = np.asarray(self.edge_index, dtype=np.int64)
        if self.edge_attr is not None:
            self.edge_attr = np.asarray(self.edge_attr)
        if self.pos is not None:
            self.pos = np.asarray(self.pos)
        if self.ids is not None:
            self.ids = np.asarray(self.ids)


@dataclass
class SceneGraphs:
    reference: Any
    hypotheses: list[Any]
    meta: dict[str, Any]


def _frame_to_graph(
    frame: Frame,
    k: int = 8,
    shared_field: np.ndarray | None = None,
) -> Graph:
    xy = np.asarray(frame.xy, dtype=np.float64)
    cone_type = np.asarray(frame.cone_type, dtype=np.int64)

    one_hot = np.eye(4, dtype=np.float64)[np.clip(cone_type, 0, 3)]
    x_parts = [xy, one_hot]
    if shared_field is not None:
        shared_field = np.asarray(shared_field, dtype=np.float64)
        if len(shared_field) != len(xy):
            shared_field = np.broadcast_to(shared_field[:1], (len(xy), 2)).copy()
        x_parts.append(shared_field)
    x = np.concatenate(x_parts, axis=1) if len(xy) else np.empty((0, 6))

    count = len(xy)
    edge_sources: list[int] = []
    edge_targets: list[int] = []
    edge_attributes: list[np.ndarray] = []
    for source in range(count):
        if count > 1:
            distances = np.linalg.norm(xy - xy[source], axis=1)
            neighbours = np.argsort(distances)
            neighbours = neighbours[neighbours != source][:k]
        else:
            neighbours = np.empty((0,), dtype=np.int64)
        for target in neighbours:
            edge_sources.append(source)
            edge_targets.append(int(target))
            edge_attributes.append(xy[int(target)] - xy[source])

    edge_index = np.asarray([edge_sources, edge_targets], dtype=np.int64).reshape(2, -1)
    edge_attr = (
        np.asarray(edge_attributes, dtype=np.float64)
        if edge_attributes
        else np.empty((0, 2), dtype=np.float64)
    )
    return Graph(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        pos=xy,
        ids=np.asarray(frame.ids, dtype=np.int64),
    )


class SceneDataset(TorchDataset):
    """Lazy dataset that builds or loads one graph scene at a time."""

    def __init__(
        self,
        samples: Iterable[SceneSample] | Mapping[str, Any] | Sequence[Mapping[str, Any]],
        cfg: Any = None,
        cache_dir: str | Path | None = None,
        reuse_shared_fields: bool = True,
        sampling_seed: int = 42,
        *,
        scenes: Iterable[SceneSample] | None = None,
        scene_ids: Iterable[str | int] | None = None,
        cache: str | Path | None = None,
    ) -> None:
        if scenes is not None:
            samples = scenes
        if cache is not None:
            cache_dir = cache

        if isinstance(samples, Mapping):
            if "samples" in samples:
                samples = samples["samples"]
            elif "scenes" in samples:
                samples = samples["scenes"]
            else:
                raise ValueError("Scene mapping must contain 'samples' or 'scenes'")
        self.samples = list(samples)
        self.cfg = cfg
        self.cache_dir = Path(cache_dir) if cache_dir is not None else Path("data/cache/graphs")
        self.reuse_shared_fields = bool(reuse_shared_fields)
        self.sampling_seed = int(sampling_seed)
        self.scene_ids = (
            list(scene_ids)
            if scene_ids is not None
            else [
                sample.meta.get("scene_id", sample.meta.get("track_id", index))
                if isinstance(sample, SceneSample)
                else sample.get("scene_id", sample.get("track_id", index))
                for index, sample in enumerate(self.samples)
            ]
        )
        self.graph_cache: dict[tuple[Any, int], np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> SceneGraphs:
        if index < 0:
            index += len(self.samples)
        if index < 0 or index >= len(self.samples):
            raise IndexError(index)

        sample = self.samples[index]
        if isinstance(sample, SceneSample):
            scene_id = self.scene_ids[index]
            meta = dict(sample.meta)
        elif isinstance(sample, Mapping):
            reference = sample["reference"]
            hypotheses = sample["hypotheses"]
            meta = dict(sample.get("meta", {}))
            scene_id = self.scene_ids[index]
            sample = SceneSample(reference=reference, hypotheses=hypotheses, meta=meta)
        else:
            raise TypeError("Dataset entries must be SceneSample or mappings")

        cached = self._load_cache(scene_id)
        if cached is not None:
            return self._graphs_from_cache(cached, meta)

        shared_field = None
        if self.reuse_shared_fields:
            cache_key = (scene_id, self.sampling_seed)
            shared_field = self.graph_cache.get(cache_key)
            if shared_field is None:
                shared_field = self._make_shared_field(scene_id, len(sample.reference))
                self.graph_cache[cache_key] = shared_field

        graph_cfg = getattr(self.cfg, "graph", None) if self.cfg is not None else None
        k = int(getattr(graph_cfg, "k", 8))
        reference_graph = _frame_to_graph(sample.reference, k=k, shared_field=shared_field)
        hypothesis_graphs = [
            _frame_to_graph(frame, k=k, shared_field=shared_field)
            for frame in sample.hypotheses
        ]

        meta = dict(meta)
        meta["scene_id"] = scene_id
        meta["sampling_seed"] = self.sampling_seed
        self._save_cache(scene_id, reference_graph, hypothesis_graphs, meta)
        return SceneGraphs(
            reference=reference_graph,
            hypotheses=hypothesis_graphs,
            meta=meta,
        )

    def _make_shared_field(self, scene_id: Any, count: int) -> np.ndarray:
        if count == 0:
            return np.empty((0, 2), dtype=np.float64)
        seed_material = f"{self.sampling_seed}:{scene_id}".encode("utf-8")
        import hashlib

        seed = int(hashlib.sha256(seed_material).hexdigest()[:16], 16)
        rng = np.random.default_rng(seed)
        return rng.normal(0.0, 1.0, size=(count, 2))

    def _cache_path(self, scene_id: str | int) -> Path:
        safe_id = "".join(
            character if character.isalnum() or character in "-_" else "_"
            for character in str(scene_id)
        )
        return self.cache_dir / f"{safe_id}_{self.sampling_seed}.npz"

    def _save_cache(
        self,
        scene_id: str | int,
        reference: Graph,
        hypotheses: list[Graph],
        meta: dict[str, Any],
    ) -> None:
        path = self._cache_path(scene_id)
        archive: dict[str, Any] = {
            "ref_x": reference.x,
            "ref_edge_index": reference.edge_index,
            "ref_edge_attr": reference.edge_attr,
            "ref_pos": reference.pos,
            "ref_ids": reference.ids,
        }
        for index, graph in enumerate(hypotheses):
            archive[f"h{index}_x"] = graph.x
            archive[f"h{index}_edge_index"] = graph.edge_index
            archive[f"h{index}_edge_attr"] = graph.edge_attr
            archive[f"h{index}_pos"] = graph.pos
            archive[f"h{index}_ids"] = graph.ids
        archive["hypothesis_count"] = np.asarray(len(hypotheses), dtype=np.int64)
        archive["meta"] = np.asarray(
            __import__("json").dumps(meta, sort_keys=True, default=str)
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **archive)

    def _load_cache(self, scene_id: str | int) -> dict[str, Any] | None:
        path = self._cache_path(scene_id)
        if not path.exists():
            return None
        try:
            with np.load(path, allow_pickle=False) as archive:
                payload = {key: archive[key].copy() for key in archive.files}
                payload["meta"] = str(payload["meta"].item())
                return payload
        except (OSError, ValueError):
            return None

    def _graphs_from_cache(
        self,
        cached: Mapping[str, Any],
        meta: dict[str, Any],
    ) -> SceneGraphs:
        reference = Graph(
            x=cached["ref_x"],
            edge_index=cached["ref_edge_index"],
            edge_attr=cached["ref_edge_attr"],
            pos=cached["ref_pos"],
            ids=cached["ref_ids"],
        )
        count = int(cached["hypothesis_count"].item())
        hypotheses = [
            Graph(
                x=cached[f"h{index}_x"],
                edge_index=cached[f"h{index}_edge_index"],
                edge_attr=cached[f"h{index}_edge_attr"],
                pos=cached[f"h{index}_pos"],
                ids=cached[f"h{index}_ids"],
            )
            for index in range(count)
        ]
        import json

        cached_meta = json.loads(cached["meta"])
        merged_meta = dict(meta)
        merged_meta.update(cached_meta)
        return SceneGraphs(reference=reference, hypotheses=hypotheses, meta=merged_meta)


def _torch_tensor(value: np.ndarray) -> Any:
    if torch is None:
        return value
    return torch.as_tensor(value)


def collate_scenes(samples: Sequence[SceneGraphs]) -> dict[str, Any]:
    """Batch reference and hypothesis graphs using PyG Batch when available."""

    if not samples:
        raise ValueError("Cannot collate an empty batch")

    if PyGBatch is not None:
        try:
            from torch_geometric.data import Data

            def to_pyg(graph: Graph) -> Any:
                kwargs: dict[str, Any] = {
                    "x": _torch_tensor(graph.x),
                    "edge_index": _torch_tensor(graph.edge_index),
                    "pos": _torch_tensor(graph.pos),
                }
                if graph.edge_attr is not None:
                    kwargs["edge_attr"] = _torch_tensor(graph.edge_attr)
                if graph.ids is not None:
                    kwargs["ids"] = _torch_tensor(graph.ids)
                return Data(**kwargs)

            reference_batch = PyGBatch.from_data_list(
                [to_pyg(sample.reference) for sample in samples]
            )
            hypothesis_batches = [
                PyGBatch.from_data_list(
                    [to_pyg(sample.hypotheses[index]) for sample in samples]
                )
                for index in range(len(samples[0].hypotheses))
            ]
            return {
                "reference": reference_batch,
                "hypotheses": hypothesis_batches,
                "meta": [dict(sample.meta) for sample in samples],
            }
        except (ImportError, OSError, RuntimeError, SyntaxError):
            pass

    return {
        "reference": [
            _torch_tensor(sample.reference.x) if torch is not None else sample.reference.x
            for sample in samples
        ],
        "hypotheses": [
            [
                _torch_tensor(sample.hypotheses[index].x)
                if torch is not None
                else sample.hypotheses[index].x
                for sample in samples
            ]
            for index in range(len(samples[0].hypotheses))
        ],
        "meta": [dict(sample.meta) for sample in samples],
    }


__all__ = ["Graph", "SceneGraphs", "SceneDataset", "collate_scenes"]
