"""Scene-level batching and independent noise-pair sampling."""

from __future__ import annotations

import copy
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np

try:
    import torch
except (ImportError, OSError, RuntimeError, SyntaxError):
    torch = None  # type: ignore[assignment]

try:
    from torch.utils.data import Sampler
except (ImportError, OSError, RuntimeError, SyntaxError):
    Sampler = object

from fsmatch.data.hypothesis import Frame, SceneSample
from fsmatch.data.perception import PerceptionSimulator


class SceneBatchSampler(Sampler if Sampler is not object else object):
    """Yield complete scene indices while keeping every hypothesis together."""

    def __init__(
        self,
        dataset: Any,
        batch_size: int,
        *,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 42,
    ) -> None:
        if isinstance(dataset, int):
            self.dataset_size = int(dataset)
        else:
            self.dataset_size = len(dataset)
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self._epoch = 0
        self.last_term_proportions: dict[str, float] = {
            "within_scene": 0.0,
            "cross_scene": 0.0,
        }

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        if self.drop_last:
            return self.dataset_size // self.batch_size
        return (self.dataset_size + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        indices = np.arange(self.dataset_size, dtype=np.int64)
        if self.shuffle:
            indices = np.random.default_rng(
                self.seed + self._epoch
            ).permutation(indices)

        batches: list[list[int]] = []
        usable = len(indices) - (len(indices) % self.batch_size if self.drop_last else 0)
        for start in range(0, usable, self.batch_size):
            batch = indices[start:start + self.batch_size].tolist()
            if len(batch) == self.batch_size or not self.drop_last:
                batches.append(batch)

        # Scene-level losses only create within-scene terms, with no cross-scene term.
        scene_count = sum(len(batch) for batch in batches)
        self.last_term_proportions = {
            "within_scene": 1.0 if scene_count else 0.0,
            "cross_scene": 0.0,
        }
        return iter(batches)

    def realised_term_proportions(self) -> dict[str, float]:
        """Log the realised within-/cross-scene proportion for the latest iteration."""
        return dict(self.last_term_proportions)


class NoisePairSampler:
    """Create independent noisy re-observations for whole scenes."""

    def __init__(
        self,
        dataset: Any,
        *,
        seed: int = 42,
        num_pairs: int | None = None,
        cfg: Any = None,
        reobserve: Any = None,
    ) -> None:
        self.dataset = dataset
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)
        self.num_pairs = int(num_pairs) if num_pairs is not None else len(dataset)
        if self.num_pairs < 0:
            raise ValueError("num_pairs must be non-negative")
        self.cfg = cfg
        self.reobserve = reobserve
        self.last_pair: tuple[Any, Any] | None = None
        self.last_term_proportions: dict[str, float] = {
            "within_scene": 1.0,
            "cross_scene": 0.0,
        }

    def __len__(self) -> int:
        return self.num_pairs

    def _source_sample(self, index: int) -> Any:
        source_samples = getattr(self.dataset, "samples", None)
        if source_samples is not None:
            try:
                raw = source_samples[index]
                if hasattr(raw, "reference"):
                    return raw.reference
                if isinstance(raw, Mapping):
                    return raw.get("reference")
            except (IndexError, KeyError, TypeError):
                pass
        if hasattr(self.dataset, "__getitem__"):
            sample = self.dataset[index]
        else:
            sample = self.dataset[index]
        if hasattr(sample, "reference"):
            return sample.reference
        if hasattr(sample, "hypotheses") and hasattr(sample, "meta"):
            return sample.reference
        if isinstance(sample, dict):
            return sample.get("reference")
        return sample

    def _fresh_seed(self, index: int, replay: int) -> int:
        state = repr(self.rng.bit_generator.state).encode("utf-8")
        import hashlib

        digest = hashlib.sha256(
            state + f":noise-pair:{index}:{replay}".encode("ascii")
        ).digest()
        return int.from_bytes(digest[:8], "big")

    def _apply_noise(self, frame: Frame, index: int, replay: int) -> Frame:
        if self.reobserve is not None:
            return self.reobserve(frame, seed=self._fresh_seed(index, replay))
        if self.cfg is None:
            rng = np.random.default_rng(self._fresh_seed(index, replay))
            xy = np.asarray(frame.xy, dtype=np.float64).copy()
            if len(xy):
                xy = xy + rng.normal(0.0, 1e-3, size=xy.shape)
            return Frame(
                xy,
                np.asarray(frame.cone_type).copy(),
                np.asarray(frame.ids).copy(),
            )

        simulator = PerceptionSimulator(self.cfg, np.random.default_rng(
            self._fresh_seed(index, replay)
        ))
        sensor = simulator.sensor
        result = frame
        if getattr(sensor, "enabled", False):
            if getattr(sensor, "measurement_noise_enabled", False):
                result = simulator.add_measurement_noise(result)
            if getattr(sensor, "dropout_enabled", False):
                result = simulator.drop_cones(
                    result,
                    float(getattr(sensor, "dropout_prob", 0.0)),
                )
            if getattr(sensor, "false_detections_enabled", False):
                result = simulator.add_false_detections(
                    result,
                    float(getattr(sensor, "false_positive_prob", 0.0)),
                    domain=(float(getattr(sensor, "max_range_m", 20.0)), float(getattr(sensor, "fov_rad", 2*np.pi))),
                )
            if getattr(sensor, "class_flip_enabled", False):
                result = simulator.flip_classes(result, getattr(sensor, "confusion_matrix", None))
        return result

    def sample(self, index: int) -> tuple[Any, Any]:
        """Return two independent observations of one scene reference."""
        if index < 0:
            index += len(self.dataset)
        if index < 0 or index >= len(self.dataset):
            raise IndexError(index)
        source = self._source_sample(index)
        if source is None:
            raise ValueError("Dataset entry does not contain a reference observation")

        if isinstance(source, Frame):
            first = copy.deepcopy(source)
            second = self._apply_noise(source, index, 0)
        else:
            first = copy.deepcopy(source)
            second = copy.deepcopy(source)
            if hasattr(second, "x"):
                rng = np.random.default_rng(self._fresh_seed(index, 0))
                second.x = np.asarray(second.x).copy()
                if second.x.shape[1] >= 2:
                    second.x[:, :2] = second.x[:, :2] + rng.normal(
                        0.0,
                        1e-3,
                        size=(second.x.shape[0], 2),
                    )
                if hasattr(second, "pos") and second.pos is not None:
                    second.pos = np.asarray(second.pos).copy()
                    if len(second.pos):
                        second.pos = second.pos + rng.normal(
                            0.0,
                            1e-3,
                            size=np.asarray(second.pos).shape,
                        )
        self.last_pair = (first, second)
        return self.last_pair

    def __iter__(self) -> Iterator[tuple[Any, Any]]:
        pairs = []
        for pair_index in range(self.num_pairs):
            source_index = pair_index % len(self.dataset)
            pairs.append(self.sample(source_index))
        self.last_term_proportions = {
            "within_scene": 1.0 if pairs else 0.0,
            "cross_scene": 0.0,
        }
        return iter(pairs)

    def realised_term_proportions(self) -> dict[str, float]:
        return dict(self.last_term_proportions)


def scene_batch_sampler(
    dataset: Any,
    batch_size: int,
    *,
    shuffle: bool = True,
    drop_last: bool = False,
    seed: int = 42,
) -> SceneBatchSampler:
    return SceneBatchSampler(
        dataset,
        batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        seed=seed,
    )


def realised_term_proportions(
    batch_meta: Sequence[Mapping[str, Any]],
) -> dict[str, float]:
    """Count within-scene versus cross-scene scene memberships in a batch."""
    if len(batch_meta) < 2:
        return {"within_scene": 1.0, "cross_scene": 0.0}

    ids = [
        str(meta.get("scene_id", meta.get("track_id", index)))
        for index, meta in enumerate(batch_meta)
    ]
    within = 0
    cross = 0
    for left in range(len(ids)):
        for right in range(left + 1, len(ids)):
            if ids[left] == ids[right]:
                within += 1
            else:
                cross += 1
    total = within + cross
    if total == 0:
        return {"within_scene": 1.0, "cross_scene": 0.0}
    return {
        "within_scene": within / total,
        "cross_scene": cross / total,
    }


__all__ = [
    "SceneBatchSampler",
    "NoisePairSampler",
    "scene_batch_sampler",
    "realised_term_proportions",
]
