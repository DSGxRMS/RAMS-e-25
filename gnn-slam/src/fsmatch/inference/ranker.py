"""Inference-time ranking of a reference frame against five hypotheses."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np

try:
    import torch
except (ImportError, OSError, RuntimeError, SyntaxError):
    torch = None  # type: ignore[assignment]

from fsmatch.data.hypothesis import Frame
from fsmatch.features.edge_features import compute_edge_features
from fsmatch.features.node_features import compute_node_features
from fsmatch.graph.builder import ConstellationBuilder
from fsmatch.inference.ambiguity import Ambiguity, AmbiguityDetector
from fsmatch.models.ablation_variants import build_model
from fsmatch.sampling.shared_field import SharedField


@dataclass(frozen=True)
class RankingRecord:
    """One hypothesis in the final ranking."""

    hypothesis_id: int | str
    score: float
    rank: int
    margin_to_best: float
    margin_to_next: float


class RelativeScore(dict):
    """Uncalibrated relative scores, retaining the explicit label."""

    def __init__(
        self,
        values: Mapping[int | str, float],
        *,
        method: str,
    ) -> None:
        super().__init__(
            {
                key: float(value)
                for key, value in values.items()
            }
        )
        self.method = method
        self.label = "relative score, uncalibrated"


@dataclass
class RankingResult:
    """Complete result of ranking five hypotheses."""

    records: list[RankingRecord]
    relative_score: RelativeScore
    ambiguity: Ambiguity

    @property
    def rankings(self) -> list[RankingRecord]:
        return self.records

    @property
    def hypothesis_records(self) -> list[RankingRecord]:
        return self.records

    @property
    def hypotheses(self) -> list[RankingRecord]:
        return self.records

    @property
    def relative_scores(self) -> RelativeScore:
        return self.relative_score

    @property
    def relative_score_label(self) -> str:
        return "relative score, uncalibrated"

    def to_dict(self) -> dict[str, Any]:
        return {
            "records": [
                {
                    "hypothesis_id": record.hypothesis_id,
                    "score": record.score,
                    "rank": record.rank,
                    "margin_to_best": record.margin_to_best,
                    "margin_to_next": record.margin_to_next,
                }
                for record in self.records
            ],
            "relative_score": dict(self.relative_score),
            "relative_score_label": self.relative_score_label,
            "ambiguity": {
                "ambiguous": self.ambiguity.ambiguous,
                "is_ambiguous": self.ambiguity.ambiguous,
                "margin_to_next": self.ambiguity.margin_to_next,
                "threshold": self.ambiguity.threshold,
                "tied": self.ambiguity.tied,
                "near_tie": self.ambiguity.near_tie,
                "no_good_match": self.ambiguity.no_good_match,
                "tau_margin": self.ambiguity.tau_margin,
                "tau_abs": self.ambiguity.tau_abs,
                "score_std": self.ambiguity.score_std,
                "per_hypothesis_score_std": list(
                    self.ambiguity.per_hypothesis_score_std
                ),
                "n_seeds": self.ambiguity.n_seeds,
                "top_hypothesis_id": self.ambiguity.top_hypothesis_id,
                "top_two_hypothesis_ids": list(
                    self.ambiguity.top_two_hypothesis_ids
                ),
            },
        }


# Backward/forwards-compatible short names for callers that use Result/Row.
HypothesisRankingRecord = RankingRecord


def _mapping_value(
    value: Any,
    name: str,
    default: Any = None,
) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _cfg_value(cfg: Any, section: str, name: str, default: Any) -> Any:
    section_value = _mapping_value(cfg, section, None)
    if section_value is not None:
        nested = _mapping_value(section_value, name, None)
        if nested is not None:
            return nested
    top_nested = _mapping_value(cfg, name, None)
    return default if top_nested is None else top_nested


class HypothesisRanker:
    """Load a trained ranker and rank one reference against five hypotheses."""

    def __init__(
        self,
        *,
        model: Any,
        cfg: Any,
        payload: Mapping[str, Any],
        seed: int,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.payload = dict(payload)
        self.seed = int(seed)
        ranking_margin = _cfg_value(
            cfg,
            "train",
            "ranking_margin",
            0.05,
        )
        self.ambiguity_threshold = float(ranking_margin)
        tau_abs = _mapping_value(payload, "tau_abs", None)
        tau_margin = _mapping_value(payload, "tau_margin", None)
        if tau_abs is None:
            tau_abs = _mapping_value(payload, "ambiguity_tau_abs", None)
        if tau_margin is None:
            tau_margin = _mapping_value(payload, "ambiguity_tau_margin", None)
        if tau_abs is None:
            inference_cfg = _mapping_value(cfg, "inference", None)
            tau_abs = _mapping_value(inference_cfg, "tau_abs", None)
        if tau_margin is None:
            inference_cfg = _mapping_value(cfg, "inference", None)
            tau_margin = _mapping_value(inference_cfg, "tau_margin", None)
        if tau_margin is None:
            tau_margin = ranking_margin
        if tau_abs is None:
            tau_abs = -float("inf")
        self.ambiguity_detector = AmbiguityDetector(
            tau_abs=(None if tau_abs is None else float(tau_abs)),
            tau_margin=float(tau_margin),
        )

        if hasattr(model, "eval"):
            model.eval()

    @classmethod
    def load(cls, ckpt: str | Path | Mapping[str, Any]) -> "HypothesisRanker":
        """Load model/config/scaler state from a training checkpoint."""

        if isinstance(ckpt, Mapping):
            payload = dict(ckpt)
            cfg = payload.get("cfg", {})
            model = build_model(cfg)
            state_dict = payload.get("model")
            if state_dict is not None and hasattr(model, "load_state_dict"):
                model.load_state_dict(state_dict)
        else:
            checkpoint = Path(ckpt)
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            if torch is None:
                raise ImportError("PyTorch is required to load checkpoints")

            # torch.load is intentionally left to the repository checkpoint
            # loader; it also validates the checkpoint metadata.
            try:
                probe_payload = torch.load(
                    checkpoint,
                    map_location="cpu",
                    weights_only=False,
                )
            except TypeError:
                probe_payload = torch.load(
                    checkpoint,
                    map_location="cpu",
                )
            if not isinstance(probe_payload, Mapping):
                raise ValueError("Checkpoint payload must be a mapping")
            payload = dict(probe_payload)
            cfg = payload.get("cfg", {})
            model = build_model(cfg)
            from fsmatch.training.checkpoints import load_checkpoint
            payload = load_checkpoint(checkpoint, model=model, cfg=cfg)

        if not payload:
            raise ValueError("Checkpoint payload must not be empty")
        cfg = payload.get("cfg", cfg)
        seed = payload.get(
            "seed",
            _cfg_value(
                cfg,
                "sampling",
                "seed",
                _mapping_value(cfg, "seed", 42),
            ),
        )
        if seed is None:
            seed = 42
        return cls(
            model=model,
            cfg=cfg,
            payload=payload,
            seed=int(seed),
        )

    def _shared_field(self, seed: int | None = None) -> SharedField:
        sampling = _mapping_value(self.cfg, "sampling", None)
        if sampling is not None:
            domain = _mapping_value(
                sampling,
                "domain",
                _mapping_value(sampling, "bounds", None),
            )
        else:
            domain = None
        if domain is None:
            domain = _mapping_value(
                self.cfg,
                "domain",
                (-10.0, 10.0, -10.0, 10.0),
            )
        base_rate = _cfg_value(
            self.cfg,
            "sampling",
            "base_rate",
            _cfg_value(
                self.cfg,
                "sampling",
                "lambda_max",
                0.02,
            ),
        )
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        return SharedField.create(
            domain=domain,
            base_rate=float(base_rate),
            rng=rng,
        )

    def _prepare_graph(self, graph: Any) -> SimpleNamespace:
        node_values, node_mask, node_names = compute_node_features(
            graph,
            self.cfg,
        )
        edge_values, edge_mask, edge_names = compute_edge_features(
            graph,
            self.cfg,
        )

        node_values = self._transform_features(
            node_values,
            node_mask,
            node_names,
        )
        edge_values = self._transform_features(
            edge_values,
            edge_mask,
            edge_names,
        )

        edge_index = np.asarray(
            getattr(graph, "edge_index"),
            dtype=np.int64,
        ).reshape(2, -1)
        positions = np.asarray(
            getattr(graph, "positions"),
            dtype=np.float64,
        ).reshape(-1, 2)
        kind = np.asarray(getattr(graph, "kind"), dtype=np.int64).reshape(-1)
        cone_type = np.asarray(
            getattr(graph, "cone_type"),
            dtype=np.int64,
        ).reshape(-1)
        edge_type = getattr(graph, "edge_type", None)

        primary_edge_ids = getattr(graph, "primary_edge_attributes", None)
        primary_edge_attributes = None
        if isinstance(primary_edge_ids, Mapping) and primary_edge_ids:
            primary_edge_attributes = primary_edge_ids

        if hasattr(torch, "as_tensor"):
            parameters = getattr(self.model, "parameters", None)
            parameter = next(iter(parameters()), None) if callable(parameters) else None
            device = parameter.device if parameter is not None else None
            node_values_t = torch.as_tensor(
                node_values, dtype=torch.float32, device=device
            )
            edge_values_t = torch.as_tensor(
                edge_values, dtype=torch.float32, device=device
            )
            edge_index_t = torch.as_tensor(
                edge_index, dtype=torch.long, device=device
            )
            kind_t = torch.as_tensor(kind, dtype=torch.long, device=device)
            cone_type_t = torch.as_tensor(
                cone_type, dtype=torch.long, device=device
            )
            positions_t = torch.as_tensor(
                positions, dtype=torch.float32, device=device
            )
            if edge_type is None:
                edge_type_t = torch.zeros(
                    len(edge_index.T),
                    dtype=torch.long,
                    device=device,
                )
            else:
                edge_type_names = np.asarray(edge_type).reshape(-1)
                edge_type_numeric = np.zeros(
                    len(edge_type_names),
                    dtype=np.int64,
                )
                edge_type_numeric[edge_type_names.astype(str) == "knn"] = 0
                edge_type_numeric[edge_type_names.astype(str) == "path"] = 1
                edge_type_numeric[edge_type_names.astype(str) == "both"] = 2
                edge_type_t = torch.as_tensor(
                    edge_type_numeric,
                    dtype=torch.long,
                    device=device,
                )
            batch_t = torch.zeros(len(positions), dtype=torch.long, device=device)
        else:
            node_values_t = node_values
            edge_values_t = edge_values
            edge_index_t = edge_index
            kind_t = kind
            cone_type_t = cone_type
            positions_t = positions
            edge_type_t = edge_type
            batch_t = np.zeros(len(positions), dtype=np.int64)

        return SimpleNamespace(
            x=node_values_t,
            node_features=node_values_t,
            edge_attr=edge_values_t,
            edge_features=edge_values_t,
            edge_index=edge_index_t,
            pos=positions_t,
            positions=positions_t,
            kind=kind_t,
            cone_type=cone_type_t,
            edge_type=edge_type_t,
            batch=batch_t,
            primary_edge_attributes=primary_edge_attributes,
        )

    def _transform_features(
        self,
        values: np.ndarray,
        mask: np.ndarray,
        names: Sequence[str],
    ) -> np.ndarray:
        del mask
        matrix = np.asarray(values, dtype=np.float64)
        scaler = self.payload.get("scaler")

        feature_list = self.payload.get("feature_list")
        if feature_list is not None:
            requested = [str(name) for name in feature_list]
            name_to_index = {str(name): index for index, name in enumerate(names)}
            missing = [name for name in requested if name in name_to_index]
            if missing:
                matrix = matrix[:, [name_to_index[name] for name in missing]]

        if scaler is not None and hasattr(scaler, "transform"):
            try:
                n_features = getattr(scaler, "n_features_in_", None)
                if n_features is None or int(n_features) == matrix.shape[1]:
                    matrix = np.asarray(
                        scaler.transform(matrix),
                        dtype=np.float64,
                    )
            except (TypeError, ValueError, AttributeError):
                pass
        return np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)

    def _hypothesis_id(self, frame: Frame, index: int) -> int | str:
        value = getattr(frame, "hypothesis_id", None)
        if value is not None:
            return value
        return index

    def _score(
        self,
        reference_graph: SimpleNamespace,
        hypothesis_graphs: list[SimpleNamespace],
    ) -> list[float]:
        if torch is None:
            raise ImportError("PyTorch is required to rank hypotheses")
        if hasattr(self.model, "eval"):
            self.model.eval()

        with torch.no_grad():
            output = self.model(reference_graph, hypothesis_graphs)

        if hasattr(output, "detach"):
            output = output.detach().cpu()
        try:
            values = np.asarray(output, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            values = np.asarray(
                [float(value) for value in output],
                dtype=np.float64,
            ).reshape(-1)
        if len(values) != 5:
            raise ValueError(
                f"expected 5 hypothesis scores, got {len(values)}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("model returned a non-finite hypothesis score")
        return [float(value) for value in values]

    @staticmethod
    def _softmax(values: Sequence[float]) -> list[float]:
        array = np.asarray(values, dtype=np.float64)
        shifted = array - np.max(array)
        exponentials = np.exp(shifted)
        return [
            float(value)
            for value in exponentials / np.sum(exponentials)
        ]

    @staticmethod
    def _min_max(values: Sequence[float]) -> list[float]:
        array = np.asarray(values, dtype=np.float64)
        minimum = float(np.min(array))
        maximum = float(np.max(array))
        width = maximum - minimum
        if width <= np.finfo(np.float64).eps:
            return [1.0 / len(array)] * len(array)
        return [
            float((value - minimum) / width)
            for value in array
        ]

    def rank(
        self,
        reference_frame: Frame,
        hypothesis_frames: list[Frame],
        *,
        relative_method: str = "minmax",
        relative: str | None = None,
        n_seeds: int = 1,
        seed_scores: Sequence[Sequence[float]] | np.ndarray | None = None,
        sampling_seed_scores: Sequence[Sequence[float]] | np.ndarray | None = None,
    ) -> RankingResult:
        """Build one shared field, six graphs, and rank five hypotheses."""

        if not isinstance(reference_frame, Frame):
            raise TypeError("reference_frame must be a Frame")
        if not isinstance(hypothesis_frames, list):
            raise TypeError("hypothesis_frames must be a list")
        if len(hypothesis_frames) != 5:
            raise ValueError(
                f"expected 5 hypothesis frames, got {len(hypothesis_frames)}"
            )
        if not all(isinstance(frame, Frame) for frame in hypothesis_frames):
            raise TypeError("hypothesis_frames must contain Frame objects")

        if n_seeds < 1:
            raise ValueError("n_seeds must be positive")
        if sampling_seed_scores is not None:
            seed_scores = sampling_seed_scores

        seed_matrix: np.ndarray | None = None
        if seed_scores is not None:
            seed_matrix = np.asarray(seed_scores, dtype=np.float64)
            if seed_matrix.ndim == 1:
                seed_matrix = seed_matrix.reshape(1, -1)
            if seed_matrix.ndim != 2 or seed_matrix.shape[1] != 5:
                raise ValueError("seed_scores must have shape (n_seeds, 5)")
            if not np.all(np.isfinite(seed_matrix)):
                raise ValueError("seed_scores must contain finite values")
            n_seeds = max(n_seeds, len(seed_matrix))
            scores = [
                float(value)
                for value in np.mean(seed_matrix, axis=0)
            ]
        else:
            seed_score_rows: list[list[float]] = []
            for seed_index in range(n_seeds):
                field = self._shared_field(
                    None if n_seeds == 1 else self.seed + seed_index
                )
                builder = ConstellationBuilder(self.cfg, field)
                reference_graph = builder.build(reference_frame)
                hypothesis_graphs = [
                    builder.build(frame)
                    for frame in hypothesis_frames
                ]
                reference_prepared = self._prepare_graph(reference_graph)
                hypotheses_prepared = [
                    self._prepare_graph(graph)
                    for graph in hypothesis_graphs
                ]
                seed_score_rows.append(
                    self._score(reference_prepared, hypotheses_prepared)
                )
            seed_matrix = np.asarray(seed_score_rows, dtype=np.float64)
            scores = [
                float(value)
                for value in np.mean(seed_matrix, axis=0)
            ]

        ids = [
            self._hypothesis_id(frame, index)
            for index, frame in enumerate(hypothesis_frames)
        ]
        order = sorted(
            range(5),
            key=lambda index: (-scores[index], index),
        )
        rank_by_index = {
            index: rank
            for rank, index in enumerate(order, start=1)
        }
        records: list[RankingRecord] = []
        best_score = scores[order[0]]
        for index in range(5):
            rank = rank_by_index[index]
            margin_to_best = best_score - scores[index]
            if rank < 5:
                next_index = order[rank]
                margin_to_next = scores[index] - scores[next_index]
            else:
                margin_to_next = 0.0
            records.append(
                RankingRecord(
                    hypothesis_id=ids[index],
                    score=scores[index],
                    rank=rank,
                    margin_to_best=float(margin_to_best),
                    margin_to_next=float(margin_to_next),
                )
            )

        method = (
            relative
            if relative is not None
            else relative_method
        )
        method = str(method).lower()
        if method in {"softmax", "probability", "prob"}:
            relative_values = self._softmax(scores)
            method_name = "softmax"
        else:
            relative_values = self._min_max(scores)
            method_name = "minmax"

        relative_score = RelativeScore(
            {
                hypothesis_id: relative_value
                for hypothesis_id, relative_value in zip(
                    ids,
                    relative_values,
                )
            },
            method=method_name,
        )

        top_index = order[0]
        second_index = order[1]
        top_two_gap = float(scores[top_index] - scores[second_index])
        ambiguity = self.ambiguity_detector.detect(
            scores,
            seed_scores=seed_matrix,
            n_seeds=n_seeds,
        )
        ambiguity.margin_to_next = top_two_gap
        ambiguity.top_hypothesis_id = ids[top_index]
        ambiguity.top_two_hypothesis_ids = [
            ids[top_index],
            ids[second_index],
        ]
        return RankingResult(
            records=records,
            relative_score=relative_score,
            ambiguity=ambiguity,
        )


__all__ = [
    "HypothesisRanker",
    "RankingRecord",
    "RankingResult",
    "RelativeScore",
    "HypothesisRankingRecord",
]