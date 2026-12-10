"""Training orchestration for constellation ranking models."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

try:
    import torch
    from torch import Tensor, nn
except (ImportError, OSError, RuntimeError, SyntaxError):
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[assignment,misc]
    nn = None  # type: ignore[assignment]


def _no_grad_decorator(function: Any) -> Any:
    if torch is None:
        return function
    return torch.no_grad()(function)

from fsmatch.training.losses import TotalLoss


def _cfg_value(cfg: Any, section: str, name: str, default: Any) -> Any:
    value = getattr(cfg, section, None) if cfg is not None else None
    if value is not None:
        found = getattr(value, name, None)
        if found is not None:
            return found
    if isinstance(cfg, Mapping):
        section_value = cfg.get(section, {})
        if isinstance(section_value, Mapping) and name in section_value:
            return section_value[name]
    return default


def _spearman(left: Any, right: Any) -> float:
    left_array = np.asarray(left, dtype=np.float64).reshape(-1)
    right_array = np.asarray(right, dtype=np.float64).reshape(-1)
    if len(left_array) != len(right_array) or len(left_array) < 2:
        return 0.0
    if np.std(left_array) <= 1e-12 or np.std(right_array) <= 1e-12:
        return 0.0
    return float(np.corrcoef(_ranks(left_array), _ranks(right_array))[0, 1])


def _ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(1, len(values) + 1, dtype=np.float64)
    return ranks


class Trainer:
    """AdamW trainer with cosine scheduling and scene-ranking validation."""

    def __init__(
        self,
        model: Any,
        loaders: Any,
        cfg: Any,
        *,
        loss: Any | None = None,
        device: str | torch.device | None = None,
        amp: bool | None = None,
    ) -> None:
        if torch is None or nn is None:
            raise ImportError("PyTorch is required for Trainer")
        self.model = model
        self.cfg = cfg

        if isinstance(loaders, Mapping):
            self.train_loader = loaders.get("train") or loaders.get("train_loader")
            self.val_loader = loaders.get("val") or loaders.get("validation") or loaders.get("val_loader")
        elif isinstance(loaders, Sequence) and len(loaders) >= 2:
            self.train_loader = loaders[0]
            self.val_loader = loaders[1]
        else:
            raise ValueError("loaders must contain train and validation loaders")
        if self.train_loader is None:
            raise ValueError("A training loader is required")

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = self.model.to(self.device)

        learning_rate = float(_cfg_value(cfg, "train", "learning_rate", _cfg_value(cfg, "train", "lr", 1e-3)))
        weight_decay = float(_cfg_value(cfg, "train", "weight_decay", 1e-4))
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        self.epochs = int(_cfg_value(cfg, "train", "epochs", 100))
        self.grad_clip = float(_cfg_value(cfg, "train", "grad_clip", 1.0))
        self.amp = bool(_cfg_value(cfg, "train", "amp", False) if amp is None else amp)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp and self.device.type == "cuda")
        self.scheduler: Any = None
        self.history: list[dict[str, Any]] = []
        self.best_state: dict[str, Any] | None = None
        self.best_spearman = -math.inf
        self.patience = int(_cfg_value(cfg, "train", "early_stopping_patience", 10))
        self.patience_counter = 0

        loss_cfg = getattr(cfg, "loss", None)
        if loss_cfg is None and isinstance(cfg, Mapping):
            loss_cfg = cfg.get("loss", {})
        self.loss = loss or TotalLoss(
            noise_weight=_cfg_value(cfg, "loss", "noise_weight", 1.0),
            ranking_weight=_cfg_value(cfg, "loss", "ranking_weight", 1.0),
            collapse_weight=_cfg_value(cfg, "loss", "collapse_weight", 0.0),
            collapse_enabled=_cfg_value(cfg, "loss", "collapse_enabled", False),
            tol=_cfg_value(cfg, "loss", "pose_tolerance", 0.0),
            margin=_cfg_value(cfg, "loss", "ranking_margin", 0.2),
            tol_ref=_cfg_value(cfg, "loss", "tolerance_reference", None),
            ranking_mode=_cfg_value(cfg, "loss", "ranking_mode", "pairwise"),
            temperature=_cfg_value(cfg, "loss", "ranking_temperature", 1.0),
            variance_weight=_cfg_value(cfg, "loss", "variance_weight", 1.0),
            covariance_weight=_cfg_value(cfg, "loss", "covariance_weight", 1.0),
            collapse_gamma=_cfg_value(cfg, "loss", "collapse_gamma", 1.0),
        )
        self.loss = self.loss.to(self.device) if hasattr(self.loss, "to") else self.loss

    def _batch_error_scalars(self, batch: Mapping[str, Any]) -> Tensor | None:
        meta = batch.get("meta", [])
        if not isinstance(meta, Sequence) or isinstance(meta, (str, bytes)):
            return None
        errors = []
        for item in meta:
            if isinstance(item, Mapping) and "error_scalars" in item:
                errors.append(item["error_scalars"])
        if not errors or len(errors) != len(meta):
            return None
        try:
            tensor = torch.as_tensor(errors, dtype=torch.float32, device=self.device)
        except (RuntimeError, TypeError, ValueError):
            return None
        return tensor

    def _move_graph(self, graph: Any) -> Any:
        if hasattr(graph, "to"):
            return graph.to(self.device)
        if isinstance(graph, Mapping):
            return {
                key: value.to(self.device) if hasattr(value, "to") else value
                for key, value in graph.items()
            }
        if isinstance(graph, Sequence) and not isinstance(graph, (str, bytes)):
            return [
                item.to(self.device) if hasattr(item, "to") else item
                for item in graph
            ]
        return graph

    def _effective_rank(self, z: Tensor) -> float:
        matrix = z.detach().float().cpu().numpy()
        if matrix.ndim != 2 or len(matrix) < 2:
            return 0.0
        singular = np.linalg.svd(matrix - matrix.mean(axis=0, keepdims=True), compute_uv=False)
        probabilities = singular**2
        total = float(probabilities.sum())
        if total <= 0:
            return 0.0
        probabilities = probabilities / total
        entropy = float(-(probabilities * np.log(probabilities + 1e-12)).sum())
        return float(math.exp(entropy))

    def _embedding_diagnostics(
        self,
        z_ref: Tensor,
        z_hyp: Tensor,
        z_noise: Tensor | None,
    ) -> dict[str, float]:
        embeddings = torch.cat((z_ref, z_hyp.reshape(-1, z_hyp.shape[-1])), dim=0)
        effective_rank = self._effective_rank(embeddings)
        within_scene = 1.0 - torch.nn.functional.cosine_similarity(
            z_ref.unsqueeze(1),
            z_hyp,
            dim=-1,
        ).mean().item()
        noise_distance = 0.0
        if z_noise is not None:
            noise_distance = 1.0 - torch.nn.functional.cosine_similarity(
                z_ref,
                z_noise,
                dim=-1,
            ).mean().item()
        return {
            "effective_rank": effective_rank,
            "within_scene_distance": float(within_scene),
            "noise_distance": float(noise_distance),
        }

    def train_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        totals = {
            "noise_consistency": 0.0,
            "pose_ranking": 0.0,
            "collapse_regulariser": 0.0,
            "total": 0.0,
        }
        count = 0

        for batch in self.train_loader:
            if not isinstance(batch, Mapping):
                raise TypeError("Training batches must be mappings")
            reference = self._move_graph(batch["reference"])
            hypotheses = [self._move_graph(item) for item in batch["hypotheses"]]
            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=self.amp and self.device.type == "cuda"):
                scores = self.model(reference, hypotheses)
                z_ref = getattr(self.model, "z_ref", None)
                z_hyp = getattr(self.model, "z_hyp", None)
                z_noise = None
                if "noise_reference" in batch:
                    noise_graph = self._move_graph(batch["noise_reference"])
                    if hasattr(self.model, "encode"):
                        z_noise = self.model.encode(noise_graph)
                        z_noise = z_noise.detach()
                errors = self._batch_error_scalars(batch)
                term = self.loss(
                    z_a=z_ref,
                    z_b=z_noise,
                    scores=scores,
                    error_scalars=errors,
                    collapse_z=z_ref,
                )

            loss_value = term["total"]
            self.scaler.scale(loss_value).backward()
            if self.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            count += 1
            for name in totals:
                totals[name] += float(term[name].detach().item())

        if count:
            totals = {name: value / count for name, value in totals.items()}
        if self.scheduler is not None:
            self.scheduler.step()
        return totals

    @_no_grad_decorator
    def validate(self) -> dict[str, float]:
        if self.val_loader is None:
            return {
                "top1": 0.0,
                "spearman": 0.0,
                "effective_rank": 0.0,
                "within_scene_distance": 0.0,
                "noise_distance": 0.0,
            }
        self.model.eval()
        top1_correct = 0
        top1_total = 0
        all_scores: list[np.ndarray] = []
        all_errors: list[np.ndarray] = []
        effective_ranks: list[float] = []
        within_distances: list[float] = []
        noise_distances: list[float] = []

        for batch in self.val_loader:
            if not isinstance(batch, Mapping):
                raise TypeError("Validation batches must be mappings")
            reference = self._move_graph(batch["reference"])
            hypotheses = [self._move_graph(item) for item in batch["hypotheses"]]
            scores = self.model(reference, hypotheses)
            z_ref = getattr(self.model, "z_ref", None)
            z_hyp = getattr(self.model, "z_hyp", None)
            z_noise = None
            if "noise_reference" in batch:
                z_noise = self.model.encode(self._move_graph(batch["noise_reference"]))
            diagnostics = self._embedding_diagnostics(z_ref, z_hyp, z_noise)
            effective_ranks.append(diagnostics["effective_rank"])
            within_distances.append(diagnostics["within_scene_distance"])
            noise_distances.append(diagnostics["noise_distance"])

            score_array = scores.detach().float().cpu().numpy()
            all_scores.extend(score_array.tolist())
            for row_index, score_row in enumerate(score_array):
                meta = batch["meta"][row_index]
                error_row = np.asarray(meta["error_scalars"], dtype=np.float64)
                all_errors.append(error_row)
                predicted = int(np.argmax(score_row))
                top1_correct += int(predicted == int(np.argmin(error_row)))
                top1_total += 1

        spearman_values = [
            _spearman(
                np.asarray(score_row),
                -np.asarray(error_row),
            )
            for score_row, error_row in zip(all_scores, all_errors)
        ]
        return {
            "top1": top1_correct / max(top1_total, 1),
            "spearman": float(np.mean(spearman_values)) if spearman_values else 0.0,
            "effective_rank": float(np.mean(effective_ranks)) if effective_ranks else 0.0,
            "within_scene_distance": float(np.mean(within_distances)) if within_distances else 0.0,
            "noise_distance": float(np.mean(noise_distances)) if noise_distances else 0.0,
        }

    def fit(self, epochs: int | None = None) -> list[dict[str, Any]]:
        if epochs is not None:
            self.epochs = int(epochs)
        if self.epochs < 1:
            raise ValueError("epochs must be positive")
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.epochs,
        )
        self.history = []
        self.best_state = None
        self.best_spearman = -math.inf
        self.patience_counter = 0

        for epoch in range(1, self.epochs + 1):
            train_terms = self.train_epoch(epoch)
            validation = self.validate()
            record = {"epoch": epoch, **train_terms, **validation}
            self.history.append(record)

            if validation["spearman"] > self.best_spearman:
                self.best_spearman = validation["spearman"]
                self.best_state = copy.deepcopy(self.model.state_dict())
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            if self.patience_counter >= self.patience:
                break

        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)
        return self.history


def run_seeds(
    cfg: Any,
    seeds: Sequence[int],
    *,
    model_factory: Callable[[int], Any] | None = None,
    loaders_factory: Callable[[int], Any] | None = None,
) -> list[dict[str, Any]]:
    """Run independent training jobs and return each seed's history."""
    if not seeds:
        raise ValueError("At least one seed is required")
    if model_factory is None or loaders_factory is None:
        raise ValueError("model_factory and loaders_factory are required")
    runs: list[dict[str, Any]] = []
    for seed in seeds:
        model = model_factory(int(seed))
        loaders = loaders_factory(int(seed))
        trainer = Trainer(model, loaders, cfg)
        history = trainer.fit()
        runs.append({
            "seed": int(seed),
            "history": history,
            "best_spearman": trainer.best_spearman,
            "model": trainer.model,
        })
    return runs


__all__ = ["Trainer", "run_seeds"]