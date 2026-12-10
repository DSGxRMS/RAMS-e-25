"""Training losses for robust constellation ranking."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

try:
    import torch
    from torch import Tensor, nn
except (ImportError, OSError, RuntimeError, SyntaxError):
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[assignment,misc]
    nn = None  # type: ignore[assignment]


class _LossFallback:
    def _require_torch(self) -> None:
        if torch is None or nn is None:
            raise ImportError("PyTorch is required for constellation losses")


if torch is not None and nn is not None:

    class NoiseConsistencyLoss(nn.Module):
        """Keep noisy observations close, optionally against a pose-error negative."""

        def __init__(self, margin: float = 0.2) -> None:
            super().__init__()
            if margin < 0:
                raise ValueError("margin must be non-negative")
            self.margin = float(margin)

        def forward(
            self,
            z_a: Tensor,
            z_b: Tensor,
            z_neg: Tensor | None = None,
            hard_negative: Tensor | None = None,
        ) -> Tensor:
            if z_a.ndim != 2 or z_b.ndim != 2:
                raise ValueError("z_a and z_b must have shape (batch, embedding_dim)")
            if z_a.shape != z_b.shape:
                raise ValueError("z_a and z_b must have the same shape")

            z_a = torch.nn.functional.normalize(z_a, p=2, dim=-1)
            z_b = torch.nn.functional.normalize(z_b, p=2, dim=-1)
            positive_distance = (1.0 - (z_a * z_b).sum(dim=-1)).mean()

            negative = z_neg if z_neg is not None else hard_negative
            if negative is None:
                return positive_distance
            if negative.ndim != 2 or negative.shape[1:] != z_a.shape[1:]:
                raise ValueError("hard negative must have shape (batch, embedding_dim)")
            if negative.shape[0] not in {1, z_a.shape[0]}:
                raise ValueError("hard negative batch size must be 1 or match z_a")

            negative = torch.nn.functional.normalize(negative, p=2, dim=-1)
            if negative.shape[0] == 1:
                negative = negative.expand(z_a.shape[0], -1)
            negative_distance = (1.0 - (z_a * negative).sum(dim=-1)).mean()
            return torch.relu(positive_distance + self.margin - negative_distance)


    class PoseRankingLoss(nn.Module):
        """Pairwise or listwise ranking loss for pose-error hypotheses."""

        def __init__(
            self,
            tol: float = 0.0,
            margin: float = 0.2,
            tol_ref: float | None = None,
            mode: str = "pairwise",
            temperature: float = 1.0,
        ) -> None:
            super().__init__()
            if tol < 0:
                raise ValueError("tol must be non-negative")
            if margin < 0:
                raise ValueError("margin must be non-negative")
            if tol_ref is not None and tol_ref <= 0:
                raise ValueError("tol_ref must be positive")
            if mode not in {"pairwise", "hinge", "listnet", "listmle"}:
                raise ValueError("mode must be pairwise, hinge, listnet, or listmle")
            if temperature <= 0:
                raise ValueError("temperature must be positive")
            self.tol = float(tol)
            self.margin = float(margin)
            self.tol_ref = float(tol_ref) if tol_ref is not None else None
            self.mode = "pairwise" if mode == "hinge" else mode
            self.temperature = float(temperature)

        def _shape_check(self, scores: Tensor, errors: Tensor) -> tuple[Tensor, Tensor]:
            if scores.ndim not in {1, 2}:
                raise ValueError("scores must have shape (hypotheses,) or (batch, hypotheses)")
            if errors.shape != scores.shape:
                raise ValueError("error_scalars must have the same shape as scores")
            if scores.shape[-1] < 1:
                raise ValueError("at least one hypothesis is required")
            return scores, errors

        def _pairwise_loss(self, scores: Tensor, errors: Tensor) -> Tensor:
            if scores.ndim == 1:
                scores = scores.unsqueeze(0)
                errors = errors.unsqueeze(0)

            batch_losses: list[Tensor] = []
            for row_scores, row_errors in zip(scores, errors):
                if row_scores.numel() < 2:
                    continue
                # [a, b] = error_b - error_a: row a is better if it has lower error.
                difference = row_errors.unsqueeze(1) - row_errors.unsqueeze(0)
                mask = difference > self.tol
                if not bool(mask.any()):
                    continue
                reference = self.tol_ref if self.tol_ref is not None else max(self.tol, 1.0)
                weights = torch.clamp(difference / reference, min=0.0, max=1.0)
                score_difference = row_scores.unsqueeze(0) - row_scores.unsqueeze(1)
                hinge = torch.relu(self.margin - score_difference)
                batch_losses.append((hinge * mask * weights).sum())

            if not batch_losses:
                return scores.new_zeros(())
            return torch.stack(batch_losses).mean()

        def _listnet_loss(self, scores: Tensor, errors: Tensor) -> Tensor:
            if scores.ndim == 1:
                scores = scores.unsqueeze(0)
                errors = errors.unsqueeze(0)
            target = torch.softmax(-errors / self.temperature, dim=-1)
            predicted = torch.log_softmax(scores / self.temperature, dim=-1)
            return -(target * predicted).sum(dim=-1).mean()

        def _listmle_loss(self, scores: Tensor, errors: Tensor) -> Tensor:
            if scores.ndim == 1:
                scores = scores.unsqueeze(0)
                errors = errors.unsqueeze(0)
            losses: list[Tensor] = []
            for row_scores, row_errors in zip(scores, errors):
                order = torch.argsort(row_errors)
                ordered = row_scores[order] / self.temperature
                if ordered.numel() < 2:
                    continue
                row_loss = ordered.new_zeros(())
                for position in range(ordered.numel() - 1):
                    row_loss = row_loss + (
                        torch.logsumexp(ordered[position:], dim=0) - ordered[position]
                    )
                losses.append(row_loss)
            if not losses:
                return scores.new_zeros(())
            return torch.stack(losses).mean()

        def forward(
            self,
            scores: Tensor,
            error_scalars: Tensor,
            tol: float | None = None,
            margin: float | None = None,
            tol_ref: float | None = None,
        ) -> Tensor:
            if tol is not None:
                if tol < 0:
                    raise ValueError("tol must be non-negative")
                self.tol = float(tol)
            if margin is not None:
                if margin < 0:
                    raise ValueError("margin must be non-negative")
                self.margin = float(margin)
            if tol_ref is not None:
                if tol_ref <= 0:
                    raise ValueError("tol_ref must be positive")
                self.tol_ref = float(tol_ref)

            scores, errors = self._shape_check(scores, error_scalars)
            if self.mode in {"pairwise", "hinge"}:
                return self._pairwise_loss(scores, errors)
            if self.mode == "listnet":
                return self._listnet_loss(scores, errors)
            return self._listmle_loss(scores, errors)


    class CollapseRegulariser(nn.Module):
        """VICReg-style variance and covariance regularisation."""

        def __init__(
            self,
            variance_weight: float = 1.0,
            covariance_weight: float = 1.0,
            gamma: float = 1.0,
            epsilon: float = 1e-4,
        ) -> None:
            super().__init__()
            if variance_weight < 0 or covariance_weight < 0:
                raise ValueError("regularisation weights must be non-negative")
            if gamma < 0:
                raise ValueError("gamma must be non-negative")
            if epsilon <= 0:
                raise ValueError("epsilon must be positive")
            self.variance_weight = float(variance_weight)
            self.covariance_weight = float(covariance_weight)
            self.gamma = float(gamma)
            self.epsilon = float(epsilon)

        def variance_loss(self, z: Tensor) -> Tensor:
            if z.ndim != 2:
                raise ValueError("z must have shape (batch, embedding_dim)")
            if z.shape[0] < 2:
                return z.new_zeros(())
            std = torch.sqrt(z.var(dim=0, unbiased=False) + self.epsilon)
            return torch.relu(self.gamma - std).mean()

        def covariance_loss(self, z: Tensor) -> Tensor:
            if z.ndim != 2:
                raise ValueError("z must have shape (batch, embedding_dim)")
            if z.shape[0] < 2 or z.shape[1] < 2:
                return z.new_zeros(())
            centred = z - z.mean(dim=0, keepdim=True)
            covariance = (centred.T @ centred) / (z.shape[0] - 1)
            off_diagonal = covariance - torch.diag(torch.diag(covariance))
            return (off_diagonal * off_diagonal).sum() / z.shape[1]

        def forward(self, z: Tensor) -> Tensor:
            return (
                self.variance_weight * self.variance_loss(z)
                + self.covariance_weight * self.covariance_loss(z)
            )


    class TotalLoss(nn.Module):
        """Combine noise consistency, pose ranking, and optional collapse regularisation."""

        def __init__(
            self,
            noise_weight: float | Mapping[str, Any] = 1.0,
            ranking_weight: float = 1.0,
            collapse_weight: float = 0.0,
            collapse_enabled: bool = False,
            tol: float = 0.0,
            margin: float = 0.2,
            tol_ref: float | None = None,
            ranking_mode: str = "pairwise",
            temperature: float = 1.0,
            variance_weight: float = 1.0,
            covariance_weight: float = 1.0,
            collapse_gamma: float = 1.0,
            ranking_loss: nn.Module | None = None,
            noise_loss: nn.Module | None = None,
            collapse_regulariser: nn.Module | None = None,
        ) -> None:
            super().__init__()
            if isinstance(noise_weight, Mapping):
                config = dict(noise_weight)
                noise_weight = float(config.get("noise_weight", config.get("noise_consistency_weight", 1.0)))
                ranking_weight = float(config.get("ranking_weight", config.get("pose_ranking_weight", ranking_weight)))
                collapse_weight = float(config.get("collapse_weight", config.get("collapse_regulariser_weight", collapse_weight)))
                collapse_enabled = bool(config.get("collapse_enabled", config.get("collapse_active", collapse_enabled)))
                tol = float(config.get("tol", config.get("pose_tolerance", tol)))
                margin = float(config.get("margin", config.get("ranking_margin", margin)))
                tol_ref = config.get("tol_ref", config.get("tolerance_reference", tol_ref))
                if tol_ref is not None:
                    tol_ref = float(tol_ref)
                ranking_mode = str(config.get("ranking_mode", config.get("ranking_method", ranking_mode)))
                temperature = float(config.get("ranking_temperature", config.get("temperature", temperature)))
                variance_weight = float(config.get("variance_weight", variance_weight))
                covariance_weight = float(config.get("covariance_weight", covariance_weight))
                collapse_gamma = float(config.get("collapse_gamma", collapse_gamma))
            if any(weight < 0 for weight in (noise_weight, ranking_weight, collapse_weight)):
                raise ValueError("loss weights must be non-negative")
            self.noise_weight = float(noise_weight)
            self.ranking_weight = float(ranking_weight)
            self.collapse_weight = float(collapse_weight)
            self.collapse_enabled = bool(collapse_enabled)
            self.noise_loss = noise_loss or NoiseConsistencyLoss(margin=margin)
            self.ranking_loss = ranking_loss or PoseRankingLoss(
                tol=tol,
                margin=margin,
                tol_ref=tol_ref,
                mode=ranking_mode,
                temperature=temperature,
            )
            self.collapse_regulariser = collapse_regulariser or CollapseRegulariser(
                variance_weight=variance_weight,
                covariance_weight=covariance_weight,
                gamma=collapse_gamma,
            )

        def forward(
            self,
            z_a: Tensor | None = None,
            z_b: Tensor | None = None,
            z_neg: Tensor | None = None,
            scores: Tensor | None = None,
            error_scalars: Tensor | None = None,
            collapse_z: Tensor | None = None,
            z: Tensor | None = None,
            tol: float | None = None,
            margin: float | None = None,
        ) -> dict[str, Tensor]:
            term_noise = z_a.new_zeros(()) if z_a is not None else torch.zeros(())
            if z_a is not None and z_b is not None:
                term_noise = self.noise_loss(z_a, z_b, z_neg=z_neg)

            term_ranking = torch.zeros((), device=term_noise.device)
            if scores is not None:
                term_ranking = term_ranking.to(device=scores.device)
            if scores is not None and error_scalars is not None:
                term_ranking = self.ranking_loss(scores, error_scalars, tol=tol, margin=margin)

            collapse_input = collapse_z if collapse_z is not None else z
            term_collapse = torch.zeros((), device=term_noise.device)
            if collapse_input is not None:
                term_collapse = term_collapse.to(device=collapse_input.device)
            if self.collapse_enabled and self.collapse_weight > 0 and collapse_input is not None:
                term_collapse = self.collapse_regulariser(collapse_input)

            total = (
                self.noise_weight * term_noise
                + self.ranking_weight * term_ranking
                + self.collapse_weight * term_collapse
            )
            return {
                "noise_consistency": term_noise,
                "pose_ranking": term_ranking,
                "collapse_regulariser": term_collapse,
                "total": total,
            }

else:

    class NoiseConsistencyLoss(_LossFallback):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            self._require_torch()

    class PoseRankingLoss(_LossFallback):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            self._require_torch()

    class CollapseRegulariser(_LossFallback):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            self._require_torch()

    class TotalLoss(_LossFallback):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            self._require_torch()


__all__ = [
    "NoiseConsistencyLoss",
    "PoseRankingLoss",
    "CollapseRegulariser",
    "TotalLoss",
]
