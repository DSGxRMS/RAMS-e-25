"""Siamese reference/candidate ranking model."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

try:
    import torch
    from torch import Tensor, nn
except (ImportError, OSError, RuntimeError, SyntaxError):
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[assignment,misc]
    nn = None  # type: ignore[assignment]


class SiameseRanker:
    """Fallback ranker requiring PyTorch."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise ImportError("PyTorch is required for SiameseRanker")


if torch is not None and nn is not None:

    class SiameseRanker(nn.Module):
        """Encode a reference and independent candidates, then score cosine pairs."""

        def __init__(
            self,
            encoder: Any,
            score_head: Any = None,
            *,
            num_hypotheses: int = 5,
            embedding_dim: int | None = None,
            mlp_hidden_dim: int | None = None,
            dropout: float = 0.0,
            similarity: str = "cosine",
        ) -> None:
            super().__init__()
            if encoder is None:
                raise ValueError("encoder must be provided")
            if num_hypotheses < 1:
                raise ValueError("num_hypotheses must be positive")
            if similarity not in {"cosine", "mlp"}:
                raise ValueError("similarity must be cosine or mlp")
            if dropout < 0 or dropout > 1:
                raise ValueError("dropout must be between 0 and 1")

            self.encoder = encoder
            self.num_hypotheses = int(num_hypotheses)
            self.similarity = similarity
            self.z_ref: Tensor | None = None
            self.z_hyp: Tensor | None = None

            if score_head is not None:
                self.score_head = score_head
                self.similarity = "head"
            elif similarity == "mlp":
                channels = (
                    int(embedding_dim)
                    if embedding_dim is not None
                    else int(getattr(encoder, "embedding_dim", 128))
                )
                hidden = int(mlp_hidden_dim or channels)
                self.score_head = nn.Sequential(
                    nn.Linear(2 * channels, hidden),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden, 1),
                )
                self.similarity = "mlp"
            else:
                self.score_head = None

        def encode(self, graph: Any) -> Tensor:
            embedding = self.encoder(graph)
            if not hasattr(embedding, "ndim"):
                raise TypeError("encoder must return a torch Tensor")
            if embedding.ndim == 1:
                embedding = embedding.unsqueeze(0)
            if embedding.ndim != 2:
                raise ValueError("encoder output must have shape (batch, embedding_dim)")
            return torch.nn.functional.normalize(embedding, p=2, dim=-1)

        def _cosine_scores(
            self,
            z_ref: Tensor,
            z_hyp: Tensor,
        ) -> Tensor:
            z_ref_expanded = z_ref.unsqueeze(1)
            z_hyp_expanded = z_hyp
            if z_ref_expanded.shape[0] != z_hyp_expanded.shape[0]:
                raise ValueError("reference and hypothesis batch sizes must match")
            if z_ref_expanded.shape[2] != z_hyp_expanded.shape[2]:
                raise ValueError("reference and hypothesis embedding dimensions must match")
            return torch.sum(
                z_ref_expanded * z_hyp_expanded,
                dim=-1,
            )

        def _mlp_scores(
            self,
            z_ref: Tensor,
            z_hyp: Tensor,
        ) -> Tensor:
            batch_size, hypothesis_count, embedding_dim = z_hyp.shape
            ref = z_ref.unsqueeze(1).expand(batch_size, hypothesis_count, embedding_dim)
            pair_features = torch.cat(
                (
                    torch.abs(ref - z_hyp),
                    ref * z_hyp,
                ),
                dim=-1,
            )
            scores = self.score_head(pair_features)
            if scores.ndim == 3:
                scores = scores.squeeze(-1)
            elif scores.ndim == 2:
                scores = scores
            else:
                scores = scores.reshape(batch_size, hypothesis_count)
            return scores

        def forward(
            self,
            ref_batch: Any,
            hyp_batches: Sequence[Any] | Any,
        ) -> Tensor:
            z_ref = self.encode(ref_batch)

            if isinstance(hyp_batches, (list, tuple)):
                hypotheses = list(hyp_batches)
            else:
                if isinstance(hyp_batches, dict):
                    hypotheses = [
                        value
                        for key, value in sorted(hyp_batches.items())
                        if str(key).startswith("hyp")
                    ]
                else:
                    try:
                        hypotheses = list(hyp_batches)
                    except TypeError:
                        hypotheses = [hyp_batches]

            if len(hypotheses) != self.num_hypotheses:
                raise ValueError(
                    f"expected {self.num_hypotheses} hypothesis batches, got {len(hypotheses)}"
                )

            z_hypotheses = [self.encode(hypothesis) for hypothesis in hypotheses]
            batch_size = len(z_ref)
            if any(len(z_hypothesis) != batch_size for z_hypothesis in z_hypotheses):
                raise ValueError("reference and hypothesis batches must have equal batch size")
            z_hyp = torch.stack(z_hypotheses, dim=1)

            self.z_ref = z_ref.detach()
            self.z_hyp = z_hyp.detach()

            if self.similarity == "mlp":
                scores = self._mlp_scores(z_ref, z_hyp)
            else:
                scores = self._cosine_scores(z_ref, z_hyp)
                if self.similarity == "head" and self.score_head is not None:
                    batch_size, hypothesis_count, embedding_dim = z_hyp.shape
                    reference = z_ref.unsqueeze(1).expand(
                        batch_size,
                        hypothesis_count,
                        embedding_dim,
                    )
                    pair_features = torch.cat(
                        (
                            torch.abs(reference - z_hyp),
                            reference * z_hyp,
                        ),
                        dim=-1,
                    )
                    scores = self.score_head(pair_features).reshape(
                        batch_size,
                        hypothesis_count,
                    )
            if scores.shape != (batch_size, self.num_hypotheses):
                raise RuntimeError(
                    "SiameseRanker score shape must be "
                    f"(batch, {self.num_hypotheses})"
                )
            return scores

        def rank(
            self,
            ref_batch: Any,
            hyp_batches: Sequence[Any] | Any,
        ) -> Tensor:
            scores = self.forward(ref_batch, hyp_batches)
            return torch.argsort(scores, dim=1, descending=True)


__all__ = ["SiameseRanker"]