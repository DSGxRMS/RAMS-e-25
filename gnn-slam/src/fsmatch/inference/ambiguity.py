"""Ambiguity metadata for hypothesis rankings."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


@dataclass
class Ambiguity:
    """Whether the winning hypothesis is separated enough to be trusted."""

    ambiguous: bool = False
    margin_to_next: float = 0.0
    threshold: float = 0.05
    tied: bool = False
    top_hypothesis_id: int | str | None = None
    top_two_hypothesis_ids: list[int | str] = field(default_factory=list)
    near_tie: bool = False
    no_good_match: bool = False
    tau_margin: float | None = None
    tau_abs: float | None = None
    score_std: float = 0.0
    per_hypothesis_score_std: list[float] = field(default_factory=list)
    n_seeds: int = 1

    def __post_init__(self) -> None:
        if self.near_tie or self.no_good_match:
            self.ambiguous = True
        if self.tau_margin is None:
            self.tau_margin = float(self.threshold)

    @property
    def is_ambiguous(self) -> bool:
        return bool(self.ambiguous)

    @is_ambiguous.setter
    def is_ambiguous(self, value: bool) -> None:
        self.ambiguous = bool(value)

    @property
    def margin(self) -> float:
        return float(self.margin_to_next)

    @property
    def top_margin(self) -> float:
        return float(self.margin_to_next)


class AmbiguityDetector:
    """Fit ambiguity thresholds on validation data and classify a ranking."""

    def __init__(
        self,
        tau_abs: float | None = None,
        tau_margin: float | None = None,
        *,
        abs_percentile: float = 10.0,
        margin_percentile: float = 95.0,
        n_seeds: int = 1,
        **kwargs: Any,
    ) -> None:
        if abs_percentile == 10.0:
            abs_percentile = float(
                kwargs.pop(
                    "low_percentile",
                    kwargs.pop(
                        "tau_abs_percentile",
                        kwargs.pop("true_match_percentile", 10.0),
                    ),
                )
            )
        if margin_percentile == 95.0:
            margin_percentile = float(
                kwargs.pop(
                    "high_percentile",
                    kwargs.pop(
                        "tau_margin_percentile",
                        kwargs.pop("jitter_percentile", 95.0),
                    ),
                )
            )
        if abs_percentile < 0 or abs_percentile > 100:
            raise ValueError("abs_percentile must be between 0 and 100")
        if margin_percentile < 0 or margin_percentile > 100:
            raise ValueError("margin_percentile must be between 0 and 100")
        if n_seeds < 1:
            raise ValueError("n_seeds must be positive")

        if tau_abs is None:
            tau_abs = kwargs.pop("absolute_threshold", None)
        if tau_margin is None:
            tau_margin = kwargs.pop("margin_threshold", None)
        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            raise TypeError(f"unexpected AmbiguityDetector arguments: {unexpected}")

        self.tau_abs = None if tau_abs is None else float(tau_abs)
        self.tau_margin = None if tau_margin is None else float(tau_margin)
        self.abs_percentile = float(abs_percentile)
        self.margin_percentile = float(margin_percentile)
        self.n_seeds = int(n_seeds)
        self.is_fitted = False

    @staticmethod
    def _finite_scores(values: Any, name: str) -> np.ndarray:
        array = np.asarray(values, dtype=np.float64)
        if array.ndim == 0:
            array = array.reshape(1)
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must contain only finite values")
        return array

    def _fit_arrays(
        self,
        validation: Any,
        true_match_scores: Any | None,
        margin_jitter: Any | None,
        noise_scores: Any | None,
        sampling_seed_scores: Any | None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        true_scores: np.ndarray | None = None
        margins: np.ndarray | None = None

        if (
            validation is not None
            and not isinstance(validation, Mapping)
            and isinstance(validation, (list, tuple, np.ndarray))
        ):
            validation_array = np.asarray(validation)
            if validation_array.ndim == 1:
                true_scores = self._finite_scores(
                    validation,
                    "validation_true_scores",
                ).reshape(-1)

        if true_match_scores is not None:
            true_scores = self._finite_scores(
                true_match_scores,
                "true_match_scores",
            ).reshape(-1)
        elif noise_scores is not None:
            true_scores = self._finite_scores(
                noise_scores,
                "noise_scores",
            ).reshape(-1)

        if margin_jitter is not None:
            margins = self._finite_scores(
                margin_jitter,
                "margin_jitter",
            ).reshape(-1)
        elif sampling_seed_scores is not None:
            margins = self._seed_margins(sampling_seed_scores)
        elif noise_scores is not None:
            noise_array = self._finite_scores(
                noise_scores,
                "noise_scores",
            )
            margins = noise_array.reshape(-1)

        if validation is not None:
            if isinstance(validation, Mapping):
                if true_scores is None:
                    for key in (
                        "true_match_scores",
                        "true_scores",
                        "noise_only_true_scores",
                        "noise_only_match_scores",
                        "validation_true_scores",
                        "noise_scores",
                        "match_scores",
                    ):
                        if key in validation:
                            true_scores = self._finite_scores(
                                validation[key],
                                key,
                            ).reshape(-1)
                            break
                if margins is None:
                    for key in (
                        "margin_jitter",
                        "margin_scores",
                        "noise_margin_scores",
                        "seed_margins",
                        "seed_margin_scores",
                    ):
                        if key in validation:
                            margins = self._finite_scores(
                                validation[key],
                                key,
                            ).reshape(-1)
                            break
                    if "sampling_seed_scores" in validation:
                        margins = self._seed_margins(
                            validation["sampling_seed_scores"]
                        )
                    elif "seed_scores" in validation:
                        margins = self._seed_margins(
                            validation["seed_scores"]
                        )
            elif isinstance(validation, Sequence) and not isinstance(
                validation,
                (str, bytes),
            ):
                array = np.asarray(validation)
                if array.dtype == object:
                    records = list(validation)
                    extracted_true: list[float] = []
                    extracted_margins: list[float] = []
                    for record in records:
                        if isinstance(record, Mapping):
                            scores = record.get("scores")
                            true_index = record.get("true_index")
                            if scores is not None:
                                score_array = self._finite_scores(
                                    scores,
                                    "scores",
                                ).reshape(-1)
                                if len(score_array) >= 2:
                                    order = np.argsort(score_array)[::-1]
                                    extracted_margins.append(
                                        float(score_array[order[0]] - score_array[order[1]])
                                    )
                                if true_index is not None:
                                    extracted_true.append(
                                        float(score_array[int(true_index)])
                                    )
                            for key in (
                                "margin_jitter",
                                "margin",
                                "noise_margin",
                            ):
                                if key in record:
                                    extracted_margins.append(
                                        float(record[key])
                                    )
                    if true_scores is None and extracted_true:
                        true_scores = np.asarray(extracted_true, dtype=np.float64)
                    if margins is None and extracted_margins:
                        margins = np.asarray(
                            extracted_margins,
                            dtype=np.float64,
                        )
                elif array.ndim == 2:
                    if array.shape[1] >= 2:
                        order = np.argsort(array, axis=1)[:, ::-1]
                        margins = (
                            np.take_along_axis(
                                array,
                                order,
                                axis=1,
                            )[:, 0]
                            - np.take_along_axis(
                                array,
                                order,
                                axis=1,
                            )[:, 1]
                        )

        return true_scores, margins

    @staticmethod
    def _seed_margins(seed_scores: Any) -> np.ndarray:
        array = AmbiguityDetector._finite_scores(
            seed_scores,
            "sampling_seed_scores",
        )
        if array.ndim == 1:
            return np.abs(np.diff(array)).reshape(-1)
        if array.ndim != 2:
            raise ValueError("sampling_seed_scores must be a 1-D or 2-D array")
        if array.shape[1] < 2:
            raise ValueError("sampling_seed_scores must contain at least two hypotheses")

        margins = []
        for seed_row in array:
            order = np.argsort(seed_row)[::-1]
            margins.append(float(seed_row[order[0]] - seed_row[order[1]]))
        return np.asarray(margins, dtype=np.float64)

    def fit(
        self,
        validation: Any = None,
        margin_jitter: Any | None = None,
        *,
        true_match_scores: Any | None = None,
        noise_scores: Any | None = None,
        sampling_seed_scores: Any | None = None,
        seed_scores: Any | None = None,
        noise_margin_scores: Any | None = None,
        noise_margin_jitter: Any | None = None,
    ) -> "AmbiguityDetector":
        """Fit thresholds from the validation split."""

        if sampling_seed_scores is None:
            sampling_seed_scores = seed_scores
        if margin_jitter is None:
            margin_jitter = noise_margin_scores
        if margin_jitter is None:
            margin_jitter = noise_margin_jitter

        true_scores, margins = self._fit_arrays(
            validation,
            true_match_scores,
            margin_jitter,
            noise_scores,
            sampling_seed_scores,
        )

        if self.tau_abs is None:
            if true_scores is None or len(true_scores) == 0:
                raise ValueError(
                    "tau_abs is not provided; fit requires true-match or noise-only scores"
                )
            self.tau_abs = float(
                np.percentile(true_scores, self.abs_percentile)
            )
        if self.tau_margin is None:
            if margins is None or len(margins) == 0:
                raise ValueError(
                    "tau_margin is not provided; fit requires noise-induced margin jitter"
                )
            self.tau_margin = float(
                np.percentile(margins, self.margin_percentile)
            )

        self.is_fitted = True
        return self

    def detect(
        self,
        scores: Any,
        seed_scores: Any | None = None,
        *,
        n_seeds: int | None = None,
        scores_by_seed: Any | None = None,
        sampling_seed_scores: Any | None = None,
    ) -> Ambiguity:
        """Detect near-ties and no-good-match cases for one ranking."""

        if seed_scores is None:
            seed_scores = scores_by_seed
        if seed_scores is None:
            seed_scores = sampling_seed_scores

        if not self.is_fitted and (
            self.tau_abs is None or self.tau_margin is None
        ):
            raise RuntimeError(
                "AmbiguityDetector must be fitted or initialized with both thresholds"
            )

        score_array = self._finite_scores(scores, "scores").reshape(-1)
        if len(score_array) < 2:
            raise ValueError("scores must contain at least two hypotheses")
        order = np.argsort(score_array, kind="stable")[::-1]
        top_score = float(score_array[order[0]])
        margin_to_next = float(top_score - score_array[order[1]])

        tau_abs = 0.0 if self.tau_abs is None else float(self.tau_abs)
        tau_margin = 0.0 if self.tau_margin is None else float(self.tau_margin)
        near_tie = bool(margin_to_next < tau_margin)
        no_good_match = bool(top_score < tau_abs)

        seed_std = 0.0
        per_seed_std: list[float] = []
        seed_count = int(n_seeds if n_seeds is not None else self.n_seeds)
        if seed_scores is not None:
            seed_array = self._finite_scores(
                seed_scores,
                "seed_scores",
            )
            if seed_array.ndim == 1:
                seed_count = max(seed_count, len(seed_array))
                seed_std = float(np.std(seed_array, ddof=0))
            else:
                if seed_array.ndim != 2:
                    raise ValueError("seed_scores must be a 1-D or 2-D array")
                if seed_array.shape[1] != len(score_array):
                    raise ValueError(
                        "seed_scores hypothesis count must match scores"
                    )
                per_seed_std = [
                    float(value)
                    for value in np.std(seed_array, axis=0, ddof=0)
                ]
                seed_count = max(seed_count, len(seed_array))
                if len(seed_array):
                    seed_best = np.max(seed_array, axis=1)
                    seed_std = float(np.std(seed_best, ddof=0))

        ambiguity = Ambiguity(
            ambiguous=bool(near_tie or no_good_match),
            margin_to_next=margin_to_next,
            threshold=tau_margin,
            tied=near_tie,
            top_hypothesis_id=int(order[0]),
            top_two_hypothesis_ids=[
                int(order[0]),
                int(order[1]),
            ],
            near_tie=near_tie,
            no_good_match=no_good_match,
            tau_margin=tau_margin,
            tau_abs=tau_abs,
            score_std=seed_std,
            per_hypothesis_score_std=per_seed_std,
            n_seeds=max(seed_count, 1),
        )
        if no_good_match:
            ambiguity.ambiguous = True
        return ambiguity

    predict = detect
    check = detect
    fit_thresholds = fit


# A few descriptive aliases make the public inference API tolerant of callers
# that use result/metadata naming from older integrations.
AmbiguityResult = Ambiguity
AmbiguityInfo = Ambiguity

__all__ = [
    "Ambiguity",
    "AmbiguityDetector",
    "AmbiguityResult",
    "AmbiguityInfo",
]