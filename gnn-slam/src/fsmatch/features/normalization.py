"""Training-only robust normalization for extracted feature matrices."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray


EPSILON = 1e-12


def _normalise_matrix(
    values: Any,
    *,
    expected_features: int | None = None,
) -> NDArray[np.float64]:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    if matrix.ndim != 2:
        raise ValueError("feature matrix must be two-dimensional")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("feature matrix must not contain NaN or infinity")
    if expected_features is not None and matrix.shape[1] != expected_features:
        raise ValueError("feature matrix column count does not match the fitted scaler")
    return matrix


def _normalise_domain_half_width(
    domain_half_width: Any,
) -> tuple[float | None, float | None]:
    if domain_half_width is None:
        return None, None
    if isinstance(domain_half_width, Mapping):
        if "xmin" in domain_half_width or "x_min" in domain_half_width:
            xmin = float(domain_half_width.get("xmin", domain_half_width.get("x_min")))
            xmax = float(domain_half_width.get("xmax", domain_half_width.get("x_max")))
            ymin = float(domain_half_width.get("ymin", domain_half_width.get("y_min")))
            ymax = float(domain_half_width.get("ymax", domain_half_width.get("y_max")))
            return (
                (xmax - xmin) / 2.0 if xmax > xmin else None,
                (ymax - ymin) / 2.0 if ymax > ymin else None,
            )
        x = domain_half_width.get("x", domain_half_width.get("x_half_width"))
        y = domain_half_width.get("y", domain_half_width.get("y_half_width"))
        return (float(x) if x is not None else None, float(y) if y is not None else None)

    if isinstance(domain_half_width, (tuple, list, np.ndarray)):
        values = list(domain_half_width)
        if len(values) == 4:
            xmin, ymin, xmax, ymax = map(float, values)
            return (
                (xmax - xmin) / 2.0 if xmax > xmin else None,
                (ymax - ymin) / 2.0 if ymax > ymin else None,
            )
        if len(values) == 2:
            return tuple(map(float, values))
    scalar = float(domain_half_width)
    return scalar, scalar


class RobustScaler:
    """Median/IQR scaler with physical scaling for coordinate features.

    Fit only on training data, then transform held-out matrices. Near-constant
    columns are passed through by default and may optionally be dropped.
    """

    def __init__(
        self,
        *,
        epsilon: float = EPSILON,
        quantile_range: tuple[float, float] = (25.0, 75.0),
        domain_half_width: Any = None,
        feature_names: Sequence[str] | None = None,
        drop: bool = False,
        drop_near_constant: bool | None = None,
    ) -> None:
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        if (
            len(quantile_range) != 2
            or quantile_range[0] < 0
            or quantile_range[1] > 100
            or quantile_range[0] >= quantile_range[1]
        ):
            raise ValueError("quantile_range must contain increasing values within [0, 100]")
        self.epsilon = float(epsilon)
        self.quantile_range = (float(quantile_range[0]), float(quantile_range[1]))
        self.domain_half_width = domain_half_width
        self.feature_names = (
            None if feature_names is None else [str(name) for name in feature_names]
        )
        if drop_near_constant is not None:
            drop = bool(drop_near_constant)
        self.drop = bool(drop)
        self._x_half_width, self._y_half_width = _normalise_domain_half_width(
            domain_half_width
        )
        self.center_: NDArray[np.float64] | None = None
        self.scale_: NDArray[np.float64] | None = None
        self.std_: NDArray[np.float64] | None = None
        self.dropped_: NDArray[np.bool_] | None = None
        self.feature_names_in_: list[str] | None = (
            None if feature_names is None else list(feature_names)
        )
        self.n_features_in_: int | None = None

    @property
    def is_fitted(self) -> bool:
        return self.center_ is not None and self.scale_ is not None

    @property
    def dropped_features(self) -> list[str]:
        if self.feature_names_in_ is None or self.dropped_ is None:
            return []
        return [
            str(name)
            for name, dropped in zip(self.feature_names_in_, self.dropped_)
            if dropped
        ]

    @property
    def kept_features(self) -> list[str]:
        if self.feature_names_in_ is None or self.dropped_ is None:
            return []
        return [
            str(name)
            for name, dropped in zip(self.feature_names_in_, self.dropped_)
            if not dropped
        ]

    def _physical_scale(self, column: int) -> float | None:
        if self.feature_names_in_ is None:
            return None
        name = str(self.feature_names_in_[column]).lower()
        if name in {"x", "dx"} or name.endswith("_x"):
            return self._x_half_width
        if name in {"y", "dy"} or name.endswith("_y"):
            return self._y_half_width
        if name in {
            "range",
            "length",
            "neighbour_distance_mean",
            "neighbour_distance_std",
            "neighbour_distance_min",
        }:
            if self._x_half_width is not None:
                return self._x_half_width
            return self._y_half_width
        return None

    def fit(
        self,
        values: Any,
        mask: Any = None,
        y: Any = None,
        feature_names: Sequence[str] | None = None,
    ) -> "RobustScaler":
        del y
        matrix = _normalise_matrix(values)
        row_count, column_count = matrix.shape
        if row_count == 0:
            raise ValueError("cannot fit RobustScaler on an empty training split")
        if feature_names is not None:
            self.feature_names = [str(name) for name in feature_names]
        if self.feature_names is not None and len(self.feature_names) != column_count:
            raise ValueError("feature_names length must match the feature matrix")
        if self.feature_names is not None:
            self.feature_names_in_ = list(self.feature_names)
        if self.feature_names_in_ is None:
            self.feature_names_in_ = [f"feature_{index}" for index in range(column_count)]

        if mask is None:
            valid = np.ones_like(matrix, dtype=bool)
        else:
            mask_array = np.asarray(mask)
            if mask_array.shape == (row_count,) and column_count > 1:
                valid = np.broadcast_to(mask_array[:, None], matrix.shape)
            elif mask_array.shape != matrix.shape:
                raise ValueError("mask must have shape (n_samples,) or the feature matrix shape")
            else:
                valid = mask_array.astype(bool)

        center = np.zeros(column_count, dtype=np.float64)
        scale = np.ones(column_count, dtype=np.float64)
        std = np.zeros(column_count, dtype=np.float64)
        dropped = np.zeros(column_count, dtype=bool)
        lower, upper = self.quantile_range

        for column in range(column_count):
            observed = matrix[valid[:, column], column]
            if len(observed) == 0:
                dropped[column] = True
                continue
            std[column] = float(np.std(observed, ddof=0))
            if std[column] < self.epsilon:
                dropped[column] = True
                continue

            physical_scale = self._physical_scale(column)
            if physical_scale is not None:
                if not np.isfinite(physical_scale) or physical_scale <= 0:
                    raise ValueError("domain half-width values must be finite and positive")
                center[column] = 0.0
                scale[column] = physical_scale
                continue

            center[column] = float(np.median(observed))
            percentile = np.percentile(observed, [lower, upper])
            interquartile_range = float(percentile[1] - percentile[0])
            if interquartile_range > self.epsilon:
                scale[column] = interquartile_range
            elif std[column] > self.epsilon:
                scale[column] = std[column]

        self.center_ = center
        self.scale_ = scale
        self.std_ = std
        self.dropped_ = dropped
        self.n_features_in_ = column_count
        return self

    def transform(self, values: Any, mask: Any = None) -> NDArray[np.float64]:
        if not self.is_fitted:
            raise RuntimeError("RobustScaler must be fitted before transform")
        del mask
        matrix = _normalise_matrix(values, expected_features=self.n_features_in_)
        assert self.center_ is not None
        assert self.scale_ is not None
        assert self.dropped_ is not None
        transformed = (matrix - self.center_) / self.scale_
        if self.drop:
            transformed = transformed[:, ~self.dropped_]
        return np.nan_to_num(
            transformed,
            copy=False,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

    def fit_transform(
        self,
        values: Any,
        mask: Any = None,
        y: Any = None,
    ) -> NDArray[np.float64]:
        del y
        return self.fit(values, mask=mask).transform(values)

    def inverse_transform(self, values: Any) -> NDArray[np.float64]:
        if not self.is_fitted:
            raise RuntimeError("RobustScaler must be fitted before inverse_transform")
        assert self.center_ is not None
        assert self.scale_ is not None
        assert self.dropped_ is not None
        if self.drop:
            transformed = np.asarray(values, dtype=np.float64)
            if transformed.ndim == 1:
                transformed = transformed.reshape(-1, 1)
            expected = int(np.count_nonzero(~self.dropped_))
            if transformed.ndim != 2 or transformed.shape[1] != expected:
                raise ValueError("feature matrix column count does not match the transformed scaler")
            matrix = np.zeros((transformed.shape[0], self.n_features_in_ or 0), dtype=np.float64)
            matrix[:, ~self.dropped_] = transformed
            return matrix * self.scale_ + self.center_
        matrix = _normalise_matrix(values, expected_features=self.n_features_in_)
        return matrix * self.scale_ + self.center_


def normalize_features(
    train_values: Any,
    test_values: Any | None = None,
    *,
    feature_names: Sequence[str] | None = None,
    **kwargs: Any,
) -> tuple[NDArray[np.float64], Any]:
    """Fit on training features and optionally transform held-out features."""

    scaler = RobustScaler(feature_names=feature_names, **kwargs)
    train = scaler.fit_transform(train_values)
    if test_values is None:
        return train, scaler
    return train, scaler.transform(test_values)


normalise_features = normalize_features


__all__ = [
    "EPSILON",
    "RobustScaler",
    "normalize_features",
    "normalise_features",
]