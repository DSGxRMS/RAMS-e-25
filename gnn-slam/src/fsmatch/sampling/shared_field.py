"""Frozen coupled-thinning stochastic fields for scene sampling."""

from __future__ import annotations

import hashlib
import inspect
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class SharedField:
    """A homogeneous Poisson field frozen with independent uniform marks."""

    points: NDArray[np.float64]
    marks: NDArray[np.float64]
    seed: int
    domain: tuple[float, float, float, float]
    lambda_max: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "points", np.asarray(self.points, dtype=np.float64).reshape(-1, 2))
        object.__setattr__(self, "marks", np.asarray(self.marks, dtype=np.float64).reshape(-1))
        if len(self.points) != len(self.marks):
            raise ValueError("points and marks must have the same length")
        if np.any((self.marks <= 0.0) | (self.marks >= 1.0)):
            raise ValueError("marks must be strictly between zero and one")
        if self.lambda_max <= 0:
            raise ValueError("lambda_max must be positive")

    @classmethod
    def create(
        cls,
        domain: Mapping[str, float] | tuple[float, float, float, float] | tuple[tuple[float, float], tuple[float, float]],
        base_rate: float,
        rng: np.random.Generator,
    ) -> "SharedField":
        """Draw a homogeneous Poisson process and freeze points and marks."""

        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        bounds = _normalise_domain(domain)
        xmin, xmax, ymin, ymax = bounds
        if xmax <= xmin or ymax <= ymin:
            raise ValueError("Domain bounds must define a positive area")

        lambda_max = float(base_rate)
        if lambda_max <= 0:
            raise ValueError("base_rate/lambda_max must be positive")

        state = repr(rng.bit_generator.state).encode("utf-8")
        seed_material = hashlib.sha256(
            state + b":shared-field:" + repr(bounds).encode("ascii")
        ).digest()
        seed = int.from_bytes(seed_material[:8], "big", signed=False)

        area = (xmax - xmin) * (ymax - ymin)
        count = int(rng.poisson(lambda_max * area))
        if count:
            xs = rng.uniform(xmin, xmax, size=count)
            ys = rng.uniform(ymin, ymax, size=count)
            points = np.column_stack((xs, ys))
            marks = rng.uniform(np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0), size=count)
        else:
            points = np.empty((0, 2), dtype=np.float64)
            marks = np.empty((0,), dtype=np.float64)

        return cls(
            points=points,
            marks=marks,
            seed=seed,
            domain=bounds,
            lambda_max=lambda_max,
        )

    def realise(
        self,
        density_fn: Callable[..., ArrayLike],
        cones: ArrayLike | None = None,
        vehicle: ArrayLike | None = None,
        lambda_bg: float = 0.0,
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """Coupled-thin the frozen field for a particular graph."""

        if lambda_bg < 0:
            raise ValueError("lambda_bg must be non-negative")

        if cones is None:
            cones_array = np.empty((0, 2), dtype=np.float64)
        else:
            cones_array = np.asarray(cones, dtype=np.float64).reshape(-1, 2)
        if vehicle is None:
            vehicle_array = np.zeros(2, dtype=np.float64)
        else:
            vehicle_array = np.asarray(vehicle, dtype=np.float64).reshape(-1)
            if vehicle_array.size != 2:
                raise ValueError("vehicle must contain (x, y)")

        values = _evaluate_density(
            density_fn=density_fn,
            points=self.points,
            cones=cones_array,
            vehicle=vehicle_array,
        )
        densities = np.asarray(values, dtype=np.float64).reshape(-1)
        if len(densities) != len(self.points):
            raise ValueError("density_fn must return one density per point")
        if not np.all(np.isfinite(densities)):
            raise ValueError("density_fn returned a non-finite density")

        effective = np.maximum(densities, float(lambda_bg))
        effective = np.clip(effective, 0.0, self.lambda_max)
        keep_mask = self.marks < effective / self.lambda_max
        return self.points[keep_mask].copy(), keep_mask

    def field_hash(self) -> str:
        """Return a deterministic hash of points and marks."""

        canonical_points = np.ascontiguousarray(self.points, dtype="<f8")
        canonical_marks = np.ascontiguousarray(self.marks, dtype="<f8")
        domain = np.asarray(self.domain, dtype="<f8")
        digest = hashlib.sha256()
        digest.update(b"shared-field-v1")
        digest.update(self.seed.to_bytes(8, "big", signed=False))
        digest.update(domain.tobytes())
        digest.update(np.asarray([self.lambda_max], dtype="<f8").tobytes())
        digest.update(canonical_points.tobytes())
        digest.update(canonical_marks.tobytes())
        return digest.hexdigest()


def _normalise_domain(
    domain: Mapping[str, float]
    | tuple[float, float, float, float]
    | tuple[tuple[float, float], tuple[float, float]],
) -> tuple[float, float, float, float]:
    if isinstance(domain, Mapping):
        if "xmin" in domain or "ymin" in domain:
            xmin = float(domain.get("xmin", domain.get("x_min")))
            xmax = float(domain.get("xmax", domain.get("x_max")))
            ymin = float(domain.get("ymin", domain.get("y_min")))
            ymax = float(domain.get("ymax", domain.get("y_max")))
        else:
            x = domain.get("x", domain.get("x_range"))
            y = domain.get("y", domain.get("y_range"))
            if not isinstance(x, tuple) or not isinstance(y, tuple):
                raise ValueError("Domain mapping must contain bounds")
            xmin, xmax = map(float, x)
            ymin, ymax = map(float, y)
    else:
        if len(domain) == 4:
            xmin, xmax, ymin, ymax = map(float, domain)
        elif len(domain) == 2:
            (xmin, xmax), (ymin, ymax) = domain
        else:
            raise ValueError("Domain must contain x and y bounds")
    if not np.all(np.isfinite([xmin, xmax, ymin, ymax])):
        raise ValueError("Domain bounds must be finite")
    return xmin, xmax, ymin, ymax


def _evaluate_density(
    density_fn: Callable[..., ArrayLike],
    points: NDArray[np.float64],
    cones: NDArray[np.float64],
    vehicle: NDArray[np.float64],
) -> ArrayLike:
    if not callable(density_fn):
        raise TypeError("density_fn must be callable")
    try:
        signature = inspect.signature(density_fn)
        positional_count = sum(
            parameter.kind
            in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
            for parameter in signature.parameters.values()
        )
    except (TypeError, ValueError):
        positional_count = 1

    if positional_count >= 3:
        return density_fn(points, cones, vehicle)
    if positional_count == 2:
        return density_fn(points, cones)
    return density_fn(points)


__all__ = ["SharedField"]