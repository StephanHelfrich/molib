"""Base class of all scalarizations."""
from abc import ABC, abstractmethod
from typing import Optional, Tuple
import math

import numpy as np

__all__ = ["Scalarization"]


def _check_sense(sense: str) -> None:
    if sense not in ("min", "max"):
        raise ValueError(f"sense must be 'min' or 'max', got {sense!r}")


class Scalarization(ABC):
    """Single-objective substitute problem of a multiobjective optimization problem.

    The meaning of a scalarization depends on the optimization sense ("min" or "max") of the
    problem it is applied to. For example, ``WeightedSum(w)`` minimizes w^T f(x) for a
    minimization problem and maximizes w^T f(x) for a maximization problem. Hence, every
    method takes the sense of the problem as argument. Problems are never negated, so that
    multiplicative guarantees keep their meaning.

    Subclasses implement ``direction``, ``value`` and, if the scalarization has additional
    constraints, ``feasible``.
    """

    @abstractmethod
    def direction(self, sense: str) -> str:
        """Optimization direction ("min" or "max") of the scalarization for a problem with ``sense``."""

    @abstractmethod
    def value(self, Y, sense: str) -> np.ndarray:
        """Objective values of the scalarization for the images in the rows of Y."""

    def feasible(self, Y, sense: str) -> np.ndarray:
        """Feasibility of the images in the rows of Y with respect to additional constraints."""
        return np.ones(np.atleast_2d(Y).shape[0], dtype=bool)

    def validate(self, nr_obj: int) -> None:
        """Raise a ValueError if the parameters do not fit a problem with ``nr_obj`` objectives."""

    @classmethod
    def for_search_zone(cls, bound, reference_point, sense: str, **options) -> "Scalarization":
        """Scalarization that finds an image in a search zone or shows that the zone contains none.

        The search zone consists of all y with y < bound (minimization) or y > bound (maximization) in
        every component. Every optimal image of the returned scalarization has to lie in the search
        zone if the zone contains an image. Used by ``generic_upper_bound``; optional.

        Parameters
        ----------
        bound : array of shape (nr_obj,)
            Local upper bound (minimization) or local lower bound (maximization).
        reference_point : array of shape (nr_obj,)
            Point that is strictly better than all images in every component.
        sense : str
            "min" or "max".
        **options
            Further parameters of the scalarization.
        """
        raise NotImplementedError(f"{cls.__name__} cannot be used to explore search zones")

    # ------------------------------------------------------------------ bounds on the optimal value
    def optimal_value_bounds(self, value: float, guarantee, direction: str) -> Tuple[float, float]:
        """Interval that contains the optimal value if a solver with ``guarantee`` returns an image with ``value``.

        For minimization, it is [value, value] for an exact solver, [value - delta, value] for an additive
        guarantee, [value / alpha, value] for a multiplicative one, and (-inf, value] without a guarantee.
        """
        sign = 1.0 if direction == "min" else -1.0
        if guarantee.kind == "exact":
            bound = value
        elif guarantee.kind == "additive":
            bound = value - sign * guarantee.factor
        elif guarantee.kind == "multiplicative" and value >= 0:
            bound = value / guarantee.factor if direction == "min" else value * guarantee.factor
        else:
            bound = -sign * math.inf
        return (bound, value) if direction == "min" else (value, bound)

    def excludes(self, corner, bound: float, sense: str) -> bool:
        """True iff the bound on the optimal value proves that no image is strictly better than ``corner`` in
        every component (minimization: value(corner) <= bound). Requires that the value is strictly monotone."""
        if not self.feasible(corner, sense)[0]:
            return False
        value = float(self.value(corner, sense)[0])
        return value <= bound if self.direction(sense) == "min" else value >= bound

    def excluded_corner(self, corner, reference_point, bound: float, sense: str) -> np.ndarray:
        """Point c such that no image is strictly better than c in every component, as close to ``corner`` as the
        bound on the optimal value permits. Here, c lies on the segment from the reference point to
        ``corner``. Used to determine the error of a search zone."""
        corner, reference_point = np.asarray(corner, dtype=float), np.asarray(reference_point, dtype=float)
        if self.excludes(corner, bound, sense):
            return corner
        low, high = 0.0, 1.0
        for _ in range(50):
            mid = (low + high) / 2
            if self.excludes(reference_point + mid * (corner - reference_point), bound, sense):
                low = mid
            else:
                high = mid
        return reference_point + low * (corner - reference_point)

    # ------------------------------------------------------------------ helpers
    def is_better(self, a: float, b: float, sense: str, tol: float = 0.0) -> bool:
        """True iff value a is better than value b by more than tol."""
        return a < b - tol if self.direction(sense) == "min" else a > b + tol

    def best_index(self, Y, sense: str) -> Optional[int]:
        """Index of an optimal row of Y (enumeration), or None if no row is feasible.

        Ties are broken lexicographically with respect to the objectives (in the sense of the
        problem), so the selected image is nondominated among the optimal images.
        """
        _check_sense(sense)
        Y = np.atleast_2d(np.asarray(Y, dtype=float))
        candidates = np.flatnonzero(self.feasible(Y, sense))
        if len(candidates) == 0:
            return None
        values = self.value(Y[candidates], sense)
        oriented_values = values if self.direction(sense) == "min" else -values
        oriented_images = Y[candidates] if sense == "min" else -Y[candidates]
        keys = np.c_[oriented_values, oriented_images]
        idx = np.arange(len(candidates))
        for k in range(keys.shape[1]):
            col = keys[idx, k]
            idx = idx[col == col.min()]
            if len(idx) < 2:
                break
        return int(candidates[idx[0]])


def _as_vector(values, name: str) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    if v.ndim != 1:
        raise ValueError(f"{name} must be a vector")
    return v


def _check_length(v: np.ndarray, nr_obj: int, name: str) -> None:
    if len(v) != nr_obj:
        raise ValueError(f"{name} has length {len(v)}, but the problem has {nr_obj} objectives")


def _deviations(Y, reference_point: np.ndarray, sense: str) -> np.ndarray:
    """Y - r for minimization and r - Y for maximization (row-wise)."""
    _check_sense(sense)
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    return Y - reference_point if sense == "min" else reference_point - Y
