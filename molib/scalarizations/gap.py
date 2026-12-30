"""Gap problem of Papadimitriou and Yannakakis."""
import math

import numpy as np

from .base import Scalarization, _as_vector, _check_length, _check_sense

__all__ = ["Gap"]


class Gap(Scalarization):
    r"""Gap problem for a vector b > 0 of bounds (positive images are assumed).

    For a minimization problem, a solver with a multiplicative guarantee alpha returns either

    - an image y with y_i <= alpha * b_i for all i, or
    - None, which certifies that there is no image y with y_i <= b_i for all i.

    For a maximization problem, the inequalities are y_i >= b_i / alpha and y_i >= b_i. With
    b = b' / alpha, this is the Gap problem of Papadimitriou and Yannakakis (2000) for the vector b'
    and the tolerance alpha - 1.

    The value of an image is max_i y_i / b_i (minimization) or min_i y_i / b_i (maximization), so an
    image satisfies the bounds if and only if its value is at most (at least) 1.

    Parameters
    ----------
    bounds : sequence of float
        Positive bounds b_i, one per objective.
    """

    def __init__(self, bounds):
        self.bounds = _as_vector(bounds, "bounds")
        if np.any(self.bounds <= 0):
            raise ValueError("bounds must be positive")

    def direction(self, sense: str) -> str:
        _check_sense(sense)
        return sense

    def value(self, Y, sense: str) -> np.ndarray:
        _check_sense(sense)
        ratios = np.atleast_2d(np.asarray(Y, dtype=float)) / self.bounds
        return ratios.max(axis=1) if sense == "min" else ratios.min(axis=1)

    def feasible(self, Y, sense: str) -> np.ndarray:
        _check_sense(sense)
        Y = np.atleast_2d(np.asarray(Y, dtype=float))
        return np.all(Y <= self.bounds if sense == "min" else Y >= self.bounds, axis=1)

    def optimal_value_bounds(self, value: float, guarantee, direction: str):
        """An image with y_i <= b_i for all i has a value of at most 1 (minimization). A solver of the gap
        problem does not have to return the best image, so its guarantee yields no further bound, and an image
        that violates the bounds b shows nothing about the optimal value."""
        if direction == "min":
            return 0.0, value if value <= 1 else math.inf
        return value if value >= 1 else -math.inf, math.inf

    def excluded_corner(self, corner, reference_point, bound: float, sense: str) -> np.ndarray:
        """The multiple of b that corresponds to the bound; ``corner`` and ``reference_point`` are not used."""
        return self.bounds * (min(bound, 1.0) if sense == "min" else max(bound, 1.0))

    def validate(self, nr_obj: int) -> None:
        _check_length(self.bounds, nr_obj, "bounds")

    def __repr__(self):
        return f"Gap(bounds={self.bounds.tolist()})"
