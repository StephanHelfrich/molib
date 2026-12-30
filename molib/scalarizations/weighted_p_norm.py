"""Weighted p-norm scalarization."""
import numpy as np

from .base import Scalarization, _as_vector, _check_length, _check_sense, _deviations

__all__ = ["WeightedPNorm"]


class WeightedPNorm(Scalarization):
    r"""Weighted p-norm scalarization (always minimized).

    For a minimization problem with reference point r below all images,

        min_x  ( \sum_i (w_i (f_i(x) - r_i))^p )^(1/p).

    For a maximization problem with reference point r above all images, f_i(x) - r_i is replaced
    by r_i - f_i(x). For p = 1, the optimal solutions are those of the weighted sum scalarization, and
    for p = np.inf those of the weighted Tchebycheff scalarization without augmentation.

    The weights are inside the power, as in S. Helfrich, K. Prinz, S. Ruzika. "The Weighted p-Norm
    Weight Set Decomposition for Multiobjective Discrete Optimization Problems." Journal of
    Optimization Theory and Applications 202(3), 2024.

    Parameters
    ----------
    weights : sequence of float
        Nonnegative weights, one per objective.
    reference_point : sequence of float
        Reference point r. No image may be better than r in any objective; otherwise, ``value``
        raises a ValueError.
    p : float
        Exponent, 1 <= p <= np.inf.
    """

    def __init__(self, weights, reference_point, p: float):
        self.weights = _as_vector(weights, "weights")
        self.reference_point = _as_vector(reference_point, "reference_point")
        self.p = float(p)
        if np.any(self.weights < 0):
            raise ValueError("weights must be nonnegative")
        if not self.p >= 1:
            raise ValueError(f"p must be at least 1, got {p}")
        if len(self.weights) != len(self.reference_point):
            raise ValueError("weights and reference_point must have the same length")

    def direction(self, sense: str) -> str:
        _check_sense(sense)
        return "min"

    def weighted_deviations(self, Y, sense: str) -> np.ndarray:
        """w_i (f_i(x) - r_i) for minimization and w_i (r_i - f_i(x)) for maximization (row-wise)."""
        D = _deviations(Y, self.reference_point, sense)
        if np.any(D < -1e-6 * np.maximum(1.0, np.abs(self.reference_point))):    # tolerance of MIP solvers
            raise ValueError("the reference point of WeightedPNorm must be at least as good as all images")
        return self.weights * np.maximum(D, 0.0)

    def value(self, Y, sense: str) -> np.ndarray:
        V = self.weighted_deviations(Y, sense)
        largest = V.max(axis=1)
        if np.isinf(self.p):
            return largest
        scale = np.where(largest > 0, largest, 1.0)         # avoids overflow for large p
        return largest * np.sum((V / scale[:, None]) ** self.p, axis=1) ** (1.0 / self.p)

    def validate(self, nr_obj: int) -> None:
        _check_length(self.weights, nr_obj, "weights")

    def __repr__(self):
        return (f"WeightedPNorm(weights={self.weights.tolist()}, "
                f"reference_point={self.reference_point.tolist()}, p={self.p:g})")
