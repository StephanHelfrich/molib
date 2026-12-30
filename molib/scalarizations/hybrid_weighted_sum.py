"""Hybrid scalarization: weighted sum with bounds on the objectives."""
import numpy as np

from .base import Scalarization, _as_vector, _check_length, _check_sense

__all__ = ["HybridWeightedSum"]


class HybridWeightedSum(Scalarization):
    r"""Hybrid of the weighted sum and the epsilon-constraint scalarization (Guddat et al., 1985).

    For a minimization problem,  min \sum_i w_i f_i(x)  s.t.  f_i(x) <= b_i  for all i.
    For a maximization problem,  max \sum_i w_i f_i(x)  s.t.  f_i(x) >= b_i  for all i.

    With positive weights, every optimal solution is efficient, and every efficient solution x' is
    optimal for b = f(x'). With unit weights and b = f(x'), the scalarization is equivalent to the
    problem of Benson (1978): x' is efficient if and only if it is optimal.

    Parameters
    ----------
    weights : sequence of float
        Nonnegative weights, one per objective.
    bounds : sequence of float
        Bounds b_i, one per objective. Use np.inf (minimization) or -np.inf (maximization) for
        objectives without constraint.
    """

    def __init__(self, weights, bounds):
        self.weights = _as_vector(weights, "weights")
        self.bounds = _as_vector(bounds, "bounds")
        if np.any(self.weights < 0):
            raise ValueError("weights must be nonnegative")
        if len(self.weights) != len(self.bounds):
            raise ValueError("weights and bounds must have the same length")

    @classmethod
    def for_search_zone(cls, bound, reference_point, sense: str, weights=None, delta: float = 1e-4):
        """Constraints f_i <= bound_i - delta (minimization) or f_i >= bound_i + delta (maximization) for all i.

        The scalarization is infeasible if the search zone contains no image. The weights are 1 by
        default. For the choice of delta > 0, see ``EpsilonConstraint.for_search_zone``.
        """
        _check_sense(sense)
        if delta <= 0:
            raise ValueError(f"delta must be positive, got {delta}")
        bound = _as_vector(bound, "bound")
        weights = np.ones(len(bound)) if weights is None else weights
        return cls(weights, bound - delta if sense == "min" else bound + delta)

    def direction(self, sense: str) -> str:
        _check_sense(sense)
        return sense

    def value(self, Y, sense: str) -> np.ndarray:
        _check_sense(sense)
        return np.atleast_2d(np.asarray(Y, dtype=float)) @ self.weights

    def feasible(self, Y, sense: str) -> np.ndarray:
        _check_sense(sense)
        Y = np.atleast_2d(np.asarray(Y, dtype=float))
        return np.all(Y <= self.bounds if sense == "min" else Y >= self.bounds, axis=1)

    def excluded_corner(self, corner, reference_point, bound: float, sense: str) -> np.ndarray:
        better = np.minimum if sense == "min" else np.maximum
        return super().excluded_corner(better(np.asarray(corner, dtype=float), self.bounds), reference_point, bound, sense)

    def validate(self, nr_obj: int) -> None:
        _check_length(self.weights, nr_obj, "weights")

    def __repr__(self):
        return f"HybridWeightedSum(weights={self.weights.tolist()}, bounds={self.bounds.tolist()})"
