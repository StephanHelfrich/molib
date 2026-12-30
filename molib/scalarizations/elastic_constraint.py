"""Elastic constraint scalarization."""
import numpy as np

from .base import Scalarization, _as_vector, _check_length, _check_sense

__all__ = ["ElasticConstraint"]


class ElasticConstraint(Scalarization):
    r"""Elastic constraint scalarization of Ehrgott and Ryan (2002).

    The bounds of the epsilon-constraint scalarization may be violated at the cost of a penalty:

    For a minimization problem,  min f_k(x) + \sum_{j != k} mu_j max(0, f_j(x) - b_j).
    For a maximization problem,  max f_k(x) - \sum_{j != k} mu_j max(0, b_j - f_j(x)).

    In contrast to ``EpsilonConstraint``, every solution of the problem is feasible.

    Parameters
    ----------
    objective : int
        Index k of the objective that is optimized.
    bounds : sequence of float
        Bounds b_j, one per objective. The entry of objective k is ignored. Use np.inf
        (minimization) or -np.inf (maximization) for objectives without bound.
    penalties : float or sequence of float
        Nonnegative penalties mu_j, one per objective or one for all. The entry of objective k is ignored.
    """

    def __init__(self, objective: int, bounds, penalties):
        self.objective = int(objective)
        self.bounds = _as_vector(bounds, "bounds")
        if not 0 <= self.objective < len(self.bounds):
            raise ValueError(f"objective must be an index in 0, ..., {len(self.bounds) - 1}")
        if np.ndim(penalties) == 0:
            penalties = np.full(len(self.bounds), penalties)
        self.penalties = _as_vector(penalties, "penalties")
        if len(self.penalties) != len(self.bounds):
            raise ValueError("bounds and penalties must have the same length")
        if not np.all((self.penalties >= 0) & np.isfinite(self.penalties)):
            raise ValueError("penalties must be nonnegative and finite")

    def direction(self, sense: str) -> str:
        _check_sense(sense)
        return sense

    def value(self, Y, sense: str) -> np.ndarray:
        _check_sense(sense)
        Y = np.atleast_2d(np.asarray(Y, dtype=float))
        others = np.arange(Y.shape[1]) != self.objective
        sign = 1.0 if sense == "min" else -1.0
        violation = np.maximum(sign * (Y[:, others] - self.bounds[others]), 0.0)
        return Y[:, self.objective] + sign * (violation @ self.penalties[others])

    def validate(self, nr_obj: int) -> None:
        _check_length(self.bounds, nr_obj, "bounds")

    def __repr__(self):
        return (f"ElasticConstraint(objective={self.objective}, bounds={self.bounds.tolist()}, "
                f"penalties={self.penalties.tolist()})")
