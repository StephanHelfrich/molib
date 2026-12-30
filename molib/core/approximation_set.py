r"""
==================
Approximation sets
==================

Sets of images that know how well they approximate all images of a problem. The algorithms of molib
return them. They behave like sets of images and additionally store the bounds on the optimal values
of all scalarizations that were solved (see ``ScalarizationResult``). These bounds do not depend on the
kind of approximation, so additive and multiplicative errors follow from the same run.

Let Y be the set of all images of a minimization problem and P the set of images found (for maximization,
all inequalities are reversed, and factors are applied to the image in P).

- ``ParetoApproximationSet``: every y in Y has some z in P with z <= y + delta (additive) or
  z <= alpha * y (multiplicative).
- ``ConvexApproximationSet``: the same for some z in the convex hull of P.
"""
import math
from typing import Callable, Iterable, List, Optional, Tuple

import numpy as np
from scipy.spatial import HalfspaceIntersection

from .dominance import nondominated_mask
from .guarantees import Guarantee
from .linear_programming import max_last_coordinate_in_hull
from .local_upper_bound import LocalUpperBoundSet

__all__ = ["ApproximationSet", "ConvexApproximationSet", "ParetoApproximationSet", "meets_target"]


def meets_target(target: Guarantee, value: float, bound: float, sense: str, tol: float = 0.0) -> bool:
    """True iff ``value`` is as close to the bound on the optimal value as ``target`` requires.

    ``bound`` is a lower bound for minimization and an upper bound for maximization. ``tol`` is an
    absolute tolerance.
    """
    gap = value - bound if sense == "min" else bound - value
    if target.kind == "none" or gap <= tol:
        return True
    if target.kind == "additive":
        return gap <= target.factor + tol
    if target.kind == "multiplicative":
        small, large = (bound, value) if sense == "min" else (value, bound)
        return small > 0 and large <= target.factor * small + tol
    return False


class ApproximationSet(set):
    """Set of images with bounds on its approximation quality (base class).

    Set operations such as ``a | b`` return plain sets, because the bounds do not carry over.

    Parameters
    ----------
    images : iterable of Image
    sense : str
        "min" or "max".
    guarantee : Guarantee, optional
        Quality that the algorithm guarantees for this set by a theorem, independently of the bounds.
    """
    #: True if images are approximated by convex combinations
    convex = False

    def __init__(self, images: Iterable = (), sense: str = "min", guarantee: Optional[Guarantee] = None):
        super().__init__(images)
        self.sense = sense
        self.guarantee = guarantee

    def copy(self) -> set:
        """Plain set of the images."""
        return set(self)

    def additive_error(self) -> float:
        """Upper bound on the smallest additive error delta >= 0 (np.inf if no bound is known)."""
        error = self._error("additive")
        if self.guarantee is not None and self.guarantee.kind in ("exact", "additive"):
            error = min(error, 0.0 if self.guarantee.is_exact else self.guarantee.factor)
        return error

    def multiplicative_factor(self) -> float:
        """Upper bound on the smallest factor alpha >= 1 (np.inf if no bound is known). Factors require
        positive images."""
        factor = self._error("multiplicative")
        if self.guarantee is not None and self.guarantee.kind in ("exact", "multiplicative"):
            factor = min(factor, self.guarantee.factor)
        return factor

    def _error(self, kind: str) -> float:
        raise NotImplementedError

    def _oriented_images(self) -> np.ndarray:
        """Images as rows, negated for maximization."""
        Y = np.array([np.asarray(y, dtype=float) for y in self])
        return Y if self.sense == "min" else -Y


class ConvexApproximationSet(ApproximationSet):
    r"""Convex approximation set with bounds on the optimal values of weighted sums.

    For minimization, let H(w) = min_{y in P} w^T y be the best value of the set, and let L(w) be the largest
    convex combination of the known lower bounds whose weights combine to w. The optimal value of the
    weighted sum is concave in w, hence L(w) <= OPT(w) <= H(w) for all weights with sum 1, including
    those that were not solved. The set has the additive error delta if and only if
    H(w) <= OPT(w) + delta for all these w, so the maximum of H - L is a valid additive error, and the
    maximum of H / L a valid factor. Both are attained at a vertex of the subdivision of the
    weight set into the cells on which H is linear, because L is concave.

    Parameters
    ----------
    corner_bounds : sequence of float, optional
        Known bounds on the optimal values of the single objectives (e.g. LB for minimization).
    """
    convex = True

    def __init__(self, images: Iterable = (), sense: str = "min", guarantee: Optional[Guarantee] = None,
                 corner_bounds=None):
        super().__init__(images, sense, guarantee)
        self._weights: List[np.ndarray] = []
        self._bounds: List[float] = []
        self.unbounded_solves = 0       # number of solves that yielded an image, but no bound
        if corner_bounds is not None:
            for weights, bound in zip(np.eye(len(corner_bounds)), corner_bounds):
                self._add(weights, float(bound))

    def _add(self, weights: np.ndarray, bound: float) -> None:
        if np.isfinite(bound):
            self._weights.append(weights)
            self._bounds.append(bound)

    def add_bound(self, result) -> float:
        """Store the bound of a result for ``WeightedSum`` and return it for the weights with sum 1."""
        weights = np.asarray(result.scalarization.weights, dtype=float)
        total = weights.sum()
        bound = result.bound / total
        self._add(weights / total, bound)
        if result.found and not np.isfinite(bound):
            self.unbounded_solves += 1
        return bound

    def record(self, result) -> float:
        """Add the image of a result (if there is one) and its bound."""
        if result.found:
            self.add(result.image)
        return self.add_bound(result)

    @property
    def weighted_sum_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """Weights (rows, with sum 1) and the known bounds on the optimal values: lower bounds for
        minimization, upper bounds for maximization."""
        return np.array(self._weights), np.array(self._bounds)

    def bound_at(self, weights) -> float:
        """Bound L(w) on the optimal value of the weighted sum for weights with sum 1. It is a lower
        bound for minimization and an upper bound for maximization (infinite if nothing is known)."""
        sign = 1.0 if self.sense == "min" else -1.0
        if not self._bounds:
            return -sign * math.inf
        W, d = self.weighted_sum_bounds
        # Only weights with zeros in the same components combine to a weight with zero entries. These components
        # are removed, because the linear program can be infeasible due to rounding errors otherwise.
        weights = np.asarray(weights, dtype=float)
        positive = weights > 1e-9
        face = np.all(W[:, ~positive] <= 1e-9, axis=1)
        if not np.any(face):
            return -sign * math.inf
        W, d, weights = W[face][:, positive], sign * d[face], weights[positive]
        if len(weights) == 1:
            return sign * float(d.max())
        scale = max(1.0, float(np.abs(d).max()))
        value = max_last_coordinate_in_hull(np.c_[W[:, :-1], d / scale], weights[:-1] / weights.sum())
        return -sign * math.inf if value is None else sign * scale * value

    def _vertices(self, Y: np.ndarray) -> np.ndarray:
        """Weights of the vertices of the subdivision of the weight set by min_y w^T y (rows of Y)."""
        p = Y.shape[1]
        if p == 1:
            return np.ones((1, 1))
        Y = Y[nondominated_mask(Y)] / max(1e-300, np.abs(Y).max())
        floor = Y.min() - 1.0
        # points (w_1, ..., w_{p-1}, v) with v <= w^T y for all y, v >= floor and w in the weight set
        A = np.vstack([np.c_[Y[:, -1:] - Y[:, :-1], np.ones(len(Y)), -Y[:, -1]],
                       np.append(np.zeros(p - 1), [-1.0, floor]),
                       np.append(np.ones(p - 1), [0.0, -1.0]),
                       np.c_[-np.eye(p - 1), np.zeros((p - 1, 2))]])
        center = np.append(np.full(p - 1, 1.0 / p), (floor + Y.mean(axis=1).min()) / 2)
        V = HalfspaceIntersection(A, center).intersections
        V = np.clip(V[V[:, -1] > floor + 0.5][:, :-1], 0.0, 1.0)
        V = np.c_[V, np.clip(1.0 - V.sum(axis=1), 0.0, 1.0)]
        return np.unique(np.round(V / V.sum(axis=1, keepdims=True), 12), axis=0)

    def _error(self, kind: str) -> float:
        if not self or not self._bounds:
            return math.inf
        sign = 1.0 if self.sense == "min" else -1.0

        def error_at(value: float, bound: float) -> float:
            if kind == "additive":
                return sign * (value - bound)
            small, large = (bound, value) if self.sense == "min" else (value, bound)
            if large <= small:
                return 1.0
            return large / small if small > 0 else math.inf

        Y, (W, d) = self._oriented_images(), self.weighted_sum_bounds
        error = 0.0 if kind == "additive" else 1.0
        for w in self._vertices(Y):
            value = sign * float((Y @ w).min())
            # the bound L(w) is at least as good as the bounds that are known for this weight
            known = d[np.abs(W - w).max(axis=1) <= 1e-10]
            if len(known) and error_at(value, sign * (sign * known).max()) <= error:
                continue
            error = max(error, error_at(value, self.bound_at(w)))
        return error


class ParetoApproximationSet(ApproximationSet):
    r"""Approximation set with boxes that are known to contain no image.

    Let U be the local upper bounds of the set P (minimization). An image y has no z in P with
    z <= y + delta if and only if y < u - delta for some u in U. Hence, delta is a valid additive error if
    every box {y < u - delta} is known to contain no image, either because it lies in one of the excluded boxes
    {y < c}, or because it contains no point y >= LB. Factors are treated in the same way with u / alpha.

    Parameters
    ----------
    LB, UB : array of shape (nr_obj,)
        Componentwise bounds on all nondominated images.
    """

    def __init__(self, images: Iterable = (), sense: str = "min", guarantee: Optional[Guarantee] = None,
                 LB=None, UB=None):
        super().__init__(images, sense, guarantee)
        self.LB, self.UB = LB, UB
        self._excluded: List[Tuple[Callable[[], np.ndarray], bool]] = []
        self.unbounded_solves = 0       # number of solves that yielded an image, but no bound

    def exclude(self, corner, closed: bool = False) -> None:
        """Store that no image is strictly better than ``corner`` in every component (``closed``: at
        least as good in every component). ``corner`` is an array or a function that computes it when it is needed."""
        self._excluded.append((corner if callable(corner) else lambda: corner, closed))

    def _error(self, kind: str) -> float:
        if self.LB is None or self.UB is None:
            return math.inf
        sign = 1.0 if self.sense == "min" else -1.0
        # everything is negated for maximization, such that smaller entries are better
        lower, upper = (self.LB, self.UB) if sign > 0 else (-np.asarray(self.UB), -np.asarray(self.LB))
        lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)

        # c_i exceeds all entries of the images: the box {y < c} is not bounded in component i
        corners = np.empty((0, len(lower)))
        if self._excluded:
            corners = sign * np.array([np.asarray(corner(), dtype=float) for corner, _ in self._excluded])
            closed = np.array([closed for _, closed in self._excluded])
            corners = np.where((corners > upper) | (closed[:, None] & (corners >= upper)), np.inf, corners)
            corners = np.unique(corners, axis=0)

        Y = self._oriented_images() if self else np.empty((0, len(lower)))
        box = np.maximum(upper, Y.max(axis=0, initial=-np.inf)) + 1.0
        U = LocalUpperBoundSet(np.minimum(lower, Y.min(axis=0, initial=np.inf)) - 1.0, box)
        for y in Y:
            U.update(y)
        U = np.where(U.as_array() >= box, np.inf, U.as_array())    # infinite: no image restricts this component

        error = 0.0 if kind == "additive" else 1.0
        for u in U:
            restricted = np.isfinite(u)
            candidates = [np.min(self._distance(u[restricted], lower[restricted], kind), initial=np.inf)]
            useful = corners[np.all(restricted | np.isinf(corners), axis=1)]
            if len(useful):
                candidates.append(np.max(self._distance(u[restricted], useful[:, restricted], kind), axis=1,
                                         initial=-np.inf).min())
            error = max(error, float(min(candidates)))
        return error

    def _distance(self, u: np.ndarray, c: np.ndarray, kind: str) -> np.ndarray:
        """Componentwise smallest delta with u - delta <= c or smallest factor (oriented entries)."""
        if kind == "additive":
            return u - c
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.sense == "min":
                ratio = np.where(c > 0, u / c, np.inf)
            else:
                ratio = np.where(u < 0, c / u, np.inf)
        return np.where(u <= c, np.minimum(np.where(np.isnan(ratio), 1.0, ratio), 1.0), ratio)
