"""Initial outer approximation shared by the variants of the dual Benson algorithm."""
from typing import Tuple

import numpy as np
from scipy.spatial import HalfspaceIntersection

from molib.core.image import Image
from molib.core.problem import Problem
from molib.core.solve import ScalarizationResult


def image_halfspace(problem: Problem, y: Image) -> list:
    """Halfspace of the points (w_1, ..., w_{p-1}, v) with v <= w^T y (minimization) or
    v >= w^T y (maximization), where w_p = 1 - w_1 - ... - w_{p-1}."""
    y = np.asarray(y, dtype=float)
    sign = 1.0 if problem.type == "min" else -1.0
    return (sign * (y[-1] - y[:-1])).tolist() + [sign, -sign * y[-1]]


def initial_outer_approximation(problem: Problem, result: ScalarizationResult) -> Tuple[HalfspaceIntersection, float]:
    """Outer approximation given by the result of the weighted sum for the weights (1, ..., 1).

    The polyhedron consists of all points (w_1, ..., w_{p-1}, v) with w in the weight simplex,
    the halfspace of its image y, and v >= 0 (minimization) or v <= v_max (maximization).

    Qhull needs a point in the interior of the polyhedron that also stays in the interior when
    the halfspaces of further images are added. For equal weights,

    - minimization: the value of every image is at least the lower bound of the result, so half of this
      bound is used. If the bound is not positive, the lower bounds LB of the problem are used instead,
    - maximization: the value of every image is at most UB, so a point between UB and
      v_max = 2 * UB is used. For v_max = UB, there is no interior point if w^T y = UB.

    Returns
    -------
    HalfspaceIntersection, float
        The (incremental) polyhedron and v_max (infinity for minimization).
    """
    p = problem.nr_obj
    y = result.image

    halfspaces = [image_halfspace(problem, y)]
    halfspaces.append([1.0] * (p - 1) + [0.0, -1.0])                # w_1 + ... + w_{p-1} <= 1
    for i in range(p - 1):                                          # w_i >= 0
        halfspaces.append([-1.0 if j == i else 0.0 for j in range(p - 1)] + [0.0, 0.0])

    if problem.type == "min":
        v_max = float("inf")
        lower = result.lower / p
        if not lower > 0:
            try:
                lower = float(np.mean(problem.get_bounds()[0]))
            except AttributeError:
                pass
        if not lower > 0:       # nothing is known
            lower = 1e-3 * float(np.mean(np.asarray(y, dtype=float)))
        v_interior = lower / 2
        halfspaces.append([0.0] * (p - 1) + [-1.0, 0.0])            # v >= 0
    else:
        UB = float(np.max(problem.get_bounds()[1]))
        v_max = 2 * UB
        v_interior = 1.5 * UB
        halfspaces.append([0.0] * (p - 1) + [1.0, -v_max])          # v <= v_max

    interior_point = np.array([1 / p] * (p - 1) + [v_interior])
    return HalfspaceIntersection(np.array(halfspaces), interior_point, incremental=True), v_max
