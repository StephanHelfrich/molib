"""
=================
Dichotomic search
=================

Computation of all extreme supported nondominated images of a biobjective optimization problem
by the dichotomic search of Aneja and Nair, see

Y. P. Aneja and K. P. K. Nair. "Bicriteria Transportation Problem."
Management Science 25(1):73-78, 1979.
"""
import numpy as np

from molib.core.approximation_set import ConvexApproximationSet, meets_target
from molib.core.guarantees import EXACT, Guarantee
from molib.core.problem import Problem
from molib.core.solve import check_solver, solve, warn_missing_bounds
from molib.scalarizations import WeightedSum

TOL = 1e-6

__all__ = ["dichotomic_search"]


def dichotomic_search(problem: Problem, tol: float = TOL, target: Guarantee = EXACT) -> ConvexApproximationSet:
    """Dichotomic search of Aneja and Nair for biobjective problems.

    Starting from the images obtained for the weights (1, 0) and (0, 1), the weighted sum
    scalarization is solved recursively with the normal vector of the segment between two
    adjacent images. A new image is accepted if its weighted sum value is smaller (larger for
    maximization) than the value of the segment by more than ``tol`` (relative to the magnitude
    of the value).

    Every image is stored together with the weight for which it was found and the bound on the optimal
    value for this weight. Since the optimal value is concave in the weight (convex for maximization), the interpolation
    of two bounds is a bound for all weights in between. If the value of the segment is close enough to this
    interpolation with respect to ``target``, the scalarization is not solved.

    Parameters
    ----------
    problem : Problem
        Biobjective problem with a solver for ``WeightedSum`` (see ``molib.core.solve``). The solver is
        assumed to return nondominated images also for weights with a zero entry (e.g., by lexicographic
        tie-breaking); otherwise, the two endpoints may be weakly nondominated only.
    tol : float
        Relative tolerance for comparisons of weighted sum values and images.
    target : Guarantee, optional
        Quality of the returned set at which the search stops, e.g. ``Guarantee.additive(5)`` or
        ``Guarantee.multiplicative(1.05)``. The additive error refers to every objective. Default: exact.
        The error of the returned set is at most the larger one of the target and the error of the solver.

    Returns
    -------
    ConvexApproximationSet
        Set of images (with solutions). For an exact solver and the default target, it contains all extreme supported
        nondominated images, including the two lexicographically optimal images. In general, it is a convex
        approximation set; its methods ``additive_error()`` and ``multiplicative_factor()`` return its quality.
        An InexactSolverWarning is issued if the solver yields no bounds. The set is empty if no image was found.
    """
    check_solver(problem, WeightedSum)
    if problem.nr_obj != 2:
        raise ValueError(f"dichotomic search requires exactly two objectives, got {problem.nr_obj}")
    sense = problem.type
    sign = 1.0 if sense == "min" else -1.0
    result = ConvexApproximationSet(sense=sense)

    def close(a, b) -> bool:
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        return bool(np.all(np.abs(a - b) <= tol * np.maximum(1.0, np.abs(a))))

    def value(w_1: float, y) -> float:
        return w_1 * float(y[0]) + (1.0 - w_1) * float(y[1])

    left, right = solve(problem, WeightedSum([1.0, 0.0])), solve(problem, WeightedSum([0.0, 1.0]))
    bound_l, bound_r = result.add_bound(left), result.add_bound(right)
    y_l, y_r = left.image if left.found else right.image, right.image if right.found else left.image
    stack = []
    if y_l is not None:
        result.add(y_l)
        if not close(y_l, y_r):
            result.add(y_r)
            stack.append((1.0, bound_l, y_l, 0.0, bound_r, y_r))

    while stack:
        # image a and bound for the weight (w_a, 1 - w_a), image b and bound for (w_b, 1 - w_b), w_a > w_b
        w_a, bound_a, a, w_b, bound_b, b = stack.pop()

        # normal vector of the segment [a, b], oriented such that it is positive
        normal = sign * np.array([float(a[1]) - float(b[1]), float(b[0]) - float(a[0])])
        if np.any(normal <= 0.0):
            continue
        w = float(normal[0] / normal.sum())
        if not w_b < w < w_a:
            continue            # a or b is at least as good as the other one for both weights

        reference = value(w, a)
        absolute_tol = tol * max(1.0, abs(reference))
        interpolation = ((w - w_b) * bound_a + (w_a - w) * bound_b) / (w_a - w_b)
        if meets_target(target, reference, interpolation, sense, absolute_tol):
            continue

        solved = solve(problem, WeightedSum([w, 1.0 - w]))
        bound = sign * max(sign * result.add_bound(solved), sign * interpolation)
        y = solved.image
        if y is None or close(y, a) or close(y, b):
            continue
        if sign * value(w, y) < sign * reference - absolute_tol:
            result.add(y)
            stack.append((w_a, bound_a, a, w, bound, y))
            stack.append((w, bound, y, w_b, bound_b, b))

    warn_missing_bounds(result, problem, WeightedSum, "dichotomic_search")
    return result
