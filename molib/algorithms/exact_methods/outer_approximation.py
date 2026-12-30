r"""
==========================================================================================
General Exact Methods to obtain all optimal image sets for the weighted sum scalarization.
==========================================================================================

Implementation of Outer Approximation Algorithms to compute optimal image sets for the weighted sum scalarization. More precisely,
Given a multiobjective optimization problem, these methods seek to find a set of images that contain, for each possible weight vector
$w \in \mathbb{R}^p_\geq$, an image $y^*$ such that $w^\top y^* = \min_{y \in Y} w^\top y$.

For further information, see
H. P. Benson. "An outer approximation algorithm for generating all efficient extreme points in the outcome set of a multiple objective linear programming
problem." Journal of Global Optimization, 13(1):1-24, 1998

and 

F. Bökler and P. Mutzel. "Output-sensitive algorithms for enumerating the extreme nondominated points of multiobjective combinatorial optimization problems." 
In: Algorithms - ESA 2015, pp 288-299, 2015.

and 

M. Ehrgott, A. Löhne, and L. Shao. "A dual variant of Benson's outer approximation algorithm for multiple objective linear programming."
Journal of Global Optimization, 52(4):757-778, 2012.
"""
import numpy as np

from molib.core.approximation_set import ConvexApproximationSet, meets_target
from molib.core.guarantees import EXACT, Guarantee
from molib.core.problem import Problem
from molib.core.solve import check_solver, solve, warn_missing_bounds
from molib.scalarizations import WeightedSum
from molib.algorithms._weight_set_polyhedron import image_halfspace, initial_outer_approximation
from molib.core._kd_tree import add_point, get_nearest, make_kd_tree


TOL = 1e-6


def _already_checked(vertex, checked_weights, tol: float) -> bool:
    """True iff the k-d tree of weights contains a weight whose Tchebycheff distance to the weight of
    the vertex is at most ``tol``."""
    weight = vertex[:-1]
    distance, _ = get_nearest(checked_weights, weight, len(weight),
                              lambda a, b: max(abs(a[i] - b[i]) for i in range(len(a))))
    return distance <= tol


def _outer_approximation(problem: Problem, target: Guarantee, check_before_solving: bool) -> ConvexApproximationSet:
    """Dual variant of Benson's algorithm with bounds on the optimal values.

    The outer approximation is the set of all (w, v) for which v is at most the value of the best image found
    (at least for maximization). A vertex (w, v) needs no further investigation if v is close enough to a
    bound on the optimal value for w: the bound of the solver for w, or, with ``check_before_solving``, the
    inner approximation given by all bounds known so far.
    """
    p = problem.nr_obj
    sense = problem.type

    first = solve(problem, WeightedSum([1 for _ in range(p)]))
    if not first.found:
        result = ConvexApproximationSet(sense=sense)
        result.add_bound(first)
        return result

    # initialize outer approximation with initial solution
    oa, v_max = initial_outer_approximation(problem, first)

    # all images are positive (minimization) and at most v_max (maximization)
    result = ConvexApproximationSet(sense=sense, corner_bounds=np.full(p, 0.0 if sense == "min" else v_max))
    result.record(first)

    # initialize list of investigated weights as k-d tree with dimension number_criteria - 1
    L = make_kd_tree([[1/p for i in range(0, p -1)]],p-1)

    vertices = oa.intersections.tolist()
    while len(vertices) > 0:
        next_vertex = vertices.pop()
        if next_vertex[-1] <= TOL and sense == "min":
            # skip vertex on the lower boundary
            continue
        if next_vertex[-1] >= v_max - TOL and sense == "max":
            # skip vertex on the upper boundary
            continue

        # correct vertex
        for i in range(len(next_vertex)-1):
            if next_vertex[i] < 0 +  TOL:
                next_vertex[i] = 0
            elif next_vertex[i] > 1 - TOL:
                next_vertex[i] = 1

        if _already_checked(next_vertex, L, p * TOL):
            continue

        # last weight; clip to zero to avoid negative weights due to rounding
        last_entry = 1 - sum(i for i in next_vertex[:-1])
        if last_entry < TOL:
            last_entry = 0
        weights = next_vertex[:-1] + [last_entry]

        if check_before_solving and meets_target(target, next_vertex[-1], result.bound_at(np.array(weights) / sum(weights)),
                                                 sense, TOL):
            # inner and outer approximation are close enough at this vertex
            continue

        # solve weighted sum
        solved = solve(problem, WeightedSum(weights))
        bound = result.record(solved)
        add_point(L,next_vertex[:-1],p-1)

        if not solved.found or meets_target(target, next_vertex[-1], bound, sense, TOL):
            continue
        improvement = next_vertex[-1] - float(np.dot(solved.image, weights))
        if (improvement if sense == "min" else -improvement) < TOL:
            continue

        # add halfspace to outer approximation
        oa.add_halfspaces(np.array([image_halfspace(problem, solved.image)]))
        vertices = oa.intersections.tolist()

    oa.close()
    return result


def dual_outer_approximation(problem: Problem, target: Guarantee = EXACT) -> ConvexApproximationSet:
    r"""Dual variant of Benson's Outer Approximation Algorithm

    Obtain an optimal solution set by the dual variant of Benson's Outer Approximation Algorithm presented in Bökler et al. [1]_.

    It is assumed that the image set of the multiobjective optimization problem is contained in the positive orthant. If the weighted sum
    solver returns a solution that is optimal for the lexicographic variant lexmin (w^T f(x), f_1(x), ..., f_p(x)),
    the algorithm returns extreme supported nondominated images only.

    Parameters
    ----------
    problem : Problem
        Multiobjective optimization problem with a solver for ``WeightedSum``.
    target : Guarantee, optional
        Quality of the returned set at which the search stops, e.g. ``Guarantee.additive(5)`` or
        ``Guarantee.multiplicative(1.05)``. The additive error refers to every objective. Default: exact.
        The error of the returned set is at most the larger one of the target and the error of the solver.


    Returns
    -------
    ConvexApproximationSet
        Set of images (with solutions). For an exact solver and the default target, it is an optimal image set for the
        weighted sum scalarization. In particular, it contains all extreme supported nondominated images. In general, it is
        a convex approximation set; its methods ``additive_error()`` and ``multiplicative_factor()`` return its
        quality. An InexactSolverWarning is issued if the solver yields no bounds. The set is empty if no image was found.


    References
    ----------
    .. [1] F. Bökler and P. Mutzel. "Output-sensitive algorithms for enumerating the extreme nondominated points of multiobjective combinatorial optimization problems." In: Algorithms - ESA 2015, pp 288-299, 2015.
    """
    check_solver(problem, WeightedSum)
    result = _outer_approximation(problem, target, check_before_solving=False)
    warn_missing_bounds(result, problem, WeightedSum, "dual_outer_approximation")
    return result


def dual_outer_approximation_double_description(problem: Problem, target: Guarantee = EXACT) -> ConvexApproximationSet:
    r"""Double description variant of the dual variant of Benson's Outer Approximation Algorithm

    Obtain an optimal solution set by the dual variant of Benson's Outer Approximation Algorithm presented in Bökler et al. [1]_.

    It is assumed that the image set of the multiobjective optimization problem is contained in the positive orthant. If the weighted sum
    solver returns a solution that is optimal for the lexicographic variant lexmin (w^T f(x), f_1(x), ..., f_p(x)),
    the algorithm returns extreme supported nondominated images only.

    In addition to the outer approximation, an inner approximation is given by the bounds on the optimal values of
    all weighted sums solved so far. The weighted sum is solved at a vertex only if the two differ there by more than
    ``target`` allows. This requires one small linear program per vertex, but fewer weighted sums.

    Parameters
    ----------
    problem : Problem
        Multiobjective optimization problem with a solver for ``WeightedSum``.
    target : Guarantee, optional
        Quality of the returned set at which the search stops, e.g. ``Guarantee.additive(5)`` or
        ``Guarantee.multiplicative(1.05)``. The additive error refers to every objective. Default: exact.
        The error of the returned set is at most the larger one of the target and the error of the solver.


    Returns
    -------
    ConvexApproximationSet
        Set of images (with solutions). For an exact solver and the default target, it is an optimal image set for the
        weighted sum scalarization. In particular, it contains all extreme supported nondominated images. In general, it is
        a convex approximation set; its methods ``additive_error()`` and ``multiplicative_factor()`` return its
        quality. An InexactSolverWarning is issued if the solver yields no bounds. The set is empty if no image was found.


    References
    ----------
    .. [1] F. Bökler and P. Mutzel. "Output-sensitive algorithms for enumerating the extreme nondominated points of multiobjective combinatorial optimization problems." In: Algorithms - ESA 2015, pp 288-299, 2015.
    """
    check_solver(problem, WeightedSum)
    result = _outer_approximation(problem, target, check_before_solving=True)
    warn_missing_bounds(result, problem, WeightedSum, "dual_outer_approximation_double_description")
    return result
