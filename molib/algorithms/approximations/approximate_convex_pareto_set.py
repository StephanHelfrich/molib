"""
=================================================================
General Approximation Methods to obtain convex approximation sets
=================================================================

Implementation of multiobjective convex approximation algorithms that are applicable
under mild assumptions. Given a multiobjective optimization problem, these methods 
seek to find a set of solutions that, for each possible image, contains some convex 
combination of finitely many images of solutions that is component-wise at least as 
good up to a multiplicative factor. In case of multiobjective minimization and maximization problems, 
convex approximation sets are equivalent to sets that contain, for each possible 
weighted sum scalarization, a solution that is approximately optimal.

For further information, see
Helfrich, S. "Approximation and Scalarization in Multiobjective Optimization". PhD Thesis, RPTU Kaiserslautern-Landau.
"""
import numpy as np
import math
import itertools
from typing import List, Tuple

from molib.algorithms._weight_set_polyhedron import image_halfspace, initial_outer_approximation
from molib.core.approximation_set import ConvexApproximationSet, meets_target
from molib.core.guarantees import Guarantee
from molib.core.problem import Problem
from molib.core.solve import multiplicative_factor, solve
from molib.scalarizations import WeightedSum


TOL = 1e-6


def _empty_set(problem: Problem, epsilon: float, alpha: float) -> ConvexApproximationSet:
    """Empty set with the guaranteed factor and the bounds LB (minimization) or UB (maximization)."""
    LB, UB = problem.get_bounds()
    return ConvexApproximationSet(sense=problem.type, guarantee=Guarantee.from_factor((1 + epsilon) * alpha),
                                  corner_bounds=LB if problem.type == "min" else UB)


def approximate_dichotomy(problem: Problem, epsilon : float) -> ConvexApproximationSet:
    """General Approximation Algorithm of Bazgan et al. for biobjective optimization problems

    Obtain a multiobjective convex approximation set by the General Convex Approximation Algorithm of Bazgan et al. [1]_. 
    This algorithm is tailored to biobjective optimization problems!

    Parameters
    ----------
    problem : Problem
        The instance of a biobjective(!) problem for the approximation set should be calculated. It is required that the problem
        provides a solver for ``WeightedSum`` with an exact or multiplicative guarantee alpha (see ``molib.core.solve``).

    epsilon : float
        Indicates the additional loss on the guaranteed convex approximation factor. Required to be greater than 0.


    Returns
    -------
    ConvexApproximationSet
        Set of images (with solutions) that constitutes a multiobjective '(1 + epsilon) * alpha'-convex approximation set.
        Its method ``multiplicative_factor()`` returns this factor or a smaller one that follows from the bounds
        of the solver, and ``additive_error()`` returns the corresponding additive error.


    Raises
    ------
    UnsupportedScalarizationError
        If the problem provides no solver for the weighted sum.
    GuaranteeNotSatisfiedError
        If the solver has no multiplicative guarantee.

    References
    ----------
    .. [1] Bazgan, C.; Herzel, A.; Ruzika, S.; Thielen, C. & Vanderpooten, D. "An Approximation Algorithm for a General Class of Parametric Optimization Problems."
       Journal of Combinatorial Optimization 43, 2022, pp. 1328-1358.
    """
    # raises an error if there is no suitable solver
    alpha = multiplicative_factor(problem, WeightedSum)
    LB, UB = problem.get_positive_bounds()

    assert problem.nr_obj == 2, "number of objectives of the problem is not equal to 2."


    def mu(image_l, image_r):
        weight = (image_r[0] - image_l[0]) / (image_l[1] - image_r[1])
        return weight

    # weighted sum value for the weights (1, weight), negated for maximization problems such that
    # smaller values are better
    sign = 1 if problem.type == "min" else -1
    def value(weight, image):
        return sign * (image[0] + weight * image[1])

    convexParetoSet = _empty_set(problem, epsilon, alpha)
    target = Guarantee.multiplicative(1 + epsilon)

    # at most 1, such that the interval [c, 1/c] of weights is not empty
    c = min(1.0, (epsilon * LB) / (alpha * UB))

    # the bounds refer to the weights (1, weight), so the stored bounds for the sum 1 are scaled
    under_star = solve(problem, WeightedSum([1, c]))
    above_star = solve(problem, WeightedSum([1, 1/c]))
    convexParetoSet.record(under_star)
    convexParetoSet.record(above_star)

    Q = [(c,1/c,under_star.image,above_star.image,under_star.bound,above_star.bound)]

    while len(Q) > 0:
        weight_l,weight_r,image_l,image_r,bound_l,bound_r = Q.pop(0)

        if value(weight_r,image_l) <= value(weight_r,image_r):
            convexParetoSet.add(image_l)
        elif value(weight_l,image_r) <= value(weight_l,image_l):
            convexParetoSet.add(image_r)
        else:
            weight_m = mu(image_l,image_r)
            # interpolation of the values at weight_l and weight_r: up to the factor
            # alpha, a bound on the optimal value at weight_m
            bound = ( (weight_r - weight_m) * value(weight_l,image_l) + (weight_m - weight_l) * value(weight_r,image_r) ) / (weight_r - weight_l)
            if problem.type == "min":
                close_enough = value(weight_m,image_l) <= (1 + epsilon) * bound
            else:
                # value and bound are negated: w^T y >= bound / (1 + epsilon)
                close_enough = (1 + epsilon) * value(weight_m,image_l) <= bound

            # the same with the bounds of the solver on the optimal values, without the factor alpha
            solver_bound = ( (weight_r - weight_m) * bound_l + (weight_m - weight_l) * bound_r ) / (weight_r - weight_l)
            close_enough = close_enough or meets_target(target, sign * value(weight_m,image_l), solver_bound, problem.type)

            if close_enough:
                convexParetoSet.add(image_l)
                convexParetoSet.add(image_r)
            else:
                solved = solve(problem, WeightedSum([1, weight_m]))
                convexParetoSet.add_bound(solved)
                image_m, bound_m = solved.image, solved.bound
                Q = Q + [ (weight_l,weight_m,image_l,image_m,bound_l,bound_m),(weight_m,weight_r,image_m,image_r,bound_m,bound_r)  ]

    return convexParetoSet


def diakonikolas_yannakakis(problem: Problem, epsilon: float) -> ConvexApproximationSet:
    """General Approximation Algorithm of Diakonikolas and Yannakakis

    Obtain a multiobjective convex approximation set by the General Convex Approximation Algorithm of Diakonikolas and Yannakakis [1]_, [2]_.
    See also the survey [3]_ (Section 2.1 and Table 1). The weighted sum is solved for all weights
    ``2^(r_i) * k_i / M``, where the powers of two scale the objectives and ``k / M`` is a grid of balanced
    weights. For a fixed number p of objectives, these are O((log(UB / LB) / epsilon)^(p - 1)) weights.
    All images are assumed to be contained in [LB, UB]^p with LB > 0.

    Parameters
    ----------
    problem : Problem
        The instance of the problem for the approximation set should be calculated. It is required that the problem
        provides a solver for ``WeightedSum`` with an exact or multiplicative guarantee alpha (see ``molib.core.solve``).

    epsilon : float
        Indicates the additional loss on the guaranteed convex approximation factor.


    Returns
    -------
    ConvexApproximationSet
        Set of images (with solutions) that constitutes a multiobjective '(1 + epsilon) * alpha'-convex approximation set.
        Its method ``multiplicative_factor()`` returns this factor or a smaller one that follows from the bounds
        of the solver, and ``additive_error()`` returns the corresponding additive error.


    Raises
    ------
    UnsupportedScalarizationError
        If the problem provides no solver for the weighted sum.
    GuaranteeNotSatisfiedError
        If the solver has no multiplicative guarantee.

    References
    ----------
    .. [1] Diakonikolas, I. "Approximation of Multiobjective Optimization Problems."
       PhD Thesis, Columbia University, 2011.
    .. [2] Diakonikolas, I. & Yannakakis, M. "Succinct Approximate Convex Pareto Curves."
       Proceedings of the 19th Annual ACM-SIAM Symposium on Discrete Algorithms (SODA), 2008.
    .. [3] Herzel, A.; Ruzika, S. & Thielen, C. "Approximation Methods for Multiobjective Optimization
       Problems: A Survey." INFORMS Journal on Computing 33(4), 2021, pp. 1284-1299.
    """
    # raises an error if there is no suitable solver
    alpha = multiplicative_factor(problem, WeightedSum)
    LB, UB = problem.get_positive_bounds()

    if epsilon <= 0:
        raise ValueError(f"epsilon must be positive, got {epsilon}")

    p = problem.nr_obj

    # Scaling factors 2^r: all images lie in [LB, UB]^p, so for every image y there are exponents
    # r_i in {0, ..., r_max} with min_i r_i = 0 such that the entries 2^(r_i) * y_i differ by a
    # factor of at most 2.
    r_max = int(math.floor(math.log2(UB / LB)))

    # Balanced weights k / M with max_i k_i = M: rounding a weight vector w with max_i w_i = 1 to
    # this grid changes the weighted sum of a scaled image y by at most
    # (p - 1) / M * max_i y_i <= 2 * (p - 1) / M * w^T y.
    # - minimization: w is rounded up, and the change must be at most epsilon * w^T y,
    # - maximization: w is rounded down (possibly to 0), and at least w^T y / (1 + epsilon) must remain.
    if problem.type == "min":
        M = int(math.ceil(2 * (p - 1) / epsilon))
        k_min = 1
    else:
        M = int(math.ceil(2 * (p - 1) * (1 + epsilon) / epsilon))
        k_min = 0

    balanced = [k for k in itertools.product(range(k_min, M + 1), repeat = p) if max(k) == M]

    convexParetoSet = _empty_set(problem, epsilon, alpha)
    checked = set()     # different pairs (r, k) can yield multiples of the same weight vector

    for r in itertools.product(range(r_max + 1), repeat = p):
        if min(r) > 0:
            continue
        for k in balanced:
            weight = [k[i] << r[i] for i in range(p)]       # k_i * 2^(r_i)
            divisor = math.gcd(*weight)
            weight = tuple(w // divisor for w in weight)
            if weight in checked:
                continue
            checked.add(weight)
            convexParetoSet.record(solve(problem, WeightedSum(list(weight))))

    return convexParetoSet



def grid_approximation(problem: Problem, epsilon : float) -> ConvexApproximationSet:
    """General Approximation Algorithm of Helfrich

    Obtain a multiobjective convex approximation set by the General Convex Approximation Algorithm of Helfrich [1]_
    following a grid approach.

    Parameters
    ----------
    problem : Problem
        The instance of the problem for the approximation set should be calculated. It is required that the problem
        provides a solver for ``WeightedSum`` with an exact or multiplicative guarantee alpha (see ``molib.core.solve``).

    epsilon : float
        Indicates the additional loss on the guaranteed convex approximation factor. Required to be greater than 0.


    Returns
    -------
    ConvexApproximationSet
        Set of images (with solutions) that constitutes a multiobjective '(1 + epsilon) * alpha'-convex approximation set.
        Its method ``multiplicative_factor()`` returns this factor or a smaller one that follows from the bounds
        of the solver, and ``additive_error()`` returns the corresponding additive error.


    Raises
    ------
    UnsupportedScalarizationError
        If the problem provides no solver for the weighted sum.
    GuaranteeNotSatisfiedError
        If the solver has no multiplicative guarantee.

    References
    ----------
    .. [1] Helfrich, S.; Herzel, A.; Ruzika, S. & Thielen, C. "An Approximation Algorithm for a General Class of Multi-Parametric Optimization Problems."
       Journal of Combinatorial Optimization 44, 2022, pp. 1459-1494
    """
    # raises an error if there is no suitable solver
    alpha = multiplicative_factor(problem, WeightedSum)
    LB, UB = problem.get_positive_bounds()

    # helper function to check if in interior
    def check_if_in_W(weight:List[float],c,epsilon_dash) -> bool:
        w = np.sort((list(weight)))
        for k in range(1, len(w)-1):
            if sum(w[:k]) < c*w[k] / (1 + epsilon_dash):
                return 0
        return 1

    # get/compute important constants
    p = problem.nr_obj
    epsilon_dash = math.sqrt(1 + epsilon) - 1
    beta = (1 + epsilon_dash) * alpha
    c = (epsilon_dash * LB) / (beta  * UB)

    convexParetoSet = _empty_set(problem, epsilon, alpha)

    lb = int(np.floor(    np.log((c**(p - 1))/(math.factorial(p)))   /  np.log(1 + epsilon_dash) ))
    ub = int(np.ceil(    np.log( (math.factorial(p)) / (c**(p - 1)) )  /  np.log(1 +epsilon_dash) ))

    grid1d = np.arange(lb,ub +1 ,1)
    for w in itertools.product(grid1d, repeat = p - 1):
        weights = [1] + [(1 + epsilon_dash)**(i) for i in w ]
    
        # check if the weight is contained in Wapprox, if yes, call the solver
        if check_if_in_W(weights,c,epsilon_dash): 
            
            convexParetoSet.record(solve(problem, WeightedSum(weights)))

    return convexParetoSet


def approximate_outer_approximation(problem: Problem, epsilon: float) -> ConvexApproximationSet:
    """General Approximation Algorithm of Helfrich via dual Benson

    Obtain a multiobjective convex approximation set by the General Convex Approximation Algorithm of Helfrich [1]_
    following a grid approach combined with the dual variant of Benson's Outer Approximation Algorithm.

    Parameters
    ----------
    problem : Problem
        The instance of the problem for the approximation set should be calculated. It is required that the problem
        provides a solver for ``WeightedSum`` with an exact or multiplicative guarantee alpha (see ``molib.core.solve``).

    epsilon : float
        Indicates the additional loss on the guaranteed convex approximation factor. 


    Returns
    -------
    ConvexApproximationSet
        Set of images (with solutions) that constitutes a multiobjective '(1 + epsilon) * alpha'-convex approximation set.
        Its method ``multiplicative_factor()`` returns this factor or a smaller one that follows from the bounds
        of the solver, and ``additive_error()`` returns the corresponding additive error.


    Raises
    ------
    UnsupportedScalarizationError
        If the problem provides no solver for the weighted sum.
    GuaranteeNotSatisfiedError
        If the solver has no multiplicative guarantee.

    References
    ----------
    .. [1] Helfrich, S. "Approximation and Scalarization in Multiobjective Optimization". PhD Thesis, RPTU Kaiserslautern-Landau.
    """
    # raises an error if there is no suitable solver
    alpha = multiplicative_factor(problem, WeightedSum)
    LB, UB = problem.get_positive_bounds()

    # helper functions, boundary rounding and grid rounding
    def boundary_rounding(weight: List[float], c) -> Tuple[List[float],bool]:

        sigma = np.argsort(weight)
        w_roof = np.array([weight[sigma[i]] for i in range(0, len(sigma))])

        flag = False
        for k in range(1, len(weight)):
            if sum(w_roof[:k]) < (c*w_roof[k]):
                flag = True
                temp_sum_w_roof = sum(w_roof[:k])
                for i in range(0, k):
                    if temp_sum_w_roof > 0:
                        w_roof[i] = (w_roof[i] / sum(w_roof[:k])) * c * w_roof[k]
                    else:
                        w_roof[i] = (c / (k+1)) * w_roof[k]
        w_dash = np.array([w_roof[list(sigma).index(j)] for j in range(0, len(weight))])
        norm_w_dash = sum([abs(x) for x in w_dash])
        w_dash = w_dash / norm_w_dash

        return list(w_dash),flag
    
    def grid_rounding_get_exp(weight,epsilon_dash,epsilon,n): #n = 1 if applied for (1 + \varepsilon'), n = 2 if applied for (1 + \varepsilon)
        z = []
        for i in range(0, len(weight)):
            if n == 1:
                z.append(  math.ceil(    math.log(weight[i], (1+epsilon_dash))  ) )
            else:
                z.append( n * math.ceil(   math.log(weight[i], (1+epsilon))  ) )
        return tuple([i - z[0] for i in z])

    # get/compute important constants
    p = problem.nr_obj
    epsilon_dash = 0.5*epsilon
    beta = (1 + epsilon_dash) * alpha
    c = (epsilon_dash * LB) / (beta  * UB)

    convexParetoSet = _empty_set(problem, epsilon, alpha)
    target = Guarantee.multiplicative(1 + epsilon)

    first = solve(problem, WeightedSum([1 for _ in range(p)]))
    convexParetoSet.record(first)

    # initialize outer approximation with initial solution
    outer_approximation, v_max = initial_outer_approximation(problem, first)

    # get extreme points of outer_approximation as list
    vertices = outer_approximation.intersections.tolist()

    # exponents of the investigated weights
    L = set()
    L.add(tuple([ 0 for _ in range(0, p -1)]))

    while len(vertices) > 0: 
        next_vertex = vertices.pop()

        # check if vertex is subset of y == 0 or y == UB -> if yes, skip
        if next_vertex[-1] < TOL and problem.type == "min":
            continue
        if next_vertex[-1] > v_max - TOL and problem.type == "max":
            continue

        # correct vertex
        for i in range(len(next_vertex)-1):
            if next_vertex[i] < 0:
                next_vertex[i] = 0.0
            elif next_vertex[i] > 1:
                next_vertex[i] = 1.0 

        # boundary rounding
        weights = next_vertex[:-1] + [1 - sum(i for i in next_vertex[:-1])]
        w_line, flag = boundary_rounding(weights ,c)

        # grid rounding
        if flag:
            z = grid_rounding_get_exp(w_line, epsilon_dash, epsilon, 1)
        else:
            z = grid_rounding_get_exp(w_line, epsilon_dash, epsilon, 2)       

        # skip if z in L
        if z in L:
            continue

        # skip if the bounds known so far prove that the images found are good enough at this vertex
        weights = np.clip(weights, 0.0, 1.0)
        if meets_target(target, next_vertex[-1], convexParetoSet.bound_at(weights / weights.sum()), problem.type):
            continue

        w_line = [(1+epsilon_dash)**(z[i]) for i in range(p)]

        # solve weighted sum
        solved = solve(problem, WeightedSum( w_line ))
        convexParetoSet.record(solved)
        L.add(z)

        # add halfspace for obtained solution
        outer_approximation.add_halfspaces(np.array([image_halfspace(problem, solved.image)]))

        vertices = outer_approximation.intersections.tolist()

    return convexParetoSet
