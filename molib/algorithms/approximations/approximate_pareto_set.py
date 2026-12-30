"""
=========================================================================
General Approximation Methods to obtain multiobjective approximation sets
=========================================================================

Implementation of multiobjective approximation algorithms that are applicable
under mild assumptions. Given a multiobjective optimization problem, these methods 
seek to find a set of solutions that, for each possible image, contains a solution
whose image is component-wise at least as good up to a multiplicative factor.

For further information, see 
Herzel, Ruzika, Thielen. "Approximation Methods for Multiobjective Optimization Problems: A Survey"
"""
import itertools
import math

from molib.core.approximation_set import ParetoApproximationSet
from molib.core.guarantees import Guarantee
from molib.core.problem import Problem
from molib.core.solve import multiplicative_factor, solve
from molib.scalarizations import Gap

def papadimitriou_yannakakis(problem: Problem, epsilon: float) -> ParetoApproximationSet:
    """General Approximation Algorithm of Papadimitriou and Yannakakis

    Obtain a multiobjective approximation set by the General Approximation Algorithm of Papadimitriou and Yannakakis presented in [1]_.

    Parameters
    ----------
    problem : Problem
        The instance of the problem for the approximation set should be calculated. It is required that the problem provides
        a solver for ``Gap`` with an exact or multiplicative guarantee alpha (see ``molib.core.solve``).

    epsilon : float
        Indicates the additional loss on the guaranteed approximation factor. Required to be greater than 0.


    Returns
    -------
    ParetoApproximationSet
        Set of images (with solutions) that constitutes a multiobjective '(1 + epsilon) * alpha'-approximation set.
        Its method ``multiplicative_factor()`` returns this factor or a smaller one that follows from the
        boxes without images, and ``additive_error()`` returns the corresponding additive error.

    Notes
    -----
        The gap problem is solved O((log(UB / LB) / epsilon)^nr_obj) times.


    Raises
    ------
    UnsupportedScalarizationError
        If the problem provides no solver for the gap problem.
    GuaranteeNotSatisfiedError
        If the solver has no multiplicative guarantee.



    References
    ----------
    .. [1] Papadimitriou, C. & Yannakakis, M. "On the Approximability of Trade-offs and Optimal Access of Web Sources."
       Proceedings of the 41st Annual IEEE Symposium on the Foundations of Computer Science (FOCS), IEEE, 2000, 86-92
    """

    alpha = multiplicative_factor(problem, Gap)     # raises an error if there is no suitable solver
    LB, UB = problem.get_positive_bounds()
    K = int(math.ceil(math.log(UB / LB, 1 + epsilon)))

    # grid LB = b_0 < ... < b_K with b_K >= UB: every value in [LB, UB] lies between two
    # consecutive grid points, whose ratio is 1 + epsilon
    grid = [(1 + epsilon)**k * LB for k in range(K + 1)]
    grid[-1] = max(grid[-1], UB)

    LB_vector, UB_vector = problem.get_bounds()
    approximation_set = ParetoApproximationSet(sense=problem.type, guarantee=Guarantee.from_factor((1 + epsilon) * alpha),
                                               LB=LB_vector, UB=UB_vector)

    for bounds in itertools.product(grid, repeat = problem.nr_obj):
        gap = Gap(bounds)
        solved = solve(problem, gap)
        if solved.found:
            approximation_set.add(solved.image)
        # boxes without images; if the gap problem is infeasible, the box includes its boundary
        corner = gap.excluded_corner(None, None, solved.bound, problem.type)
        approximation_set.exclude(corner, closed=solved.status == "infeasible")

    return approximation_set
