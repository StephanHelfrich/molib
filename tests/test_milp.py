"""Tests of the general MILP: comparison with enumeration of all integer solutions."""
import itertools

import numpy as np
import pytest
from scipy.optimize import Bounds, LinearConstraint

from molib.algorithms.approximations import (approximate_dichotomy, approximate_outer_approximation,
                                             diakonikolas_yannakakis, grid_approximation, papadimitriou_yannakakis)
from molib.algorithms.exact_methods import (dichotomic_search, dual_outer_approximation,
                                            dual_outer_approximation_double_description, generic_upper_bound)
from molib.core import EXACT, available_solvers, solve
from molib.core.quality_indicators import get_epsilon_convex_indicator, get_epsilon_indicator
from molib.problems import knapsack as kp
from molib.problems.image_set import ImageSetExact
from molib.problems.milp import MILP
from molib.scalarizations import (AugmentedWeightedTchebycheff, ElasticConstraint, EpsilonConstraint, Gap,
                                   HybridWeightedSum,
                                   ModifiedAugmentedWeightedTchebycheff,
                                   ModifiedWeightedTchebycheff, PascolettiSerafini, WeightedPNorm, WeightedSum,
                                   WeightedTchebycheff)

from helpers import as_tuples, nondominated_set


def integer_program(p, sense, seed, n=5):
    """Random integer program with 0 <= x <= 2 and the images of all feasible solutions."""
    rng = np.random.default_rng(seed)
    C = rng.integers(1, 20, size=(p, n))
    A = rng.integers(1, 10, size=(2, n))
    b = A.sum(axis=1)
    # covering constraints for minimization, packing constraints for maximization; one unit is
    # fixed, so that all images are positive
    lower = np.full(2, -np.inf) if sense == "max" else b
    upper = b if sense == "max" else np.full(2, np.inf)
    l = np.eye(n)[0]
    problem = MILP(C, LinearConstraint(A, lower, upper), Bounds(l, np.full(n, 2)), integrality=1, type=sense)

    X = np.array([x for x in itertools.product(range(3), repeat=n)
                  if x[0] >= 1 and np.all(A @ x >= lower) and np.all(A @ x <= upper)])
    return problem, (X @ C.T).astype(float)


SENSES = pytest.mark.parametrize("sense", ["min", "max"])
OBJECTIVES = pytest.mark.parametrize("p", [2, 3])


@SENSES
@OBJECTIVES
def test_solvers_match_enumeration(sense, p):
    problem, Y = integer_program(p, sense, seed=1)
    reference = ImageSetExact(Y, sense)
    assert all(info.guarantee == EXACT for info in available_solvers(problem))
    N = nondominated_set(Y, sense)

    ideal, middle = (Y.min(axis=0), np.median(Y, axis=0)) if sense == "min" else (Y.max(axis=0), np.median(Y, axis=0))
    unreachable = 0.5 * ideal if sense == "min" else 2 * ideal
    scalarizations = [WeightedSum(np.arange(1, p + 1)), WeightedSum(np.eye(p)[0]),
                      WeightedTchebycheff(np.arange(1, p + 1), ideal), WeightedTchebycheff(np.ones(p), ideal, 1e-6),
                      EpsilonConstraint(0, middle), EpsilonConstraint(1, unreachable), Gap(middle), Gap(unreachable),
                      *(AugmentedWeightedTchebycheff(1000 * np.arange(1, p + 1), ideal, rho) for rho in (0.01, 100, 2000)),
                      AugmentedWeightedTchebycheff(np.eye(p)[0], ideal, 0.1), AugmentedWeightedTchebycheff(np.zeros(p), ideal, 0.1),
                      ModifiedAugmentedWeightedTchebycheff(np.arange(1, p + 1), ideal, 0.01),
                      ModifiedWeightedTchebycheff(np.arange(1, p + 1), ideal, 0.01),
                      *(WeightedPNorm(np.arange(1, p + 1), ideal, q) for q in (1, 1.5, 2, 10, 100, np.inf)),
                      WeightedPNorm(np.eye(p)[0], ideal, 2),
                      PascolettiSerafini(middle, np.arange(1, p + 1)), PascolettiSerafini(middle, np.eye(p)[0]),
                      PascolettiSerafini(unreachable, np.eye(p)[0]),
                      HybridWeightedSum(np.arange(1, p + 1), middle), HybridWeightedSum(np.eye(p)[0], middle),
                      HybridWeightedSum(np.ones(p), unreachable),
                      *(ElasticConstraint(0, middle, mu) for mu in (0, 0.5, 100)), ElasticConstraint(1, unreachable, 2)]
    for s in scalarizations:
        result, expected = solve(problem, s), solve(reference, s)
        assert result.found == expected.found, s
        if result.found:
            assert np.isclose(result.value, expected.value, atol=1e-5), s
            assert tuple(result.image.tolist()) in N, s
            x = result.image.solutions[0]
            assert np.array_equal(problem.C @ x, np.asarray(result.image))
    assert not solve(problem, Gap(unreachable)).found


@SENSES
def test_bounds(sense):
    problem, Y = integer_program(3, sense, seed=2)
    LB, UB = problem.get_bounds()
    assert np.array_equal(LB, Y.min(axis=0)) and np.array_equal(UB, Y.max(axis=0))


@SENSES
@OBJECTIVES
@pytest.mark.parametrize("seed", range(3))
def test_exact_algorithms(sense, p, seed):
    problem, Y = integer_program(p, sense, seed)
    N = nondominated_set(Y, sense)
    assert as_tuples(generic_upper_bound(problem)) == N
    algorithms = [dual_outer_approximation, dual_outer_approximation_double_description]
    for algorithm in algorithms + ([dichotomic_search] if p == 2 else []):
        result = algorithm(problem)
        assert as_tuples(result) <= N
        assert np.isclose(get_epsilon_convex_indicator(result, Y, sense), 1)


@SENSES
def test_approximation_algorithms(sense):
    problem, Y = integer_program(2, sense, seed=0)
    for algorithm in (approximate_dichotomy, diakonikolas_yannakakis, grid_approximation, approximate_outer_approximation):
        assert get_epsilon_convex_indicator(algorithm(problem, 0.5), Y, sense) <= 1.5 + 1e-9
    assert get_epsilon_indicator(papadimitriou_yannakakis(problem, 0.5), Y, sense) <= 1.5 + 1e-9


def test_knapsack_as_milp():
    profits, weights, capacity = kp.get_knapsack_instance(15, 2, seed=0)
    problem = MILP(profits.T, LinearConstraint(weights, -np.inf, capacity), Bounds(0, 1), integrality=1, type="max",
                   LB=0, UB=profits.sum())
    assert as_tuples(dichotomic_search(problem)) == as_tuples(dichotomic_search(kp.KnapsackExact(profits, weights, capacity)))


def test_continuous_and_mixed_integer_program():
    # min (x_1, x_2)  s.t.  x_1 + x_2 >= 1, 2 x_1 + x_2 >= 1.5, x >= 0: extreme points (0, 1.5), (0.5, 0.5), (1, 0)
    constraint = LinearConstraint([[1, 1], [2, 1]], [1, 1.5], np.inf)
    result = np.array(sorted(as_tuples(dichotomic_search(MILP(np.eye(2), constraint)))))
    assert np.allclose(result, [[0, 1.5], [0.5, 0.5], [1, 0]])
    # x_1 integer: (0.5, 0.5) is not feasible
    result = np.array(sorted(as_tuples(dichotomic_search(MILP(np.eye(2), constraint, integrality=[1, 0])))))
    assert np.allclose(result, [[0, 1.5], [1, 0]])


def test_optimal_solution_without_presolve():
    # with presolve, HiGHS (SciPy 1.18.1) returns the image (105, 178, 178) with the value 53 as optimal
    C = [[7, 81, 30, 94, 44, 77, 7, 91], [43, 85, 93, 51, 63, 93, 84, 51], [61, 66, 76, 92, 82, 99, 70, 47]]
    A = [[19, 2, 1, 5, 6, 16, 12, 14]]
    problem = MILP(C, LinearConstraint(A, 37, np.inf), Bounds(0, 1), integrality=1)
    result = solve(problem, WeightedTchebycheff([0.48443703, 1, 0.80801515], [38, 125, 158]))
    assert np.array_equal(result.image, [142, 157, 190])


def test_weighted_p_norm_with_continuous_variables():
    # projection of the origin onto x_1 + x_2 >= 1 with respect to the weighted Euclidean norm
    problem = MILP(np.eye(2), LinearConstraint([[1, 1]], 1, np.inf))
    result = solve(problem, WeightedPNorm([1, 2], [0, 0], 2))
    assert np.isclose(result.value, np.sqrt(0.8), rtol=1e-6)
    assert np.allclose(result.image, [0.8, 0.2], atol=1e-3)
    with pytest.raises(ValueError, match="reference point"):
        solve(problem, WeightedPNorm([1, 1], [2, 2], 2))


def test_infeasible_unbounded_and_invalid():
    infeasible = MILP(np.eye(2), LinearConstraint([[1, 1]], 3, np.inf), Bounds(0, 1), integrality=1)
    for s in (WeightedSum([1, 1]), WeightedPNorm([1, 1], [0, 0], 2), ElasticConstraint(0, [1, 1], 1)):
        assert not solve(infeasible, s).found
    with pytest.raises(ValueError, match="infeasible"):
        infeasible.get_bounds()
    unbounded = MILP(np.eye(2), type="max")
    with pytest.raises(ValueError, match="unbounded"):
        solve(unbounded, WeightedSum([1, 1]))
    with pytest.raises(ValueError, match="objective 0 is unbounded"):
        unbounded.get_bounds()
    with pytest.raises(ValueError, match="columns"):
        MILP(np.eye(2), LinearConstraint([[1, 1, 1]], 0, 1))
    with pytest.raises(ValueError, match="positive lower bound"):
        approximate_outer_approximation(MILP(np.eye(2), bounds=Bounds(0, 1)), 0.5)
