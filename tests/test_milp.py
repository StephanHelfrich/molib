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
from molib.scalarizations import EpsilonConstraint, Gap, WeightedSum, WeightedTchebycheff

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
                      EpsilonConstraint(0, middle), EpsilonConstraint(1, unreachable), Gap(middle), Gap(unreachable)]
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


def test_infeasible_unbounded_and_invalid():
    infeasible = MILP(np.eye(2), LinearConstraint([[1, 1]], 3, np.inf), Bounds(0, 1), integrality=1)
    assert not solve(infeasible, WeightedSum([1, 1])).found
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
