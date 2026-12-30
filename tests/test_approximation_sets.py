"""Tests of the bounds on the optimal values: the error that an algorithm reports has to be valid, and it must
not exceed the target if the solver is good enough."""
import copy
import itertools

import numpy as np
import pytest
from scipy.optimize import Bounds, LinearConstraint

from molib.algorithms.approximations import (approximate_dichotomy, approximate_outer_approximation,
                                             diakonikolas_yannakakis, grid_approximation, papadimitriou_yannakakis)
from molib.algorithms.exact_methods import (dichotomic_search, dual_outer_approximation,
                                            dual_outer_approximation_double_description, generic_upper_bound)
from molib.core import (ConvexApproximationSet, Guarantee, Image, ParetoApproximationSet, ScalarizationResult,
                        implements, record_solves, solve)
from molib.core.quality_indicators import (get_additive_epsilon_convex_indicator, get_additive_epsilon_indicator,
                                           get_epsilon_convex_indicator_with_nondominated_set, get_epsilon_indicator)
from molib.problems import knapsack as kp, traveling_salesman as tsp
from molib.problems.image_set import ImageSet, ImageSetExact
from molib.problems.milp import MILP
from molib.scalarizations import (AugmentedWeightedTchebycheff, EpsilonConstraint, HybridWeightedSum,
                                  ModifiedWeightedTchebycheff, PascolettiSerafini, WeightedSum, WeightedTchebycheff)

from helpers import as_tuples, nondominated_set, random_images

SENSES = pytest.mark.parametrize("sense", ["min", "max"])
TOL = 1e-6
WEIGHTED_SUM_ALGORITHMS = [dichotomic_search, dual_outer_approximation, dual_outer_approximation_double_description]
TARGETS = [Guarantee.exact(), Guarantee.additive(8), Guarantee.multiplicative(1.2)]


class Inexact(ImageSetExact):
    """Returns a random image within the factor ``alpha`` and a random valid bound within this factor."""

    def __init__(self, Y, type="min", alpha=1.05, seed=0):
        super().__init__(Y, type)
        self.alpha, self.rng = alpha, np.random.default_rng(seed)

    def _solve(self, s):
        Y = self.Y[s.feasible(self.Y, self.type)]
        if len(Y) == 0:
            return None
        values, alpha = s.value(Y, self.type), self.alpha
        if s.direction(self.type) == "min":
            i = self.rng.choice(np.flatnonzero(values <= alpha * values.min()))
            return ScalarizationResult(Image(Y[i]), lower=self.rng.uniform(values[i] / alpha, values.min()))
        i = self.rng.choice(np.flatnonzero(values >= values.max() / alpha))
        return ScalarizationResult(Image(Y[i]), upper=self.rng.uniform(values.max(), alpha * values[i]))

    solve_weighted_sum = implements(WeightedSum, guarantee="alpha")(lambda self, s: self._solve(s))
    _solve_weighted_sum = None
    solve_tchebycheff = implements(WeightedTchebycheff, guarantee="alpha")(lambda self, s: self._solve(s))
    _solve_weighted_tchebycheff = None
    solve_epsilon_constraint = implements(EpsilonConstraint, guarantee="alpha")(lambda self, s: self._solve(s))
    _solve_epsilon_constraint = None
    solve_hybrid = implements(HybridWeightedSum, guarantee="alpha")(lambda self, s: self._solve(s))
    _solve_hybrid_weighted_sum = None


def true_errors(result, Y, sense):
    N = sorted(nondominated_set(Y, sense))
    if result.convex:
        return (get_additive_epsilon_convex_indicator(result, N, sense),
                get_epsilon_convex_indicator_with_nondominated_set(result, N, sense))
    return get_additive_epsilon_indicator(result, N, sense), get_epsilon_indicator(result, N, sense)


def assert_valid(result, Y, sense):
    additive, factor = true_errors(result, Y, sense)
    assert result.additive_error() >= additive - TOL
    assert result.multiplicative_factor() >= factor - TOL


def assert_target(result, target, tol=TOL):
    if target.kind == "multiplicative":
        assert result.multiplicative_factor() <= target.factor + tol
    else:
        assert result.additive_error() <= (target.factor if target.kind == "additive" else 0) + tol


# --------------------------------------------------------------------------- weighted sum
@SENSES
@pytest.mark.parametrize("p", [2, 3])
@pytest.mark.parametrize("target", TARGETS, ids=str)
@pytest.mark.parametrize("algorithm", WEIGHTED_SUM_ALGORITHMS)
@pytest.mark.parametrize("seed", range(3))
def test_weighted_sum_algorithms(algorithm, target, p, sense, seed):
    if algorithm is dichotomic_search and p > 2:
        pytest.skip("two objectives only")
    Y = random_images(60, p, seed, low=20)
    result = algorithm(ImageSetExact(Y, sense), target=target)
    assert isinstance(result, ConvexApproximationSet)
    assert_valid(result, Y, sense)
    assert_target(result, target, tol=1e-4)

    result = algorithm(Inexact(Y, sense, alpha=1.05, seed=seed), target=target)
    assert_valid(result, Y, sense)
    # the error is at most the larger one of the target and the error of the solver, which is a factor
    # of at most 1.05 and at most 5, because the images are smaller than 100
    assert_target(result, Guarantee.multiplicative(1.05) if target.is_exact else target, tol=1e-4)


@SENSES
def test_target_saves_weighted_sums(sense):
    Y = random_images(300, 2, seed=0, high=1000)
    calls = []
    for target in (Guarantee.exact(), Guarantee.additive(5), Guarantee.additive(50)):
        with record_solves() as log:
            dichotomic_search(ImageSetExact(Y, sense), target=target)
        calls.append(log.nr_calls)
    assert calls[0] > calls[1] > calls[2]


@SENSES
def test_bounds_between_solved_weights(sense):
    Y = random_images(60, 3, seed=3)
    result = dual_outer_approximation(Inexact(Y, sense), target=Guarantee.additive(10))
    for w in np.random.default_rng(0).dirichlet(np.ones(3), size=30):
        optimum = (Y @ w).min() if sense == "min" else (Y @ w).max()
        bound = result.bound_at(w)
        assert bound <= optimum + TOL if sense == "min" else bound >= optimum - TOL


def test_error_with_weights_on_the_boundary():
    # the vertices of the weight set with a zero entry have rounding errors
    problem = kp.KnapsackGreedy(*kp.get_knapsack_instance(40, 3, seed=0))
    assert np.isfinite(approximate_outer_approximation(problem, 0.1).additive_error())


# --------------------------------------------------------------------------- search zones
SEARCH_ZONE_SCALARIZATIONS = [WeightedTchebycheff, EpsilonConstraint, HybridWeightedSum, AugmentedWeightedTchebycheff,
                              ModifiedWeightedTchebycheff, PascolettiSerafini]


@SENSES
@pytest.mark.parametrize("p", [2, 3])
@pytest.mark.parametrize("target", TARGETS, ids=str)
@pytest.mark.parametrize("scalarization", SEARCH_ZONE_SCALARIZATIONS)
def test_generic_upper_bound(scalarization, target, p, sense):
    for seed in range(3):
        Y = random_images(50, p, seed, low=20)
        result = generic_upper_bound(ImageSetExact(Y, sense), LB=Y.min(axis=0), UB=Y.max(axis=0),
                                     scalarization=scalarization, target=target)
        assert isinstance(result, ParetoApproximationSet)
        assert_valid(result, Y, sense)
        # the augmentation and delta of the scalarizations cause a small error of the proof
        assert_target(result, target, tol=1e-2)


@SENSES
@pytest.mark.parametrize("p", [2, 3])
@pytest.mark.parametrize("target", TARGETS, ids=str)
@pytest.mark.parametrize("scalarization", [WeightedTchebycheff, EpsilonConstraint, HybridWeightedSum])
def test_generic_upper_bound_with_inexact_solver(scalarization, target, p, sense):
    for seed in range(5):
        Y = random_images(50, p, seed, low=20)
        result = generic_upper_bound(Inexact(Y, sense, 1.05, seed), LB=Y.min(axis=0), UB=Y.max(axis=0),
                                     scalarization=scalarization, target=target)
        assert_valid(result, Y, sense)
        assert np.isfinite(result.additive_error())


@SENSES
@pytest.mark.parametrize("initial", [1, 10])
def test_error_at_time_limit(sense, initial):
    Y = random_images(50, 3, seed=1)
    result = generic_upper_bound(ImageSetExact(Y, sense), initial_images=Y[:initial], time_limit=0)
    assert result and np.isfinite(result.additive_error())
    assert_valid(result, Y, sense)
    empty = generic_upper_bound(ImageSetExact(Y, sense), time_limit=0)
    assert empty == set() and empty.additive_error() == empty.multiplicative_factor() == np.inf


@SENSES
@pytest.mark.parametrize("threshold", [10, 30, 1000])
def test_approximation_thresholds(sense, threshold):
    for seed in range(5):
        Y = random_images(50, 3, seed)
        result = generic_upper_bound(ImageSetExact(Y, sense), approximation_thresholds=threshold)
        assert result                       # also if the threshold exceeds the size of the box
        assert_valid(result, Y, sense)
        assert result.additive_error() <= threshold + 1e-3


# --------------------------------------------------------------------------- approximation algorithms
@SENSES
@pytest.mark.parametrize("algorithm, p", [(approximate_dichotomy, 2), (approximate_outer_approximation, 2),
                                          (approximate_outer_approximation, 3), (diakonikolas_yannakakis, 2),
                                          (grid_approximation, 2)])
def test_approximation_algorithms(algorithm, p, sense):
    Y = random_images(30, p, seed=0, low=5, high=50)
    np.random.seed(0)
    for problem, alpha in ((ImageSetExact(Y, sense), 1), (ImageSet(Y, sense, 1.5), 1.5), (Inexact(Y, sense), 1.05)):
        result = algorithm(problem, 0.3)
        assert_valid(result, Y, sense)
        assert result.multiplicative_factor() <= 1.3 * alpha + TOL
        assert np.isfinite(result.additive_error())


@SENSES
@pytest.mark.parametrize("p", [2, 3])
def test_papadimitriou_yannakakis(p, sense):
    Y = random_images(30, p, seed=0, low=5, high=50)
    result = papadimitriou_yannakakis(ImageSetExact(Y, sense), 0.3)
    assert_valid(result, Y, sense)
    assert result.multiplicative_factor() <= 1.3
    result.guarantee = None                             # the boxes alone prove the factor, too
    assert result.multiplicative_factor() <= 1.3 + TOL


# --------------------------------------------------------------------------- problems
def test_bounds_of_knapsack_and_traveling_salesman():
    for seed in range(5):
        profits, weights, capacity = kp.get_knapsack_instance(12, 2, seed=seed)
        s = WeightedSum([0.3, 0.7])
        optimum = solve(kp.KnapsackExact(profits, weights, capacity), s).value
        result = solve(kp.KnapsackGreedy(profits, weights, capacity), s)
        assert result.value - TOL <= optimum <= result.upper + TOL
        assert result.multiplicative_factor < 2

        C, _ = tsp.get_traveling_salesman_instance(6, 2, seed=seed)
        A = C @ s.weights
        tours = [np.append(0, tour) for tour in np.array(list(itertools.permutations(range(1, 6))))]
        optimum = min(sum(A[t[i], t[(i + 1) % 6]] for i in range(6)) for t in tours)
        for cls in (tsp.TravelingSalesmanDoubleTree, tsp.TravelingSalesmanRefinedDoubleTree, tsp.TravelingSalesmanChristofides):
            result = solve(cls(C), s)
            assert result.lower - TOL <= optimum <= result.value + TOL
            assert result.multiplicative_factor <= 2 + TOL


def test_greedy_knapsack_ignores_items_that_do_not_fit():
    result = solve(kp.KnapsackGreedy(np.array([[9, 9], [1, 2]]), np.array([5, 1]), 2), WeightedSum([1, 1]))
    assert result.image.tolist() == [1, 2] and result.image.solutions == [[1]] and result.upper == 3
    result = solve(kp.KnapsackGreedy(np.array([[9, 9]]), np.array([5]), 2), WeightedSum([1, 1]))
    assert result.image.tolist() == [0, 0]


def assignment_problem(sense, **options):
    rng = np.random.default_rng(1)
    A = np.kron(np.eye(4), np.ones(3))
    C = rng.integers(10, 60, size=(3, 12))
    X = np.array([np.eye(3)[list(c)].ravel() for c in np.ndindex(3, 3, 3, 3)])
    B = rng.integers(1, 10, size=(1, 12))
    feasible = (X @ B[0]) <= 22
    problem = MILP(C, [LinearConstraint(A, 1, 1), LinearConstraint(B, -np.inf, 22)], Bounds(0, 1), integrality=1,
                   type=sense, **options)
    return problem, (X[feasible] @ C.T).astype(float)


@SENSES
@pytest.mark.parametrize("options", [{}, {"mip_rel_gap": 0.2}, {"mip_rel_gap": 0.2, "time_limit": 60}], ids=str)
def test_milp_with_gap(sense, options):
    problem, Y = assignment_problem(sense, **options)
    ideal = Y.min(axis=0) - 1 if sense == "min" else Y.max(axis=0) + 1
    w = np.array([1, 2, 5])
    for s in (WeightedSum(w), WeightedTchebycheff(w, ideal, 0.1), AugmentedWeightedTchebycheff(w, ideal, 0.1),
              ModifiedWeightedTchebycheff(w, ideal, 0.1), PascolettiSerafini(ideal, w), EpsilonConstraint(0, np.median(Y, axis=0)),
              HybridWeightedSum(w, np.median(Y, axis=0))):
        optimum = solve(ImageSetExact(Y, sense), s).value
        result = solve(problem, s)
        assert result.lower - 1e-5 <= optimum <= result.upper + 1e-5, s
        assert result.multiplicative_factor <= (1.25 if options else 1) + 1e-5, s
    for algorithm in (dual_outer_approximation, dual_outer_approximation_double_description, generic_upper_bound):
        result = algorithm(problem, target=Guarantee.additive(5))
        assert as_tuples(result) <= {tuple(y) for y in Y}
        assert_valid(result, Y, sense)
    LB, UB = problem.get_bounds()
    assert np.all(LB <= Y.min(axis=0) + TOL) and np.all(UB >= Y.max(axis=0) - TOL)


def test_milp_time_limit():
    rng = np.random.default_rng(0)
    A = rng.integers(1, 1000, size=(8, 60))
    problem = MILP(rng.integers(1, 1000, size=(2, 60)), LinearConstraint(A, -np.inf, A.sum(axis=1) // 2), Bounds(0, 1),
                   integrality=1, type="max", LB=0, UB=60000, time_limit=0.05)
    result = dichotomic_search(problem, target=Guarantee.multiplicative(1.5))
    if result:                              # depends on the speed of the machine
        assert 1 <= result.multiplicative_factor() < np.inf
    for options in ({"mip_rel_gap": -1}, {"time_limit": 0}):
        with pytest.raises(ValueError):
            MILP(np.eye(2), **options)


def test_continuous_program_with_target():
    # infinitely many nondominated images: x_1 + x_2 = 1
    problem = MILP(np.eye(2), LinearConstraint([[1, 1]], 1, np.inf), Bounds(0, 1))
    result = generic_upper_bound(problem, target=Guarantee.additive(0.1))
    assert 3 <= len(result) <= 30 and result.additive_error() <= 0.1 + TOL


# --------------------------------------------------------------------------- the set
def test_sets_behave_like_sets_of_images():
    result = dichotomic_search(ImageSetExact(random_images(50, 2, seed=0)))
    assert isinstance(result, set) and result == set(result)
    assert type(result | set()) is set and type(result.copy()) is set
    clone = copy.deepcopy(result)
    assert clone == result and clone.additive_error() == result.additive_error()


def test_infeasible_problem_yields_empty_set():
    infeasible = MILP(np.eye(2), LinearConstraint([[1, 1]], 3, np.inf), Bounds(0, 1), integrality=1, LB=0, UB=1)
    for algorithm in WEIGHTED_SUM_ALGORITHMS + [generic_upper_bound]:
        assert algorithm(infeasible) == set()


def test_additive_indicators():
    assert get_additive_epsilon_indicator([[2, 2]], [[1, 3], [3, 1]], "min") == 1
    assert get_additive_epsilon_indicator([[1, 3], [3, 1]], [[2, 2]], "min") == 1
    assert np.isclose(get_additive_epsilon_convex_indicator([[1, 3], [3, 1]], [[2, 2]], "min"), 0)
    assert np.isclose(get_additive_epsilon_convex_indicator([[1, 3], [3, 1]], [[3, 3]], "max"), 1)
    with pytest.raises(ValueError):
        get_additive_epsilon_indicator([[1, 1]], [[1, 1]], "other")
