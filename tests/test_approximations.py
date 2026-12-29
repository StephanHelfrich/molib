"""Tests of the approximation algorithms: every algorithm has to respect its guarantee."""
import numpy as np
import pytest

from molib.algorithms.approximations import (approximate_dichotomy, approximate_outer_approximation,
                                             diakonikolas_yannakakis, grid_approximation, papadimitriou_yannakakis)
from molib.core import (Guarantee, GuaranteeNotSatisfiedError, Image, Problem, UnsupportedScalarizationError,
                        implements, record_solves, solve)
from molib.core.quality_indicators import get_epsilon_convex_indicator, get_epsilon_indicator
from molib.problems import knapsack as kp, traveling_salesman as tsp
from molib.problems.image_set import ImageSet, ImageSetExact
from molib.scalarizations import Gap, WeightedSum

from helpers import nondominated_set, random_images


def image_set(Y, sense, alpha, seed=0):
    np.random.seed(seed)        # ImageSet returns a random image within the factor alpha
    return ImageSetExact(Y, sense) if alpha == 1 else ImageSet(Y, sense, alpha)


def assert_convex_approximation(result, Y, sense, factor):
    assert get_epsilon_convex_indicator(result, Y, sense) <= factor * (1 + 1e-9)


@pytest.mark.parametrize("sense", ["min", "max"])
@pytest.mark.parametrize("alpha", [1, 2])
@pytest.mark.parametrize("seed", range(10))
def test_approximate_dichotomy(sense, alpha, seed):
    Y = random_images(30, 2, seed)
    result = approximate_dichotomy(image_set(Y, sense, alpha), 0.1)
    assert_convex_approximation(result, Y, sense, 1.1 * alpha)


@pytest.mark.parametrize("sense", ["min", "max"])
def test_approximate_dichotomy_large_epsilon(sense):
    # epsilon * LB / UB > 1: the interval of weights must not be reversed
    Y = np.array([[2.0, 3.0], [3.0, 2.0]])
    assert_convex_approximation(approximate_dichotomy(image_set(Y, sense, 1), 4), Y, sense, 5)


@pytest.mark.parametrize("sense", ["min", "max"])
@pytest.mark.parametrize("p", [2, 3])
@pytest.mark.parametrize("alpha", [1, 2, 3])
@pytest.mark.parametrize("seed", range(5))
def test_approximate_outer_approximation_with_tight_bounds(sense, p, alpha, seed):
    # ImageSet sets UB to the largest entry of Y
    Y = random_images(30, p, seed)
    result = approximate_outer_approximation(image_set(Y, sense, alpha), 0.25)
    assert_convex_approximation(result, Y, sense, 1.25 * alpha)


@pytest.mark.parametrize("sense", ["min", "max"])
@pytest.mark.parametrize("algorithm", [grid_approximation, diakonikolas_yannakakis])
def test_grid_algorithms(algorithm, sense):
    Y = random_images(30, 2, seed=2, high=10)
    assert_convex_approximation(algorithm(image_set(Y, sense, 2), 0.5), Y, sense, 3)


@pytest.mark.parametrize("sense", ["min", "max"])
@pytest.mark.parametrize("p, epsilon", [(2, 0.1), (2, 0.5), (3, 1)])
@pytest.mark.parametrize("alpha", [1, 2])
def test_diakonikolas_yannakakis(sense, p, epsilon, alpha):
    # log-uniform images, such that the entries of an image have different magnitudes
    Y = np.floor(1000 ** np.random.default_rng(p).random((25, p)))
    result = diakonikolas_yannakakis(image_set(Y, sense, alpha), epsilon)
    assert_convex_approximation(result, Y, sense, (1 + epsilon) * alpha)


def test_diakonikolas_yannakakis_number_of_weights_is_logarithmic_in_the_bounds():
    class CountingImageSet(ImageSetExact):
        calls = 0

        @implements(WeightedSum)
        def _solve_weighted_sum(self, s):
            self.calls += 1
            return super()._solve_weighted_sum(s)

    calls = []
    for UB in (2.0**10, 2.0**20):
        problem = CountingImageSet(np.array([[1.0, UB], [UB, 1.0]]))
        assert len(diakonikolas_yannakakis(problem, 0.5)) == 2
        calls.append(problem.calls)
    assert calls[1] <= 2 * calls[0] < 200
    with pytest.raises(ValueError):
        diakonikolas_yannakakis(problem, 0)


def test_knapsack_and_traveling_salesman():
    profits, weights, capacity = kp.get_knapsack_instance(10, 2, seed=0)
    exact = approximate_outer_approximation(kp.KnapsackExact(profits, weights, capacity), 0.1)
    greedy = kp.KnapsackGreedy(profits, weights, capacity)
    for algorithm in (approximate_outer_approximation, approximate_dichotomy):
        # exact is a 1.1-convex approximation set, greedy a 2 * 1.1-convex approximation set
        assert get_epsilon_convex_indicator(algorithm(greedy, 0.1), exact, "max") <= 2.2 + 1e-9

    C, _ = tsp.get_traveling_salesman_instance(7, 2, seed=0)
    lower_bound = approximate_outer_approximation(tsp.TravelingSalesmanSpanningTree(C), 0.1)
    for problem in (tsp.TravelingSalesmanDoubleTree(C), tsp.TravelingSalesmanRefinedDoubleTree(C),
                    tsp.TravelingSalesmanChristofides(C)):
        tours = approximate_outer_approximation(problem, 0.1)
        assert all(sorted(y.solutions[0][:-1]) == list(range(7)) for y in tours)
        # double tree tours cost at most twice the minimum spanning tree, Christofides less
        assert get_epsilon_convex_indicator(tours, lower_bound, "min") <= 2.2 + 1e-9


# ---------------------------------------------------------------------- Papadimitriou, Yannakakis
@pytest.mark.parametrize("sense", ["min", "max"])
@pytest.mark.parametrize("p", [2, 3])
@pytest.mark.parametrize("seed", range(5))
def test_papadimitriou_yannakakis(sense, p, seed):
    Y = random_images(30, p, seed)
    N = nondominated_set(Y, sense)
    result = papadimitriou_yannakakis(ImageSetExact(Y, sense), 0.25)
    assert get_epsilon_indicator(result, N, sense) <= 1.25 + 1e-9


@pytest.mark.parametrize("sense", ["min", "max"])
def test_papadimitriou_yannakakis_attains_bounds(sense):
    # the grid has to cover LB and UB in every objective
    Y = np.array([[1.0, 100.0], [100.0, 1.0]])
    assert len(papadimitriou_yannakakis(ImageSetExact(Y, sense), 0.5)) == 2
    single = np.array([[5.0, 5.0]])
    assert len(papadimitriou_yannakakis(ImageSetExact(single, sense), 0.5)) == 1


def test_gap_of_image_set():
    Y = np.array([[1.0, 4.0], [2.0, 2.0], [2.0, 3.0]])
    problem = ImageSetExact(Y, "min")
    assert solve(problem, Gap([2, 3])).image.tolist() == [2, 2]
    assert not solve(problem, Gap([1, 3])).found
    problem = ImageSetExact(Y, "max")
    assert solve(problem, Gap([2, 2])).image.tolist() == [2, 3]
    assert not solve(problem, Gap([2, 4])).found


# ---------------------------------------------------------------------- selection of the solver
CONVEX_ALGORITHMS = [approximate_dichotomy, diakonikolas_yannakakis,
                     grid_approximation, approximate_outer_approximation]


class ProblemWithoutSolver(Problem):
    def __init__(self, Y):
        super().__init__("min", Y.shape[1])
        self.Y, self.LB, self.UB = Y, Y.min(), Y.max()


class RegisteredProblem(ProblemWithoutSolver):
    @implements(WeightedSum, guarantee=Guarantee.multiplicative(1.5))
    def _solve_weighted_sum(self, s):
        return Image(self.Y[int(np.argmin(self.Y @ s.weights))])


class HeuristicProblem(RegisteredProblem):
    @implements(WeightedSum, guarantee=Guarantee.none())
    def _solve_weighted_sum(self, s):
        return super()._solve_weighted_sum(s)


@pytest.mark.parametrize("algorithm", CONVEX_ALGORITHMS)
def test_registered_solver_is_used(algorithm):
    Y = random_images(30, 2, seed=0, high=10)
    with record_solves() as log:
        result = algorithm(RegisteredProblem(Y), 0.5)
    assert log.nr_calls > 0
    assert_convex_approximation(result, Y, "min", 1.5 * 1.5)


@pytest.mark.parametrize("algorithm", CONVEX_ALGORITHMS)
def test_missing_solver_or_guarantee_raises(algorithm):
    Y = random_images(30, 2, seed=0, high=10)
    with pytest.raises(UnsupportedScalarizationError, match="no solver for WeightedSum"):
        algorithm(ProblemWithoutSolver(Y), 0.5)
    with pytest.raises(GuaranteeNotSatisfiedError):
        algorithm(HeuristicProblem(Y), 0.5)


def test_missing_gap_solver_raises():
    with pytest.raises(UnsupportedScalarizationError, match="no solver for Gap"):
        papadimitriou_yannakakis(RegisteredProblem(random_images(5, 2, seed=0)), 0.5)
