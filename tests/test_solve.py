import warnings

import numpy as np
import pytest

from molib.algorithms.exact_methods import (dichotomic_search, dual_outer_approximation,
                                            dual_outer_approximation_double_description, generic_upper_bound)
from molib.core import (EXACT, Guarantee, GuaranteeNotSatisfiedError, Image, InexactSolverWarning, Problem,
                        ScalarizationResult, UnsupportedScalarizationError, available_solvers, implements, record_solves, solve,
                        solver_info)
from molib.problems.image_set import ImageSet, ImageSetExact
from molib import scalarizations
from molib.scalarizations import EpsilonConstraint, Gap, WeightedSum, WeightedTchebycheff

from helpers import random_images


# --------------------------------------------------------------------------- test problems
class ApproximateProblem(Problem):
    """Only a solver for the weighted sum, with the factor ``quality`` as guarantee."""

    def __init__(self, Y, quality=1.5):
        super().__init__("min", Y.shape[1])
        self.Y = Y
        self.quality = quality

    @implements(WeightedSum, guarantee="quality")
    def _solve_weighted_sum(self, s):
        i = int(np.argmin(self.Y @ s.weights))
        return Image(self.Y[i], solution=i)


class BoundedSolverProblem(Problem):
    """Registered solver that returns a ScalarizationResult with dual bound (as a MIP solver)."""

    def __init__(self, Y):
        super().__init__("min", Y.shape[1])
        self.Y = Y

    @implements(WeightedSum, guarantee=Guarantee.multiplicative(1.1), name="mip", lexicographic=True)
    def _solve(self, s):
        values = self.Y @ s.weights
        i = int(np.argsort(values)[1])          # second best image, bound = optimal value
        return ScalarizationResult(image=Image(self.Y[i]), status="time_limit",
                                   lower=float(values.min()))


# --------------------------------------------------------------------------- dispatch
def test_registered_solvers_of_image_sets():
    Y = random_images(30, 3, seed=0)
    for problem, ws_guarantee in ((ImageSet(Y, solution_quality_weighted_sum=2), Guarantee.multiplicative(2)),
                                  (ImageSetExact(Y), EXACT)):
        infos = {info.scalarization: info for info in available_solvers(problem)}
        assert all(solver_info(problem, getattr(scalarizations, name)) for name in scalarizations.__all__
                   if name != "Scalarization")
        assert infos[WeightedSum].guarantee == ws_guarantee
        assert infos[WeightedTchebycheff].guarantee == EXACT


@pytest.mark.parametrize("sense", ["min", "max"])
@pytest.mark.parametrize("scalarization", [
    WeightedSum([0.2, 0.3, 0.5]),
    WeightedTchebycheff([0.2, 0.3, 0.5], [0, 0, 0], augmentation=1e-6),
    EpsilonConstraint(0, [np.inf, 60, 60]),
])
def test_solve_matches_brute_force(sense, scalarization):
    Y = random_images(50, 3, seed=1)
    if sense == "max":
        if isinstance(scalarization, WeightedTchebycheff):
            scalarization = WeightedTchebycheff(scalarization.weights, [100, 100, 100], 1e-6)
        if isinstance(scalarization, EpsilonConstraint):
            scalarization = EpsilonConstraint(0, [-np.inf, 40, 40])
    problem = ImageSetExact(Y, type=sense)
    result = solve(problem, scalarization)

    feasible = scalarization.feasible(Y, sense)
    values = scalarization.value(Y[feasible], sense)
    best = values.min() if scalarization.direction(sense) == "min" else values.max()
    assert result.found and result.status == "solved" and result.lower == result.upper == result.value
    assert np.isclose(result.value, best)
    assert np.array_equal(Y[result.image.solutions[0]], np.asarray(result.image))
    assert result.direction == scalarization.direction(sense)
    assert result.scalarization is scalarization and result.runtime >= 0


def test_infeasible_epsilon_constraint():
    Y = random_images(20, 2, seed=2)
    result = solve(ImageSetExact(Y), EpsilonConstraint(0, [np.inf, 0]))
    assert not result.found and result.status == "infeasible" and result.value is None
    assert result.lower == result.upper == np.inf and result.additive_error is None
    result = solve(ImageSetExact(Y, "max"), EpsilonConstraint(0, [-np.inf, 1000]))
    assert not result.found and result.lower == result.upper == -np.inf


def test_guarantee_from_attribute_and_missing_solvers():
    problem = ApproximateProblem(random_images(20, 2, seed=3), quality=1.5)
    info = solver_info(problem, WeightedSum([1, 1]))
    assert info.name == "_solve_weighted_sum" and info.guarantee == Guarantee.multiplicative(1.5)
    assert solver_info(problem, WeightedSum) == info            # also for the type
    assert solver_info(problem, Gap) is None
    assert solve(problem, WeightedSum([1, 1])).found
    with pytest.raises(UnsupportedScalarizationError):
        solve(problem, WeightedTchebycheff([1, 1], [0, 0]))
    with pytest.raises(UnsupportedScalarizationError):
        solve(problem, EpsilonConstraint(0, [np.inf, 50]))


def test_require_guarantee():
    problem = ApproximateProblem(random_images(20, 2, seed=3), quality=1.5)
    assert solve(problem, WeightedSum([1, 1]), require=Guarantee.multiplicative(2)).found
    with pytest.raises(GuaranteeNotSatisfiedError):
        solve(problem, WeightedSum([1, 1]), require=EXACT)


def test_wrong_dimension_and_type():
    problem = ImageSetExact(random_images(10, 2, seed=0))
    with pytest.raises(ValueError):
        solve(problem, WeightedSum([1, 1, 1]))
    with pytest.raises(TypeError):
        solve(problem, [1, 1])


def test_result_of_solver_with_bound():
    Y = random_images(20, 2, seed=4)
    problem = BoundedSolverProblem(Y)
    info = solver_info(problem, WeightedSum([1, 1]))
    assert info.name == "mip" and info.capabilities == {"lexicographic": True}

    result = solve(problem, WeightedSum([1, 1]))
    values = np.sort(Y @ np.ones(2))
    assert result.status == "time_limit"
    assert result.lower == result.bound == values[0]     # set by the solver, not derived from its guarantee
    assert result.upper == result.value == values[1]
    assert np.isclose(result.multiplicative_factor, values[1] / values[0])
    assert np.isclose(result.additive_error, values[1] - values[0])


@pytest.mark.parametrize("guarantee, bounds_min, bounds_max", [
    (EXACT, (12, 12), (12, 12)), (Guarantee.multiplicative(1.5), (8, 12), (12, 18)),
    (Guarantee.additive(2), (10, 12), (12, 14)), (Guarantee.none(), (-np.inf, 12), (12, np.inf))])
def test_bounds_from_guarantee(guarantee, bounds_min, bounds_max):
    class OneImage(Problem):
        @implements(WeightedSum, guarantee=guarantee)
        def _solve_weighted_sum(self, s):
            return Image([4, 8])

        @implements(Gap, guarantee=Guarantee.multiplicative(2))
        def _solve_gap(self, s):
            return Image([4, 8])

    for sense, bounds in (("min", bounds_min), ("max", bounds_max)):
        result = solve(OneImage(sense, 2), WeightedSum([1, 1]))
        assert np.allclose((result.lower, result.upper), bounds)
    # an image within the factor of a gap solver yields a bound only if it satisfies the bounds b
    result = solve(OneImage("min", 2), Gap([4, 8]))
    assert (result.lower, result.upper) == (0, 1)
    result = solve(OneImage("min", 2), Gap([3, 8]))
    assert (result.lower, result.upper) == (0, np.inf)


def test_no_image_and_negative_values():
    class TimeLimit(Problem):
        @implements(WeightedSum)
        def _solve_weighted_sum(self, s):
            return ScalarizationResult(image=None, status="time_limit", lower=3)

        @implements(EpsilonConstraint, guarantee=Guarantee.multiplicative(2))
        def _solve_epsilon_constraint(self, s):
            return Image([-4, 8])

    result = solve(TimeLimit("min", 2), WeightedSum([1, 1]))
    assert not result.found and (result.lower, result.upper) == (3, np.inf) and result.multiplicative_factor is None
    result = solve(TimeLimit("min", 2), EpsilonConstraint(0, [np.inf, 9]))
    assert (result.lower, result.upper) == (-np.inf, -4)            # factors require nonnegative values


def test_subclass_overrides_registered_solver():
    class Inexact(ImageSetExact):
        @implements(WeightedSum, guarantee=Guarantee.multiplicative(3))
        def _solve_weighted_sum(self, s):
            return super()._solve_weighted_sum(s)

    problem = Inexact(random_images(10, 2, seed=0))
    assert solver_info(problem, WeightedSum([1, 1])).guarantee == Guarantee.multiplicative(3)


# --------------------------------------------------------------------------- logging
def test_record_solves_counts_calls_of_algorithms():
    Y = random_images(200, 2, seed=5, high=1000)
    with record_solves() as outer:
        with record_solves() as log:
            result = dichotomic_search(ImageSetExact(Y))
        generic_upper_bound(ImageSetExact(Y), LB=Y.min(axis=0), UB=Y.max(axis=0))
    assert log.nr_calls == 2 * len(result) - 1
    assert log.calls_by_scalarization() == {"WeightedSum": log.nr_calls}
    counts = outer.calls_by_scalarization()
    assert counts["WeightedSum"] == log.nr_calls and counts["WeightedTchebycheff"] > 0
    assert outer.total_runtime >= log.total_runtime >= 0
    # no logging outside of the block
    solve(ImageSetExact(Y), WeightedSum([1, 1]))
    assert outer.nr_calls == sum(counts.values())


# --------------------------------------------------------------------------- solvers without bounds
@pytest.mark.parametrize("algorithm", [dichotomic_search, dual_outer_approximation,
                                       dual_outer_approximation_double_description])
def test_exact_algorithms_warn_for_solvers_without_bounds(algorithm):
    class Heuristic(ApproximateProblem):
        @implements(WeightedSum, guarantee=Guarantee.none())
        def _solve_weighted_sum(self, s):
            return super()._solve_weighted_sum(s)

    Y = random_images(30, 2, seed=0)
    with pytest.warns(InexactSolverWarning, match=algorithm.__name__) as caught:
        result = algorithm(Heuristic(Y))
    assert result and result.multiplicative_factor() == np.inf
    # the outer approximation assumes positive images, which bounds the additive error
    assert np.isinf(result.additive_error()) == (algorithm is dichotomic_search)
    assert len(caught) == 1 and caught[0].filename == __file__      # points to the caller
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        algorithm(ImageSetExact(Y))
        algorithm(ApproximateProblem(Y, quality=1.5))               # the bounds follow from the guarantee


def test_generic_upper_bound_warns_for_solver_without_bounds():
    class InexactTchebycheff(ImageSetExact):
        @implements(WeightedTchebycheff, guarantee=Guarantee.none())
        def _solve_weighted_tchebycheff(self, s):
            return super()._solve_weighted_tchebycheff(s)

    Y = random_images(30, 2, seed=0)
    with pytest.warns(InexactSolverWarning, match="generic_upper_bound") as caught:
        generic_upper_bound(InexactTchebycheff(Y))
    assert len(caught) == 1 and caught[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        generic_upper_bound(ImageSetExact(Y))


# --------------------------------------------------------------------------- missing solvers
@pytest.mark.parametrize("algorithm, scalarization", [
    (dichotomic_search, "WeightedSum"), (dual_outer_approximation, "WeightedSum"),
    (dual_outer_approximation_double_description, "WeightedSum"), (generic_upper_bound, "WeightedTchebycheff")])
def test_exact_algorithms_check_for_solver_first(algorithm, scalarization):
    # neither solvers nor bounds; methods without @implements are not used
    class NoSolver(Problem):
        def weighted_sum(self, weights):
            raise AssertionError("must not be called")

    with pytest.raises(UnsupportedScalarizationError, match=f"@implements.{scalarization}"):
        algorithm(NoSolver("min", 2))
