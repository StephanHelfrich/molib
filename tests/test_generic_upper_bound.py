import numpy as np
import pytest
from scipy.optimize import Bounds, LinearConstraint

from molib.algorithms.exact_methods import generic_upper_bound
from molib.core import Problem, UnsupportedScalarizationError, implements, record_solves
from molib.problems.image_set import ImageSetExact
from molib.problems.milp import MILP
from molib.scalarizations import (AugmentedWeightedTchebycheff, EpsilonConstraint, HybridWeightedSum,
                                  ModifiedAugmentedWeightedTchebycheff,
                                  ModifiedWeightedTchebycheff, PascolettiSerafini, Scalarization, WeightedPNorm, WeightedSum, WeightedTchebycheff)

from helpers import as_tuples, nondominated_set, random_images


class CountingImageSet(ImageSetExact):
    """ImageSet that counts the calls of the weighted Tchebycheff scalarization."""

    def __init__(self, Y, type="min"):
        super().__init__(Y, type)
        self.calls = 0

    @implements(WeightedTchebycheff)
    def _solve_weighted_tchebycheff(self, s):
        self.calls += 1
        return super()._solve_weighted_tchebycheff(s)


@pytest.mark.parametrize("sense", ["min", "max"])
@pytest.mark.parametrize("p", [2, 3, 4])
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("augmentation", [0.0, 1e-6])
def test_exact(sense, p, seed, augmentation):
    Y = random_images(60, p, seed)
    problem = CountingImageSet(Y, type=sense)
    result = generic_upper_bound(problem, LB=Y.min(axis=0), UB=Y.max(axis=0), augmentation=augmentation)
    assert as_tuples(result) == nondominated_set(Y, sense)
    assert problem.calls >= len(result)
    for y in result:
        assert np.array_equal(Y[y.solutions[0]], np.asarray(y))


@pytest.mark.parametrize("sense", ["min", "max"])
def test_problem_bounds_and_initial_images(images_3d, sense):
    problem = ImageSetExact(images_3d, type=sense)
    result = generic_upper_bound(problem, initial_images=images_3d[:10])  # scalar problem.LB / UB
    assert as_tuples(result) == nondominated_set(images_3d, sense)


def test_approximation_thresholds(images_3d):
    problem = ImageSetExact(images_3d)
    approx, lubs = generic_upper_bound(problem, LB=images_3d.min(axis=0), UB=images_3d.max(axis=0),
                                       approximation_thresholds=30, return_upper_bound_set=True)
    assert as_tuples(approx) <= nondominated_set(images_3d)
    assert lubs.nr_nonverified_upper_bounds() == 0


def test_time_limit(images_3d):
    problem = CountingImageSet(images_3d)
    result, lubs = generic_upper_bound(problem, LB=1, UB=99, time_limit=0.0, return_upper_bound_set=True)
    assert result == set() and problem.calls == 0
    assert lubs.nr_nonverified_upper_bounds() == 1


def test_initial_image_outside_bounds(images_3d):
    with pytest.raises(ValueError):
        generic_upper_bound(ImageSetExact(images_3d), LB=1, UB=99, initial_images=[[0, 50, 50]])


# --------------------------------------------------------------------------- other scalarizations
@pytest.mark.parametrize("sense", ["min", "max"])
@pytest.mark.parametrize("p, objective", [(2, 0), (2, 1), (3, 0), (3, 2), (4, 1)])
@pytest.mark.parametrize("seed", range(3))
def test_epsilon_constraint(sense, p, objective, seed):
    Y = random_images(60, p, seed, high=30)         # many equal entries
    with record_solves() as log:
        result = generic_upper_bound(ImageSetExact(Y, type=sense), scalarization=EpsilonConstraint,
                                     scalarization_options={"objective": objective})
    assert as_tuples(result) == nondominated_set(Y, sense)
    assert set(log.calls_by_scalarization()) == {"EpsilonConstraint"}


@pytest.mark.parametrize("sense", ["min", "max"])
def test_epsilon_constraint_with_milp(sense):
    # assignment-like binary program; both scalarizations have to find the same images
    rng = np.random.default_rng(0)
    A = np.kron(np.eye(4), np.ones(3))
    problem = MILP(rng.integers(1, 20, size=(3, 12)), LinearConstraint(A, 1, 1), Bounds(0, 1), integrality=1, type=sense)
    result = generic_upper_bound(problem, scalarization=EpsilonConstraint)
    assert len(result) > 5 and as_tuples(result) == as_tuples(generic_upper_bound(problem))


SEARCH_ZONE_VARIANTS = pytest.mark.parametrize(
    "scalarization", [AugmentedWeightedTchebycheff, HybridWeightedSum, ModifiedAugmentedWeightedTchebycheff,
                      ModifiedWeightedTchebycheff, PascolettiSerafini])


@SEARCH_ZONE_VARIANTS
@pytest.mark.parametrize("sense", ["min", "max"])
@pytest.mark.parametrize("p", [2, 3, 4])
@pytest.mark.parametrize("seed", range(3))
def test_other_scalarizations(scalarization, sense, p, seed):
    Y = random_images(60, p, seed, high=30)
    result = generic_upper_bound(ImageSetExact(Y, type=sense), scalarization=scalarization)
    assert as_tuples(result) == nondominated_set(Y, sense)


@SEARCH_ZONE_VARIANTS
@pytest.mark.parametrize("sense", ["min", "max"])
def test_objectives_with_different_ranges(scalarization, sense):
    Y = random_images(60, 3, seed=0) * [1, 100, 10000]
    problem = ImageSetExact(Y, type=sense)
    result = generic_upper_bound(problem, LB=Y.min(axis=0), UB=Y.max(axis=0), scalarization=scalarization)
    assert as_tuples(result) == nondominated_set(Y, sense)


@SEARCH_ZONE_VARIANTS
@pytest.mark.parametrize("sense", ["min", "max"])
def test_other_scalarizations_with_milp(scalarization, sense):
    rng = np.random.default_rng(1)
    A = np.kron(np.eye(4), np.ones(3))
    C = rng.integers(1, 20, size=(3, 12))
    problem = MILP(C, LinearConstraint(A, 1, 1), Bounds(0, 1), integrality=1, type=sense)
    X = np.array([np.eye(3)[list(c)].ravel() for c in np.ndindex(3, 3, 3, 3)])
    assert as_tuples(generic_upper_bound(problem, scalarization=scalarization)) == nondominated_set(X @ C.T, sense)


class EnumeratedProblem(Problem):
    def __init__(self, Y, type="min"):
        super().__init__(type, Y.shape[1])
        self.Y, self.LB, self.UB = Y, Y.min(axis=0), Y.max(axis=0)


class OnlyEpsilonConstraint(EnumeratedProblem):
    @implements(EpsilonConstraint)
    def _solve_epsilon_constraint(self, s):
        i = s.best_index(self.Y, self.type)
        return None if i is None else self.Y[i]


def test_default_depends_on_available_solvers(images_3d):
    with record_solves() as log:
        assert as_tuples(generic_upper_bound(OnlyEpsilonConstraint(images_3d))) == nondominated_set(images_3d)
        generic_upper_bound(ImageSetExact(images_3d[:5]))
    assert set(log.calls_by_scalarization()) == {"EpsilonConstraint", "WeightedTchebycheff"}
    with pytest.raises(UnsupportedScalarizationError, match="WeightedTchebycheff or EpsilonConstraint"):
        generic_upper_bound(EnumeratedProblem(images_3d))
    with pytest.raises(UnsupportedScalarizationError, match="no solver for WeightedTchebycheff"):
        generic_upper_bound(OnlyEpsilonConstraint(images_3d), scalarization=WeightedTchebycheff)


@pytest.mark.parametrize("sense", ["min", "max"])
def test_custom_variant(images_3d, sense):
    class ModifiedTchebycheff(Scalarization):
        """Modified weighted Tchebycheff: max_i w_i (d_i + rho * sum_j d_j)."""

        def __init__(self, weights, reference_point, rho):
            self.weights, self.reference_point, self.rho = weights, reference_point, rho

        @classmethod
        def for_search_zone(cls, bound, reference_point, sense, rho=1e-6):
            return cls(1 / np.abs(bound - reference_point), reference_point, rho)

        def direction(self, sense):
            return "min"

        def value(self, Y, sense):
            D = np.abs(np.atleast_2d(Y) - self.reference_point)
            return np.max(self.weights * (D + self.rho * D.sum(axis=1, keepdims=True)), axis=1)

    class MyProblem(EnumeratedProblem):
        @implements(ModifiedTchebycheff)
        def _solve_modified(self, s):
            return self.Y[s.best_index(self.Y, self.type)]

    result = generic_upper_bound(MyProblem(images_3d, sense), scalarization=ModifiedTchebycheff,
                                 scalarization_options={"rho": 1e-5})
    assert as_tuples(result) == nondominated_set(images_3d, sense)


def test_unsuitable_scalarization_and_options(images_3d):
    problem = ImageSetExact(images_3d)
    with pytest.raises(NotImplementedError, match="WeightedSum cannot be used"):
        generic_upper_bound(problem, scalarization=WeightedSum)
    with pytest.raises(NotImplementedError, match="WeightedPNorm cannot be used"):
        generic_upper_bound(problem, scalarization=WeightedPNorm)
    with pytest.raises(ValueError, match="delta"):
        generic_upper_bound(problem, scalarization=EpsilonConstraint, scalarization_options={"delta": 0})
