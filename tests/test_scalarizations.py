import numpy as np
import pytest

from molib.core import solve
from molib.problems.image_set import ImageSetExact
from molib.scalarizations import (AugmentedWeightedTchebycheff, ElasticConstraint, EpsilonConstraint,
                                  HybridWeightedSum,
                                  ModifiedAugmentedWeightedTchebycheff, ModifiedWeightedTchebycheff,
                                  PascolettiSerafini, WeightedPNorm, WeightedSum, WeightedTchebycheff)

from helpers import nondominated_set, random_images

Y = np.array([[1.0, 5.0], [2.0, 2.0], [5.0, 1.0], [3.0, 3.0]])


def test_weighted_sum_follows_problem_sense():
    s = WeightedSum([1, 1])
    assert np.allclose(s.value(Y, "min"), [6, 4, 6, 6])
    assert s.direction("min") == "min" and s.direction("max") == "max"
    assert s.best_index(Y, "min") == 1
    assert s.best_index(Y, "max") == 2      # tie (value 6) broken lexicographically: (5, 1) is largest


def test_weighted_tchebycheff_min_and_max():
    s = WeightedTchebycheff([0.5, 0.5], [0, 0])
    assert np.allclose(s.value(Y, "min"), [2.5, 1.0, 2.5, 1.5])
    assert s.direction("max") == "min"      # always minimized
    t = WeightedTchebycheff([0.5, 0.5], [6, 6])
    assert np.allclose(t.value(Y, "max"), [2.5, 2.0, 2.5, 1.5])
    assert t.best_index(Y, "max") == 3


def test_weighted_tchebycheff_augmentation():
    s = WeightedTchebycheff([1, 1], [0, 0], augmentation=0.1)
    assert np.allclose(s.value([[2, 1]], "min"), [2 + 0.1 * 3])


def test_epsilon_constraint():
    s = EpsilonConstraint(0, [np.inf, 2.5])
    assert np.array_equal(s.feasible(Y, "min"), [False, True, True, False])
    assert s.best_index(Y, "min") == 1
    assert EpsilonConstraint(0, [np.inf, 10]).best_index(Y, "min") == 0
    assert EpsilonConstraint(0, [np.inf, 0.5]).best_index(Y, "min") is None
    m = EpsilonConstraint(1, [2.5, -np.inf])
    assert np.array_equal(m.feasible(Y, "max"), [False, False, True, True])
    assert m.best_index(Y, "max") == 3


def test_augmented_weighted_tchebycheff():
    s = AugmentedWeightedTchebycheff([1, 2], [0, 0], augmentation=0.1)
    assert np.allclose(s.value([[2, 3]], "min"), [6 + 0.1 * (2 + 3)])
    t = AugmentedWeightedTchebycheff([1, 2], [5, 5], augmentation=0.1)
    assert np.allclose(t.value([[3, 2]], "max"), [6 + 0.1 * (2 + 3)])
    # the modified version with equal weights is the same up to the scaling of rho
    modified = ModifiedAugmentedWeightedTchebycheff([2, 2], [0, 0], augmentation=0.1)
    assert np.allclose(AugmentedWeightedTchebycheff([2, 2], [0, 0], 0.2).value(Y, "min"), modified.value(Y, "min"))
    with pytest.raises(ValueError, match="positive"):
        AugmentedWeightedTchebycheff([1, 1], [0, 0], augmentation=0)


def test_modified_augmented_weighted_tchebycheff():
    s = ModifiedAugmentedWeightedTchebycheff([1, 2], [0, 0], augmentation=0.1)
    assert np.allclose(s.value([[2, 3]], "min"), [6 + 0.1 * (2 + 6)])
    t = ModifiedAugmentedWeightedTchebycheff([1, 2], [5, 5], augmentation=0.1)
    assert np.allclose(t.value([[3, 2]], "max"), [6 + 0.1 * (2 + 6)])
    assert repr(s).startswith("ModifiedAugmentedWeightedTchebycheff(")
    with pytest.raises(ValueError, match="positive"):
        ModifiedAugmentedWeightedTchebycheff([1, 1], [0, 0], augmentation=0)


def test_modified_weighted_tchebycheff():
    s = ModifiedWeightedTchebycheff([1, 2], [0, 0], augmentation=0.1)
    assert np.allclose(s.value([[2, 3]], "min"), [2 * (3 + 0.1 * 5)])
    t = ModifiedWeightedTchebycheff([1, 2], [5, 5], augmentation=0.1)
    assert np.allclose(t.value([[3, 2]], "max"), [2 * (3 + 0.1 * 5)])
    assert s.direction("max") == "min"


def test_weighted_p_norm():
    assert np.allclose(WeightedPNorm([1, 2], [1, 1], 2).value([[4, 3]], "min"), [5])     # (3, 2 * 2)
    assert np.allclose(WeightedPNorm([1, 2], [7, 5], 2).value([[4, 3]], "max"), [5])
    assert np.allclose(WeightedPNorm([1, 1], [0, 0], 1e4).value([[1e3, 1e3], [0, 0]], "min"), [1e3, 0], rtol=1e-3)
    with pytest.raises(ValueError, match="reference point"):
        WeightedPNorm([1, 1], [3, 0], 2).value(Y, "min")


@pytest.mark.parametrize("sense", ["min", "max"])
def test_weighted_p_norm_contains_weighted_sum_and_tchebycheff(sense):
    images = random_images(50, 3, seed=0)
    r = images.min(axis=0) if sense == "min" else images.max(axis=0)
    w = np.array([1.0, 2.0, 3.0])
    shift = w @ r if sense == "min" else -w @ r
    sign = 1 if sense == "min" else -1
    assert np.allclose(WeightedPNorm(w, r, 1).value(images, sense), sign * WeightedSum(w).value(images, sense) - shift)
    assert np.allclose(WeightedPNorm(w, r, np.inf).value(images, sense), WeightedTchebycheff(w, r).value(images, sense))


def test_pascoletti_serafini():
    s = PascolettiSerafini([2, 1], [1, 2])
    assert np.allclose(s.value([[5, 5], [1, 0]], "min"), [3, -0.5])
    assert np.allclose(PascolettiSerafini([5, 5], [1, 2]).value([[2, 1]], "max"), [3])
    # contains the weighted Tchebycheff and the epsilon-constraint scalarization
    assert np.allclose(PascolettiSerafini([0, 0], [1, 0.5]).value(Y, "min"),
                       WeightedTchebycheff([1, 2], [0, 0]).value(Y, "min"))
    s, e = PascolettiSerafini([0, 2.5], [1, 0]), EpsilonConstraint(0, [np.inf, 2.5])
    assert np.array_equal(s.feasible(Y, "min"), e.feasible(Y, "min"))
    assert s.best_index(Y, "min") == e.best_index(Y, "min")


@pytest.mark.parametrize("sense", ["min", "max"])
def test_hybrid_weighted_sum_decides_efficiency(sense):
    images = random_images(40, 3, seed=2, high=15)
    N = nondominated_set(images, sense)
    problem = ImageSetExact(images, sense)
    for y in images:
        image = solve(problem, HybridWeightedSum([1, 1, 1], y)).image
        assert tuple(image.tolist()) in N
        assert (image.tolist() == y.tolist()) == (tuple(y) in N)
    outside = images.min(axis=0) - 1 if sense == "min" else images.max(axis=0) + 1
    assert not solve(problem, HybridWeightedSum([1, 1, 1], outside)).found


def test_elastic_constraint():
    s = ElasticConstraint(0, [np.inf, 2.5], 2)
    assert np.allclose(s.value(Y, "min"), [1 + 2 * 2.5, 2, 5, 3 + 2 * 0.5])
    assert np.allclose(ElasticConstraint(0, [0, 2.5], [0, 2]).value(Y, "max"), [1, 2 - 2 * 0.5, 5 - 2 * 1.5, 3])
    assert np.all(s.feasible(Y, "min"))
    # a small penalty violates the bound, a large one does not
    assert ElasticConstraint(0, [np.inf, 2.5], 0.1).best_index(Y, "min") == 0
    assert ElasticConstraint(0, [np.inf, 2.5], 100).best_index(Y, "min") == 1


@pytest.mark.parametrize("make", [
    lambda: ModifiedWeightedTchebycheff([1, 1], [0, 0], -1), lambda: ModifiedWeightedTchebycheff([1, -1], [0, 0]),
    lambda: WeightedPNorm([1, 1], [0, 0], 0.5), lambda: WeightedPNorm([1, 1], [0, 0], np.nan),
    lambda: WeightedPNorm([1, 1], [0], 2), lambda: PascolettiSerafini([0, 0], [0, 0]),
    lambda: PascolettiSerafini([0, 0], [1, -1]), lambda: HybridWeightedSum([1, 1], [1]),
    lambda: ElasticConstraint(2, [1, 1], 1), lambda: ElasticConstraint(0, [1, 1], -1),
    lambda: ElasticConstraint(0, [1, 1], np.inf)])
def test_validation_of_parameters(make):
    with pytest.raises(ValueError):
        make()


@pytest.mark.parametrize("s", [
    AugmentedWeightedTchebycheff([1, 1], [0, 0]), ModifiedWeightedTchebycheff([1, 1], [0, 0]),
    WeightedPNorm([1, 1], [0, 0], 2), PascolettiSerafini([0, 0], [1, 1]),
    HybridWeightedSum([1, 1], [1, 1]), ElasticConstraint(0, [1, 1], 1)], ids=lambda s: type(s).__name__)
def test_number_of_objectives(s):
    s.validate(2)
    with pytest.raises(ValueError, match="objectives"):
        s.validate(3)


def test_validation():
    with pytest.raises(ValueError):
        WeightedSum([1, -1])
    with pytest.raises(ValueError):
        WeightedTchebycheff([1, 1], [0, 0, 0])
    with pytest.raises(ValueError):
        WeightedTchebycheff([1, 1], [0, 0], augmentation=-1)
    with pytest.raises(ValueError):
        EpsilonConstraint(2, [1, 1])
    with pytest.raises(ValueError):
        WeightedSum([1, 1]).validate(3)
    with pytest.raises(ValueError):
        WeightedSum([1, 1]).value(Y, "minimize")