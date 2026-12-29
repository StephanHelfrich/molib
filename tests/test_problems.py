import networkx as nx
import numpy as np
import pytest

from molib.core import solve
from molib.problems import Traveling_Salesman_as_MST
from molib.problems import knapsack as kp
from molib.problems import traveling_salesman as tsp
from molib.scalarizations import WeightedSum


def knapsack_uniform(seed):
    return kp.get_knapsack_instance(10, 2, seed=seed)


def knapsack_conflicting(seed):
    return kp.get_knapsack_instance(10, 3, seed=seed, method="conflicting")


def traveling_salesman(seed):
    return tsp.get_traveling_salesman_instance(6, 2, seed=seed)


@pytest.mark.parametrize("generator", [knapsack_uniform, knapsack_conflicting, traveling_salesman])
def test_generators_are_reproducible_and_keep_the_global_random_state(generator):
    np.random.seed(7)
    expected = np.random.random(3)
    np.random.seed(7)
    first, second, other = generator(0), generator(0), generator(1)
    assert np.array_equal(np.random.random(3), expected)
    assert all(np.array_equal(a, b) for a, b in zip(first, second))
    assert not np.array_equal(first[0], other[0])


def test_knapsack_generator_rejects_invalid_methods():
    with pytest.raises(ValueError, match="uniform"):
        kp.get_knapsack_instance(10, 3, method="xyz")
    with pytest.raises(ValueError, match="three objectives"):
        kp.get_knapsack_instance(10, 2, method="conflicting")


@pytest.mark.parametrize("seed", range(5))
def test_minimum_spanning_tree(seed):
    C, _ = tsp.get_traveling_salesman_instance(12, 2, seed=seed)
    weights = np.array([0.3, 0.7])
    tree = nx.minimum_spanning_tree(nx.from_numpy_array(C @ weights))
    result = solve(Traveling_Salesman_as_MST(C), WeightedSum(weights))
    assert len(result.image.solutions[0]) == 11
    assert np.isclose(result.value, tree.size(weight="weight"))
