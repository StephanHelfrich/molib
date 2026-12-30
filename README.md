# molib: General Exact and Approximation Methods for Multiobjective Optimization Problems in Python

**molib** is a Python package of general exact and approximation methods for multiobjective
optimization problems. Its algorithms access a problem only through *scalarizations*, such as the
weighted sum, the weighted Tchebycheff or the epsilon-constraint scalarization. A new problem is
usable with an algorithm as soon as it provides a solver for the scalarization that the algorithm
requires.

The package contains

- **exact methods** that compute all nondominated images or all extreme supported nondominated images,
- **approximation methods** that compute (convex) approximation sets with a provable worst-case
  approximation guarantee,
- **problem classes** for explicitly given images, knapsack, the symmetric metric traveling salesman
  problem and general mixed-integer linear programs, and
- **quality indicators** for approximation sets.

For an introduction to and a survey of the approximation of multiobjective optimization problems, we
refer to [[1]](#1).

## Installation

molib requires Python 3.10 or newer, NumPy, SciPy and NetworkX. Install it from the repository:

```bash
git clone https://github.com/StephanHelfrich/molib
cd molib
pip install -e .
```

## Quick start

```python
import numpy as np
from molib.algorithms.exact_methods import generic_upper_bound
from molib.problems.image_set import ImageSetExact

Y = np.random.default_rng(0).integers(1, 100, size=(60, 3)).astype(float)
problem = ImageSetExact(Y)            # explicitly given images, minimization
nondominated = generic_upper_bound(problem)
```

Further examples are in [`examples`](examples), and the user guide is in [`docs`](docs/index.md).

## Implementing your own problem

Combinatorial optimization problems are represented as objects of the class `Problem`, for which problem-specific algorithms (such as an exact or approximate algorithm for the weighted sum scalarization or an exact algorithm for the epsilon constraint scalarization) are implemented as methods and registered with the decorator `implements`.

The following example initializes the symmetric metric traveling salesman problem with the double tree heuristic as an approximate algorithm for the weighted sum scalarization. Here, `guarantee=Guarantee.multiplicative(2)` specifies that the double tree heuristic always returns a 2-approximate Hamiltonian cycle for the single-objective symmetric metric traveling salesman problem induced by the weighted sum scalarization of the given weight vector `weights`. The class `Image` simply wraps a numpy.ndarray to allow storing underlying solutions as attributes.

```python
from collections import defaultdict, deque

import numpy as np

from molib.core import Guarantee, Image, Problem, implements
from molib.scalarizations import WeightedSum

class TravelingSalesmanDoubleTree(Problem):
    def __init__(self, C: np.ndarray):
        '''
        C : ndarray of shape nr_cities x nr_cities x nr_obj specifying the distance matrices
        '''
        super().__init__("min", C.shape[2])

        self.C = C
        self.LB = np.min(self.C[self.C > 0])
        self.UB = C.shape[0] * np.max(self.C[self.C > 0])

    @implements(WeightedSum, guarantee=Guarantee.multiplicative(2))
    def _solve_weighted_sum(self, scalarization: WeightedSum):

        A = np.matmul(self.C, scalarization.weights)

        # determine minimum spanning tree
        T = self.kruskal(A)

        # represent minimum spanning tree via adjacency lists
        Adjazenzlisten = defaultdict(list)
        for [u,v] in T:
            Adjazenzlisten[u].append(v)
            Adjazenzlisten[v].append(u)

        # depth-first-search in mst to obtain hamiltonian path
        T = [0]
        image = np.zeros(self.C.shape[2])

        Q = deque(Adjazenzlisten[0])
        Adjazenzlisten.pop(0)
        while not len(Q) == 0:
            u = Q.pop()
            if u in Adjazenzlisten:
                image = image + self.C[T[-1],u,:]

                T.append(u)

                Q.extend(Adjazenzlisten[u])
                Adjazenzlisten.pop(u)

        # get Hamiltonian cycle
        image = image + self.C[T[-1],0,:]
        T.append(0)

        image = Image(image, solution = T)
        return image

    # Helper function for double tree heuristic
    def kruskal(self,A):
        n,_ = A.shape
        Kanten = sorted([[i,j] for i in range(n-1) for j in range(i+1,n)], key=lambda item: A[item[0]][item[1]])
        T = []

        #Initialize UnionFind Structure
        parent = []
        rank = []
        for node in range(n):
            parent.append(node)
            rank.append(0)

        #check edges (until tree is complete)
        e=0
        for [i,j] in Kanten:
            if e >= n:
                break
            x = self._find(parent, i)
            y = self._find(parent, j)
            if x != y:
                e = e + 1
                T.append((i, j))
                self._apply_union(parent, rank, i, j)
        return T

    def _find(self, parent, i):
        if parent[i] == i:
            return i
        return self._find(parent, parent[i])

    def _apply_union(self, parent, rank, x, y):
        xroot = self._find(parent, x)
        yroot = self._find(parent, y)
        if rank[xroot] < rank[yroot]:
            parent[xroot] = yroot
        elif rank[xroot] > rank[yroot]:
            parent[yroot] = xroot
        else:
            parent[yroot] = xroot
            rank[xroot] += 1
```

All implemented general approximation methods require an object of the class Problem with a registered solver for the appropriate scalarization and raise an error if there is none. For example, the general method to obtain convex approximation sets as presented in [[2]](#2) requires an approximation algorithm for the weighted sum scalarization with bounded approximation guarantee. The double tree heuristic is a 2-approximation algorithm. Hence, we can obtain, for any $\varepsilon > 0$, a $((1 + \varepsilon) \cdot 2)$-convex approximation set for an instance of the symmetric metric traveling salesman problem as follows:

```python
from molib.algorithms.approximations import approximate_convex_pareto_set as apc

# create random instance for 3-objective symmetric metric tsp
import itertools

nr_cities, nr_obj = 10, 3
rng = np.random.default_rng(0)
locations = rng.integers(0, 1000, size = [nr_cities,2,nr_obj], endpoint = True)
C = np.zeros([nr_cities,nr_cities,nr_obj])
for i,j in itertools.combinations(range(nr_cities),2):
    #calculate eucl_dist
    eucl_dist = np.sqrt(np.sum(np.square(locations[i][:][:]-locations[j][:][:]),0))

    # store in matrix C
    C[i,j,:] = eucl_dist
    C[j,i,:] = eucl_dist


# build problem
problem = TravelingSalesmanDoubleTree(C)

# obtain convex approximation set
eps = 0.5
convex_approximation_set = apc.approximate_outer_approximation(problem,eps)

```

The returned set knows its error: `convex_approximation_set.multiplicative_factor()` is at most $(1 + \varepsilon) \cdot 2$ and `convex_approximation_set.additive_error()` is the corresponding additive error. Both follow from bounds on the optimal values of the weighted sums. If a solver knows a better bound than its guarantee, it can return `ScalarizationResult(image, lower=...)`, which reduces the number of weighted sums and the reported error.

## Development

```bash
pip install -e ".[test]"   # then run: pytest
pip install -e ".[docs]"   # then run: python -m sphinx -b html docs docs/_build/html
```

## References

<a id="1">[1]</a>
Herzel, A., Ruzika, S. & Thielen, C. (2021)
Approximation Methods for Multiobjective Optimization Problems: A Survey.
INFORMS Journal on Computing, 33(4), 1284-1299.

<a id="2">[2]</a>
Helfrich, S., Herzel, A., Ruzika, S. & Thielen, C. (2022)
An Approximation Algorithm for a General Class of Multi-Parametric Optimization Problems.
Journal of Combinatorial Optimization, 44, 1459-1494.
