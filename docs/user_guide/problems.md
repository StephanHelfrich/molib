# Problems

A multiobjective optimization problem is an instance of a subclass of
{class}`~molib.core.problem.Problem`. Every problem has

- `type`: `"min"` or `"max"`; all objectives are minimized or all are maximized,
- `nr_obj`: the number of objectives,
- `LB`, `UB`: lower and upper bounds on every component of every nondominated image (scalars or
  vectors of length `nr_obj`); {meth}`~molib.core.problem.Problem.get_bounds` returns them as
  vectors.

Images are instances of {class}`~molib.core.image.Image`, a read-only NumPy array with the
additional attribute `solutions`.

## Problems shipped with molib

| Class | Sense | Solvers | Guarantee of the weighted sum |
|---|---|---|---|
| {class}`~molib.problems.image_set.ImageSetExact` | min or max | all scalarizations of molib (enumeration) | exact |
| {class}`~molib.problems.image_set.ImageSet` | min or max | as above, but a random image within the factor `solution_quality_weighted_sum` for the weighted sum | multiplicative (default 2) |
| {class}`~molib.problems.knapsack.KnapsackExact` | max | weighted sum (dynamic programming) | exact |
| {class}`~molib.problems.knapsack.KnapsackGreedy` | max | weighted sum (greedy) | multiplicative(2) |
| {class}`~molib.problems.milp.MILP` | min or max | all scalarizations of molib (HiGHS) | exact, or according to `mip_rel_gap` |
| `TravelingSalesman*` | min | weighted sum (double tree, Christofides, ...) | depends on the class |

The image set problems are mainly intended for experiments and tests: they solve every
scalarization by enumeration, so results can be compared with brute force.

```python
import numpy as np
from molib.problems import knapsack as kp

profits, weights, capacity = kp.get_knapsack_instance(30, 2, seed=0)
problem = kp.KnapsackExact(profits, weights, capacity)
```

## General mixed-integer linear programs

{class}`~molib.problems.milp.MILP` represents a general multiobjective mixed-integer linear program.
The constraints are given in the format of {func}`scipy.optimize.milp`, which also solves all
scalarizations. Hence, every algorithm of molib can be applied without implementing a solver:

```python
import numpy as np
from scipy.optimize import Bounds, LinearConstraint
from molib.algorithms.exact_methods import generic_upper_bound
from molib.problems.milp import MILP

# max (3 x_1 + x_2, x_1 + 4 x_2)  s.t.  x_1 + x_2 <= 4,  0 <= x <= 3,  x integer
problem = MILP([[3, 1], [1, 4]], LinearConstraint([[1, 1]], -np.inf, 4), Bounds(0, 3),
               integrality=1, type="max")
images = generic_upper_bound(problem)
```

The weighted p-norm with $1 < p < \infty$ is not linear. It is solved exactly up to a relative tolerance of
$10^{-7}$ with a cutting plane method, so one call of `solve` can require several mixed-integer programs.

If `LB` and `UB` are not given, they are computed when they are needed. The approximation algorithms
and the outer approximation methods require positive images. With continuous variables, the
nondominated set is infinite in general; then use `generic_upper_bound` only with a `target` or positive
`approximation_thresholds`.

Large programs can be solved with a relative gap or a time limit for every single program. The results contain the
dual bounds of HiGHS, so the error of the returned set is still known:

```python
from molib.core import Guarantee

problem = MILP(C, constraints, bounds, integrality=1, mip_rel_gap=0.01)
images = generic_upper_bound(problem, target=Guarantee.additive(5))
images.additive_error()
```

With a time limit, the solvers have no guarantee in advance, so the approximation algorithms cannot be used.

`KnapsackGreedy` returns the value of the linear relaxation as upper bound, and the heuristics for the traveling
salesman problem return a lower bound based on the minimum spanning tree.
