# Implementing a problem

A new problem is a subclass of {class}`~molib.core.problem.Problem`. Solvers for scalarizations
are methods that are registered with the decorator {func}`~molib.core.solve.implements`:

```python
import numpy as np
from molib.core import Guarantee, Image, Problem, implements
from molib.scalarizations import WeightedSum


class MyProblem(Problem):
    def __init__(self, data):
        super().__init__("min", nr_obj=2)
        self.data = data
        self.LB, self.UB = 1, 1000

    @implements(WeightedSum, guarantee=Guarantee.multiplicative(2))
    def _solve_weighted_sum(self, scalarization: WeightedSum):
        weights = scalarization.weights
        ...                                   # problem-specific algorithm
        return Image(objective_vector, solution=solution)
```

A registered method is called as `method(self, scalarization)` and returns

- an {class}`~molib.core.image.Image` (with the solution in `solutions`),
- `None` if the scalarization has no feasible solution, or
- a {class}`~molib.core.solve.ScalarizationResult`, e.g. to report a status or a bound on the optimal value.

If the algorithm knows a bound on the optimal value, it should return it, because the algorithms of molib stop earlier
and report a smaller error with better bounds:

```python
from molib.core import ScalarizationResult

return ScalarizationResult(Image(objective_vector, solution=solution), lower=lower_bound)
```

For a scalarization that is maximized, the argument is `upper`. The bound refers to the value of the scalarization with
the given weights and constants. Without it, the bound is derived from `guarantee`. If a call misses the
guarantee, e.g. at a time limit, the solver has to set the bound itself (`lower=-np.inf` if it knows none).

The argument `guarantee` of `implements` is a {class}`~molib.core.guarantees.Guarantee`, the name
of an attribute of the problem that holds a multiplicative factor (e.g.
`guarantee="alpha"` for `self.alpha`), or a function that receives the problem and returns a
guarantee. Further keyword arguments of `implements` are stored as `capabilities` of the solver
and can be queried by algorithms.

## Subclasses

A subclass can override a registered solver by registering a method of the same name. For
example, a subclass with a heuristic for the weighted sum:

```python
class MyProblemHeuristic(MyProblem):
    @implements(WeightedSum, guarantee=Guarantee.none())
    def _solve_weighted_sum(self, scalarization):
        ...
```

## Missing solvers

The base class {class}`~molib.core.problem.Problem` provides no solvers, and only methods that are
registered with `implements` are used. All algorithms check at the start whether the problem provides a
solver for the scalarization that they need. Otherwise, they raise
{class}`~molib.core.solve.UnsupportedScalarizationError`:

```text
MyProblem provides no solver for WeightedTchebycheff; register a method of the problem class with
@implements(WeightedTchebycheff, guarantee=...)
```
