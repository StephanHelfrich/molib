# Solving scalarizations and guarantees

## The function `solve`

All algorithms of molib solve scalarizations exclusively through
{func}`~molib.core.solve.solve`:

```python
from molib.core import solve
from molib.scalarizations import WeightedSum

result = solve(problem, WeightedSum([0.5, 0.5]))
result.image          # Image (with solutions) or None
result.value          # value of the scalarization at the image
result.lower          # bounds on the optimal value of the scalarization:
result.upper          # lower <= OPT <= upper
result.runtime        # running time in seconds
```

`solve` selects a solver of the problem for the type of the scalarization, checks a required
guarantee (argument `require`), measures the running time, and returns a
{class}`~molib.core.solve.ScalarizationResult`. If the problem provides no solver for the
scalarization, {class}`~molib.core.solve.UnsupportedScalarizationError` is raised.

{func}`~molib.core.solve.available_solvers` and {func}`~molib.core.solve.solver_info` show which
solvers a problem provides:

```python
from molib.core import available_solvers

for info in available_solvers(problem):
    print(info.scalarization.__name__, info.guarantee, info.name)
```

## Bounds on the optimal value

Every result contains an interval `[lower, upper]` with the optimal value of the scalarization that was
solved. The interval does not depend on the kind of approximation. For a scalarization that is minimized,

- `upper` is at most the value of the image that was found,
- `lower` is the bound of the solver (e.g. the dual bound of a MIP solver). If the solver does not provide one, it
  follows from its guarantee: `value` for an exact solver, `value / alpha` for a multiplicative
  guarantee, `value - delta` for an additive one, and `-inf` without a guarantee.

For maximization, the roles are exchanged. The errors of the image are computed from the interval:

```python
result.additive_error           # value - lower (min) or upper - value (max)
result.multiplicative_factor    # value / lower (min) or upper / value (max)
```

The interval is also available if no image was found, e.g. at a time limit. If the scalarization is
infeasible, both bounds are `inf` (minimization) or `-inf` (maximization). The algorithms use the bounds to decide where
further scalarizations have to be solved, see {doc}`algorithms`.

## Guarantees

A guarantee is a property of a solver for a combination of problem and scalarization. Let OPT be
the optimal value of the scalarization and VAL the value of the returned image, both in the
optimization direction of the scalarization.

| Guarantee | Minimization | Maximization |
|---|---|---|
| `Guarantee.exact()` | VAL = OPT | VAL = OPT |
| `Guarantee.multiplicative(alpha)` | VAL $\le \alpha \cdot$ OPT | VAL $\ge$ OPT $/ \alpha$ |
| `Guarantee.additive(delta)` | VAL $\le$ OPT $+ \delta$ | VAL $\ge$ OPT $- \delta$ |
| `Guarantee.none()` | no statement | no statement |

It is a promise that holds before the scalarization is solved, whereas the bounds describe the result of one call.

The MIP gap is not a separate kind of guarantee, but a stopping criterion that leads to one of them. MIP
solvers divide the relative gap by the value found and not by the bound. Hence, the relative gap $\gamma$ yields
the factor $1 / (1 - \gamma)$ for minimization and $1 + \gamma$ for maximization
(`Guarantee.from_mip_gap(gamma, direction)`), provided that the values are nonnegative. The absolute gap $\delta$ yields
`Guarantee.additive(delta)`.

Multiplicative guarantees require nonnegative values and are defined in the original
optimization direction; they are not invariant under negation of the objectives. For this
reason, molib never negates a problem.

An algorithm that relies on a guarantee passes it to `solve`:

```python
from molib.core import Guarantee

solve(problem, WeightedSum([1, 1]), require=Guarantee.multiplicative(2))
```

If the solver of the problem does not provide the required guarantee,
{class}`~molib.core.solve.GuaranteeNotSatisfiedError` is raised before the solver is called.

The exact algorithms do not require a guarantee. If the solver is not exact, they return an approximation set
whose error follows from the bounds. If the solver yields no bounds at all, they issue an
{class}`~molib.core.solve.InexactSolverWarning`. To turn this warning into an error, use

```python
import warnings
from molib.core import InexactSolverWarning

warnings.simplefilter("error", InexactSolverWarning)
```

## Recording calls

```python
from molib.core import record_solves

with record_solves() as log:
    images = dichotomic_search(problem)
log.nr_calls, log.total_runtime, log.calls_by_scalarization()
```

`record_solves` records every call of `solve` in the block, including the calls inside
algorithms. Blocks can be nested.