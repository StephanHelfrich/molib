# Algorithms

| Function | Module | Scalarization | Result |
|---|---|---|---|
| {func}`~molib.algorithms.exact_methods.dichotomic_search.dichotomic_search` | exact methods | weighted sum (exact) | all extreme supported nondominated images (two objectives) |
| {func}`~molib.algorithms.exact_methods.outer_approximation.dual_outer_approximation` | exact methods | weighted sum (exact) | all extreme supported nondominated images |
| {func}`~molib.algorithms.exact_methods.generic_upper_bound.generic_upper_bound` | exact methods | weighted Tchebycheff, epsilon-constraint, or another one (exact) | all nondominated images; a representation with `approximation_thresholds` |
| {func}`~molib.algorithms.approximations.approximate_convex_pareto_set.approximate_dichotomy` | approximations | weighted sum ($\alpha$-approximate) | $(1+\varepsilon)\alpha$-convex approximation set (two objectives) |
| {func}`~molib.algorithms.approximations.approximate_convex_pareto_set.diakonikolas_yannakakis` | approximations | weighted sum ($\alpha$-approximate) | $(1+\varepsilon)\alpha$-convex approximation set |
| {func}`~molib.algorithms.approximations.approximate_convex_pareto_set.grid_approximation` | approximations | weighted sum ($\alpha$-approximate) | $(1+\varepsilon)\alpha$-convex approximation set |
| {func}`~molib.algorithms.approximations.approximate_convex_pareto_set.approximate_outer_approximation` | approximations | weighted sum ($\alpha$-approximate) | $(1+\varepsilon)\alpha$-convex approximation set |
| {func}`~molib.algorithms.approximations.approximate_pareto_set.papadimitriou_yannakakis` | approximations | {class}`gap problem <molib.scalarizations.Gap>` ($\alpha$-approximate) | $(1+\varepsilon)\alpha$-approximation set |

All methods solve their scalarizations with {func}`~molib.core.solve.solve` and check first whether
the problem provides a suitable solver. If the problem provides no solver for the scalarization,
{class}`~molib.core.solve.UnsupportedScalarizationError` is raised. The approximation algorithms take the
factor $\alpha$ from the guarantee of the solver and raise
{class}`~molib.core.solve.GuaranteeNotSatisfiedError` if it is neither exact nor multiplicative.

## Exact methods

The exact methods issue an {class}`~molib.core.solve.InexactSolverWarning` if the solver of the
problem is not exact, and then continue with the images that this solver returns.

The **dichotomic search** of Aneja and Nair (1979) and the **dual outer approximation** of
Ehrgott, Löhne and Shao (2012) and Bökler and Mutzel (2015) assume that the weighted sum solver
returns nondominated images also for weights with a zero entry, e.g. by lexicographic
tie-breaking. Otherwise, the images found for such weights may be weakly nondominated only.

The **generic upper bound method** of Klamroth, Lacour and Vanderpooten (2015) explores the
search zones of local upper bounds with a scalarization that can be chosen, see below. It
supports minimization and maximization, approximation thresholds, initial images (e.g. from a
weighted sum sweep), and a time limit. With `return_upper_bound_set=True`, it also returns the
final {class}`~molib.core.local_upper_bound.LocalUpperBoundSet`, whose non-verified local upper
bounds describe the region that has not been explored.

The bounds `LB` and `UB` of the generic upper bound method must contain all nondominated images.
For three or more objectives, the componentwise maximum of the lexicographically optimal images
is in general not an upper bound on the nadir point.

### Scalarization of the generic upper bound method

By default, the method uses the augmented weighted Tchebycheff scalarization, or the
epsilon-constraint scalarization if the problem only provides a solver for the latter. The argument
`scalarization` selects it explicitly:

```python
from molib.algorithms.exact_methods import generic_upper_bound
from molib.scalarizations import EpsilonConstraint

generic_upper_bound(problem, scalarization=EpsilonConstraint,
                    scalarization_options={"objective": 1, "delta": 0.5})
```

Search zones are open sets, so the epsilon-constraint scalarization requires that every objective $j \ne k$ is
better than its bound by at least `delta`. Images whose entries differ by less than `delta` can be
missed; for integer images, every value between 0 and 1 is suitable.

`HybridWeightedSum` (options `weights` and `delta`), `AugmentedWeightedTchebycheff`, `ModifiedWeightedTchebycheff` and
`ModifiedAugmentedWeightedTchebycheff` (option `augmentation`) and
`PascolettiSerafini` can be selected in the same way.

Other variants can be used without changing the algorithm: a scalarization has to implement the class
method {meth}`~molib.scalarizations.Scalarization.for_search_zone`, which returns the scalarization for a
given local upper bound, and the problem has to register a solver for it. A variant with a different
objective function should be derived from {class}`~molib.scalarizations.Scalarization` and not from
`WeightedTchebycheff`, because solvers for a scalarization are also used for its subclasses.

## Approximation methods

- `approximate_dichotomy`: C. Bazgan, A. Herzel, S. Ruzika, C. Thielen and D. Vanderpooten. "An
  Approximation Algorithm for a General Class of Parametric Optimization Problems." Journal of
  Combinatorial Optimization 43, 2022, pp. 1328-1358.
- `diakonikolas_yannakakis`: I. Diakonikolas. "Approximation of Multiobjective Optimization Problems." PhD thesis,
  Columbia University, 2011.
- `grid_approximation`: S. Helfrich, A. Herzel, S. Ruzika and C. Thielen. "An Approximation Algorithm for a
  General Class of Multi-Parametric Optimization Problems." Journal of Combinatorial Optimization 44,
  2022, pp. 1459-1494.
- `approximate_outer_approximation`, an approximate variant of the dual outer approximation: S. Helfrich. "Approximation and
  Scalarization in Multiobjective Optimization." PhD thesis, RPTU Kaiserslautern-Landau.
- `papadimitriou_yannakakis`: C. Papadimitriou and M. Yannakakis. "On the Approximability of
  Trade-offs and Optimal Access of Web Sources." Proceedings of the 41st Annual IEEE Symposium on the
  Foundations of Computer Science (FOCS), 2000, pp. 86-92.
