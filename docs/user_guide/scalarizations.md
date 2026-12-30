# Scalarizations

A scalarization is a single-objective substitute problem. In molib, a scalarization object only
holds its parameters. It knows its value and feasibility in the image space, but not how it is
solved for a concrete problem; this is the task of {func}`~molib.core.solve.solve`.

| Class | Minimization problem | Maximization problem |
|---|---|---|
| {class}`~molib.scalarizations.WeightedSum` | $\min_x \sum_i w_i f_i(x)$ | $\max_x \sum_i w_i f_i(x)$ |
| {class}`~molib.scalarizations.WeightedTchebycheff` | $\min_x \max_i w_i (f_i(x) - r_i) + \rho \sum_i w_i (f_i(x) - r_i)$ | $\min_x \max_i w_i (r_i - f_i(x)) + \rho \sum_i w_i (r_i - f_i(x))$ |
| {class}`~molib.scalarizations.AugmentedWeightedTchebycheff` | $\min_x \max_i w_i (f_i(x) - r_i) + \rho \sum_i (f_i(x) - r_i)$, $\rho > 0$ | $\min_x \max_i w_i (r_i - f_i(x)) + \rho \sum_i (r_i - f_i(x))$, $\rho > 0$ |
| {class}`~molib.scalarizations.ModifiedAugmentedWeightedTchebycheff` | $\min_x \max_i w_i (f_i(x) - r_i) + \rho \sum_i w_i (f_i(x) - r_i)$, $\rho > 0$ | $\min_x \max_i w_i (r_i - f_i(x)) + \rho \sum_i w_i (r_i - f_i(x))$, $\rho > 0$ |
| {class}`~molib.scalarizations.ModifiedWeightedTchebycheff` | $\min_x \max_i w_i (f_i(x) - r_i + \rho \sum_j (f_j(x) - r_j))$ | $\min_x \max_i w_i (r_i - f_i(x) + \rho \sum_j (r_j - f_j(x)))$ |
| {class}`~molib.scalarizations.WeightedPNorm` | $\min_x \left(\sum_i (w_i (f_i(x) - r_i))^p\right)^{1/p}$ | $\min_x \left(\sum_i (w_i (r_i - f_i(x)))^p\right)^{1/p}$ |
| {class}`~molib.scalarizations.PascolettiSerafini` | $\min_{x,t} t$ s.t. $f(x) \le a + t r$ | $\min_{x,t} t$ s.t. $f(x) \ge a - t r$ |
| {class}`~molib.scalarizations.EpsilonConstraint` | $\min_x f_k(x)$ s.t. $f_j(x) \le b_j$, $j \ne k$ | $\max_x f_k(x)$ s.t. $f_j(x) \ge b_j$, $j \ne k$ |
| {class}`~molib.scalarizations.ElasticConstraint` | $\min_x f_k(x) + \sum_{j \ne k} \mu_j \max(0, f_j(x) - b_j)$ | $\max_x f_k(x) - \sum_{j \ne k} \mu_j \max(0, b_j - f_j(x))$ |
| {class}`~molib.scalarizations.HybridWeightedSum` | $\min_x \sum_i w_i f_i(x)$ s.t. $f_i(x) \le b_i$ for all $i$ | $\max_x \sum_i w_i f_i(x)$ s.t. $f_i(x) \ge b_i$ for all $i$ |
| {class}`~molib.scalarizations.Gap` | find $x$ with $f_i(x) \le b_i$ for all $i$ | find $x$ with $f_i(x) \ge b_i$ for all $i$ |

For the gap problem, a solver with guarantee $\alpha$ may violate the bounds by the factor $\alpha$. It
returns `None` only if no image satisfies the bounds.

## Relations between the scalarizations

- `WeightedPNorm` has the same optimal solutions as `WeightedSum` for $p = 1$ and as `WeightedTchebycheff`
  without augmentation for $p = \infty$ (`np.inf`).
- `ModifiedAugmentedWeightedTchebycheff` is `WeightedTchebycheff` with $\rho > 0$ and uses the same solvers. In
  `AugmentedWeightedTchebycheff` (Steuer and Choo, 1983), the augmentation term does not contain the weights. In
  `ModifiedWeightedTchebycheff` (Kaliszewski, 1987), the sum is part of the maximum instead.
- `PascolettiSerafini` contains `WeightedTchebycheff` without augmentation ($r_i = 1 / w_i$) and
  `EpsilonConstraint` ($r$ is the $k$-th unit vector).
- `HybridWeightedSum` with unit weights and the image of a solution $x'$ as bounds is the problem of
  Benson (1978), which decides whether $x'$ is efficient.
- `WeightedTchebycheff` accepts every reference point. With a point that images can improve on, it is the
  achievement scalarizing function of Wierzbicki (1980).

## Interpretation in the sense of the problem

A scalarization is always interpreted in the optimization sense of the problem it is applied to:
`WeightedSum(w)` minimizes for a minimization problem and maximizes for a maximization problem.
Problems are never negated. The method `direction(sense)` returns the optimization direction of
the scalarization itself; the scalarizations that measure the distance to a reference point
(`WeightedTchebycheff`, `AugmentedWeightedTchebycheff`,
`ModifiedAugmentedWeightedTchebycheff`, `ModifiedWeightedTchebycheff`, `WeightedPNorm`, `PascolettiSerafini`) are always
minimized.

```python
import numpy as np
from molib.scalarizations import WeightedSum, WeightedTchebycheff

Y = np.array([[1.0, 5.0], [2.0, 2.0], [5.0, 1.0]])
s = WeightedTchebycheff([0.5, 0.5], reference_point=[0, 0])
s.value(Y, "min")          # array([2.5, 1. , 2.5])
s.best_index(Y, "min")     # 1, ties are broken lexicographically
```

The reason for not negating problems is that multiplicative approximation guarantees are not
invariant under negation (see {doc}`solving`).

## Implementing a new scalarization

A new scalarization is a subclass of {class}`~molib.scalarizations.Scalarization` that implements
`direction`, `value`, and, if it has additional constraints, `feasible` and `validate`. With
`for_search_zone`, it can also be used in the generic upper bound method. No
problem or algorithm has to be changed; a problem supports the new scalarization as soon as it
registers a solver for it (see {doc}`custom_problems`).