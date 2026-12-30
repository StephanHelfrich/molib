"""
Extreme supported images of a biobjective knapsack problem
==========================================================

The dichotomic search computes all extreme supported nondominated images of a biobjective
knapsack problem with the exact dynamic programming solver of
:class:`~molib.problems.knapsack.KnapsackExact`. The same search with the greedy solver of
:class:`~molib.problems.knapsack.KnapsackGreedy`, whose weighted sum guarantee is
multiplicative(2), returns other images. The upper bounds of the greedy solver show how good these images are,
and the convex epsilon indicator compares them with the exact ones.
"""
import matplotlib.pyplot as plt
import numpy as np

from molib.algorithms.exact_methods import dichotomic_search
from molib.core import Guarantee, available_solvers, record_solves
from molib.core.quality_indicators import get_epsilon_convex_indicator
from molib.problems import knapsack as kp

profits, weights, capacity = kp.get_knapsack_instance(40, 2, seed=3)

exact = kp.KnapsackExact(profits, weights, capacity)
greedy = kp.KnapsackGreedy(profits, weights, capacity)
for problem in (exact, greedy):
    print(type(problem).__name__, [(i.scalarization.__name__, str(i.guarantee)) for i in available_solvers(problem)])

# %%
# Run the dichotomic search with both solvers and record the scalarizations. With a target, the search stops
# as soon as the bounds prove the required factor.
with record_solves() as log_exact:
    Y_exact = dichotomic_search(exact)
with record_solves() as log_target:
    Y_target = dichotomic_search(exact, target=Guarantee.multiplicative(1.01))
with record_solves() as log_greedy:
    Y_greedy = dichotomic_search(greedy)
print(f"exact:  {len(Y_exact)} images, {log_exact.nr_calls} weighted sums")
print(f"target: {len(Y_target)} images, {log_target.nr_calls} weighted sums, "
      f"factor at most {Y_target.multiplicative_factor():.4f}")
print(f"greedy: {len(Y_greedy)} images, {log_greedy.nr_calls} weighted sums")

# %%
# Approximation quality of the greedy images: the factor proven by the bounds of the greedy solver, and the
# actual factor with respect to the extreme supported images.
print(f"factor proven by the bounds: {Y_greedy.multiplicative_factor():.4f}")
alpha = get_epsilon_convex_indicator(Y_greedy, Y_exact, "max", method="exact")
print(f"convex epsilon indicator of the greedy images: {alpha:.4f}")

# %%
# Plot both sets of images.
E = np.array(sorted(tuple(np.asarray(y)) for y in Y_exact))
G = np.array(sorted(tuple(np.asarray(y)) for y in Y_greedy))
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.plot(E[:, 0], E[:, 1], "o-", label="exact (extreme supported)")
ax.plot(G[:, 0], G[:, 1], "s", fillstyle="none", label="greedy")
ax.set_xlabel("$f_1$ (maximized)")
ax.set_ylabel("$f_2$ (maximized)")
ax.legend()
fig.tight_layout()