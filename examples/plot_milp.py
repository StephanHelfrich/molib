"""
A biobjective facility location problem as a general MILP
=========================================================

The class :class:`~molib.problems.milp.MILP` represents a general multiobjective mixed-integer linear
program. It provides exact solvers for all scalarizations of molib, so every algorithm can be applied to
it. Here, facilities are opened and every customer is assigned to an open facility, such that the
total costs and the total emissions are minimized.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import Bounds, LinearConstraint

from molib.algorithms.approximations import approximate_outer_approximation
from molib.algorithms.exact_methods import dichotomic_search, generic_upper_bound
from molib.core import available_solvers, record_solves
from molib.problems.milp import MILP

nr_facilities, nr_customers = 4, 8
rng = np.random.default_rng(1)
opening_costs = rng.integers(30, 60, size=nr_facilities)
costs = rng.integers(5, 40, size=(nr_facilities, nr_customers))
emissions = 45 - costs + rng.integers(0, 15, size=(nr_facilities, nr_customers))

# %%
# The binary variables are y_i (facility i is open), followed by x_ij (customer j is assigned to
# facility i). The constraints are given in the format of :func:`scipy.optimize.milp`.
C = np.array([np.append(opening_costs, costs.ravel()),
              np.append(np.zeros(nr_facilities), emissions.ravel())])

# every customer is assigned to exactly one facility
assignment = np.hstack([np.zeros((nr_customers, nr_facilities)),
                        np.tile(np.eye(nr_customers), nr_facilities)])
# x_ij <= y_i
linking = np.hstack([-np.repeat(np.eye(nr_facilities), nr_customers, axis=0),
                     np.eye(nr_facilities * nr_customers)])

problem = MILP(C, constraints=[LinearConstraint(assignment, 1, 1), LinearConstraint(linking, -np.inf, 0)],
               bounds=Bounds(0, 1), integrality=1, type="min")
print([(info.scalarization.__name__, str(info.guarantee)) for info in available_solvers(problem)])

# %%
# All nondominated images, the extreme supported ones, and a convex approximation set.
results = {}
for name, algorithm in [("nondominated", generic_upper_bound), ("extreme supported", dichotomic_search),
                        ("1.1-convex approximation", lambda problem: approximate_outer_approximation(problem, 0.1))]:
    with record_solves() as log:
        results[name] = np.array(sorted(tuple(y.tolist()) for y in algorithm(problem)))
    print(f"{name}: {len(results[name])} images, {log.nr_calls} scalarizations")

# %%
# Plot the images.
fig, ax = plt.subplots(figsize=(6, 4.5))
for (name, Y), style in zip(results.items(), (dict(marker=".", ls=""), dict(marker="o", fillstyle="none"),
                                              dict(marker="x", ls="", markersize=9))):
    ax.plot(Y[:, 0], Y[:, 1], label=name, **style)
ax.set_xlabel("costs")
ax.set_ylabel("emissions")
ax.legend()
fig.tight_layout()
