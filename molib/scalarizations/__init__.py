"""
==============
Scalarizations
==============

Single-objective substitute problems of a multiobjective optimization problem. A scalarization
object only holds its parameters and knows its value and feasibility in the image space. How
a scalarization is solved for a concrete problem is decided by ``molib.core.solve``.
"""
from .base import Scalarization
from .epsilon_constraint import EpsilonConstraint
from .gap import Gap
from .weighted_sum import WeightedSum
from .weighted_tchebycheff import WeightedTchebycheff

__all__ = ["EpsilonConstraint", "Gap", "Scalarization", "WeightedSum", "WeightedTchebycheff"]
