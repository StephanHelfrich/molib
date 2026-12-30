"""
==============
Scalarizations
==============

Single-objective substitute problems of a multiobjective optimization problem. A scalarization
object only holds its parameters and knows its value and feasibility in the image space. How
a scalarization is solved for a concrete problem is decided by ``molib.core.solve``.
"""
from .augmented_weighted_tchebycheff import AugmentedWeightedTchebycheff
from .base import Scalarization
from .elastic_constraint import ElasticConstraint
from .epsilon_constraint import EpsilonConstraint
from .gap import Gap
from .hybrid_weighted_sum import HybridWeightedSum
from .modified_augmented_weighted_tchebycheff import ModifiedAugmentedWeightedTchebycheff
from .modified_weighted_tchebycheff import ModifiedWeightedTchebycheff
from .pascoletti_serafini import PascolettiSerafini
from .weighted_p_norm import WeightedPNorm
from .weighted_sum import WeightedSum
from .weighted_tchebycheff import WeightedTchebycheff

__all__ = ["AugmentedWeightedTchebycheff", "ElasticConstraint", "EpsilonConstraint", "Gap",
           "HybridWeightedSum",
           "ModifiedAugmentedWeightedTchebycheff", "ModifiedWeightedTchebycheff",
           "PascolettiSerafini", "Scalarization", "WeightedPNorm", "WeightedSum", "WeightedTchebycheff"]
