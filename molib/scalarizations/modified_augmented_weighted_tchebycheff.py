"""Modified augmented weighted Tchebycheff scalarization."""
from .weighted_tchebycheff import WeightedTchebycheff

__all__ = ["ModifiedAugmentedWeightedTchebycheff"]


class ModifiedAugmentedWeightedTchebycheff(WeightedTchebycheff):
    r"""Modified augmented weighted Tchebycheff scalarization (always minimized).

    For a minimization problem with reference point r below all images,

        min_x  max_i w_i (f_i(x) - r_i)  +  augmentation * \sum_i w_i (f_i(x) - r_i).

    For a maximization problem with reference point r above all images, f_i(x) - r_i is replaced
    by r_i - f_i(x). In contrast to the augmented weighted Tchebycheff scalarization of Steuer and Choo
    (1983), the weights are also part of the augmentation term, cf. T. Holzmann, J. C. Smith. "Solving
    discrete multi-objective optimization problems using modified augmented weighted Tchebychev
    scalarizations." European Journal of Operational Research 271(2):436-449, 2018. With positive
    weights, every optimal solution is efficient.

    It is the special case augmentation > 0 of ``WeightedTchebycheff``. Hence, every solver for
    ``WeightedTchebycheff`` is also used for this class.

    Parameters
    ----------
    weights : sequence of float
        Nonnegative weights, one per objective.
    reference_point : sequence of float
        Reference point r.
    augmentation : float
        Augmentation parameter rho > 0.
    """

    def __init__(self, weights, reference_point, augmentation: float = 1e-6):
        super().__init__(weights, reference_point, augmentation)
        if not self.augmentation > 0:
            raise ValueError("augmentation must be positive")
