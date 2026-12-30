"""Augmented weighted Tchebycheff scalarization."""
import numpy as np

from .base import Scalarization, _as_vector, _check_length, _check_sense, _deviations

__all__ = ["AugmentedWeightedTchebycheff"]


class AugmentedWeightedTchebycheff(Scalarization):
    r"""Augmented weighted Tchebycheff scalarization of Steuer and Choo (1983) (always minimized).

    For a minimization problem with reference point r below all images,

        min_x  max_i w_i (f_i(x) - r_i)  +  augmentation * \sum_i (f_i(x) - r_i).

    For a maximization problem with reference point r above all images, f_i(x) - r_i is replaced
    by r_i - f_i(x). In contrast to ``ModifiedAugmentedWeightedTchebycheff``, the augmentation term does
    not contain the weights. Hence, every optimal solution is efficient, also for weights with a zero entry.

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
        self.weights = _as_vector(weights, "weights")
        self.reference_point = _as_vector(reference_point, "reference_point")
        self.augmentation = float(augmentation)
        if np.any(self.weights < 0):
            raise ValueError("weights must be nonnegative")
        if not self.augmentation > 0:
            raise ValueError("augmentation must be positive")
        if len(self.weights) != len(self.reference_point):
            raise ValueError("weights and reference_point must have the same length")

    @classmethod
    def for_search_zone(cls, bound, reference_point, sense: str, augmentation: float = 1e-6):
        """Weights w_i = 1 / abs(bound_i - r_i) (normalized), as for ``WeightedTchebycheff``.

        Here, ``augmentation`` is relative to the smallest weight, i.e. rho = augmentation * min_i w_i, so
        that the augmentation term stays small if the ranges of the objectives differ strongly. The optimal
        image lies in the search zone if the augmentation is sufficiently small relative to the differences
        of the Tchebycheff values.
        """
        _check_sense(sense)
        reference_point = _as_vector(reference_point, "reference_point")
        weights = 1.0 / np.abs(_as_vector(bound, "bound") - reference_point)
        weights = weights / weights.sum()
        return cls(weights, reference_point, augmentation * weights.min())

    def direction(self, sense: str) -> str:
        _check_sense(sense)
        return "min"

    def value(self, Y, sense: str) -> np.ndarray:
        D = _deviations(Y, self.reference_point, sense)
        return np.max(self.weights * D, axis=1) + self.augmentation * D.sum(axis=1)

    def validate(self, nr_obj: int) -> None:
        _check_length(self.weights, nr_obj, "weights")

    def __repr__(self):
        return (f"AugmentedWeightedTchebycheff(weights={self.weights.tolist()}, "
                f"reference_point={self.reference_point.tolist()}, augmentation={self.augmentation:g})")
