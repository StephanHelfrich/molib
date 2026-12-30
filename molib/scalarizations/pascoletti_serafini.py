"""Pascoletti-Serafini scalarization."""
import numpy as np

from .base import Scalarization, _as_vector, _check_length, _check_sense, _deviations

__all__ = ["PascolettiSerafini"]


class PascolettiSerafini(Scalarization):
    r"""Scalarization of Pascoletti and Serafini (1984) for the natural ordering cone (always minimized).

    For a minimization problem,  min t  s.t.  f(x) <= a + t * r,  t free.
    For a maximization problem,  min t  s.t.  f(x) >= a - t * r,  t free.

    Hence, the value of an image is max_i (f_i(x) - a_i) / r_i over all i with r_i > 0, and an entry
    r_i = 0 yields the constraint f_i(x) <= a_i. The scalarization contains the weighted Tchebycheff
    scalarization without augmentation (r_i = 1 / w_i) and, up to a shift of the value, the
    epsilon-constraint scalarization (r is the k-th unit vector). The point a is arbitrary; it does not
    have to be better than the images.

    Parameters
    ----------
    reference_point : sequence of float
        Point a.
    search_direction : sequence of float
        Nonnegative direction r with at least one positive entry.
    """

    def __init__(self, reference_point, search_direction):
        self.reference_point = _as_vector(reference_point, "reference_point")
        self.search_direction = _as_vector(search_direction, "search_direction")
        if np.any(self.search_direction < 0) or not np.any(self.search_direction > 0):
            raise ValueError("search_direction must be nonnegative with at least one positive entry")
        if len(self.search_direction) != len(self.reference_point):
            raise ValueError("reference_point and search_direction must have the same length")

    @classmethod
    def for_search_zone(cls, bound, reference_point, sense: str):
        """Direction r = abs(bound - a): the value of an image is smaller than 1 exactly in the search zone."""
        _check_sense(sense)
        reference_point = _as_vector(reference_point, "reference_point")
        return cls(reference_point, np.abs(_as_vector(bound, "bound") - reference_point))

    def direction(self, sense: str) -> str:
        _check_sense(sense)
        return "min"

    def value(self, Y, sense: str) -> np.ndarray:
        positive = self.search_direction > 0
        D = _deviations(Y, self.reference_point, sense)
        return np.max(D[:, positive] / self.search_direction[positive], axis=1)

    def feasible(self, Y, sense: str) -> np.ndarray:
        D = _deviations(Y, self.reference_point, sense)
        return np.all(D[:, self.search_direction == 0] <= 0, axis=1)

    def validate(self, nr_obj: int) -> None:
        _check_length(self.reference_point, nr_obj, "reference_point")

    def __repr__(self):
        return (f"PascolettiSerafini(reference_point={self.reference_point.tolist()}, "
                f"search_direction={self.search_direction.tolist()})")
