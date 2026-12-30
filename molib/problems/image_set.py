"""Problems that are given by an explicit list of images."""
import numpy as np

from molib.core.image import Image
from molib.core.problem import Problem
from molib.core.solve import ScalarizationResult, implements
from molib.scalarizations import (AugmentedWeightedTchebycheff, ElasticConstraint, EpsilonConstraint, Gap,
                                   HybridWeightedSum,
                                   ModifiedWeightedTchebycheff, PascolettiSerafini, WeightedPNorm, WeightedSum,
                                   WeightedTchebycheff)


class _EnumeratedProblem(Problem):
    """Problem given by the rows of Y, with exact solvers by enumeration for all scalarizations of
    molib except the weighted sum.

    Ties are broken lexicographically, so the returned images are nondominated. The solution of an
    image is its row index.
    """

    def __init__(self, Y: np.ndarray, type: str = "min"):
        super().__init__(type, Y.shape[1])
        self.Y = Y
        self.LB = np.min(Y[Y > 0])
        self.UB = np.max(Y[Y > 0])

    def _best_image(self, s):
        i = s.best_index(self.Y, self.type)
        return None if i is None else Image(self.Y[i], solution=i)

    @implements(WeightedTchebycheff)
    def _solve_weighted_tchebycheff(self, s: WeightedTchebycheff) -> Image:
        return self._best_image(s)

    @implements(AugmentedWeightedTchebycheff)
    def _solve_augmented_weighted_tchebycheff(self, s: AugmentedWeightedTchebycheff) -> Image:
        return self._best_image(s)

    @implements(ModifiedWeightedTchebycheff)
    def _solve_modified_weighted_tchebycheff(self, s: ModifiedWeightedTchebycheff) -> Image:
        return self._best_image(s)

    @implements(WeightedPNorm)
    def _solve_weighted_p_norm(self, s: WeightedPNorm) -> Image:
        return self._best_image(s)

    @implements(PascolettiSerafini)
    def _solve_pascoletti_serafini(self, s: PascolettiSerafini):
        return self._best_image(s)

    @implements(HybridWeightedSum)
    def _solve_hybrid_weighted_sum(self, s: HybridWeightedSum):
        return self._best_image(s)

    @implements(ElasticConstraint)
    def _solve_elastic_constraint(self, s: ElasticConstraint) -> Image:
        return self._best_image(s)

    @implements(EpsilonConstraint)
    def _solve_epsilon_constraint(self, s: EpsilonConstraint):
        return self._best_image(s)

    @implements(Gap)
    def _solve_gap(self, s: Gap):
        # the image is optimal, which the guarantee of a gap solver does not state
        image = self._best_image(s)
        if image is None:
            return None
        value = float(s.value(image, self.type)[0])
        return ScalarizationResult(image, value=value, lower=value, upper=value)


class ImageSet(_EnumeratedProblem):
    """
        Problem that is given by an explicit list of points in the image space. The weighted sum solver returns a
        random image whose weighted sum value is optimal up to the factor solution_quality_weighted_sum >= 1.
    """
    def __init__(self, Y: np.ndarray, type = "min", solution_quality_weighted_sum = 2):
        super().__init__(Y, type)
        self.solution_quality_weighted_sum = solution_quality_weighted_sum

    @implements(WeightedSum, guarantee="solution_quality_weighted_sum")
    def _solve_weighted_sum(self, s: WeightedSum) -> Image:
        values = np.matmul(self.Y, s.weights)

        if self.type == "min":
            candidates = np.where(values <= self.solution_quality_weighted_sum * np.min(values))[0]
        else:
            candidates = np.where(values >= 1 / self.solution_quality_weighted_sum * np.max(values))[0]

        i = np.random.choice(candidates)
        return Image(self.Y[i], solution = i)


class ImageSetExact(_EnumeratedProblem):
    """
        Problem that is given by an explicit list of points in the image space. The weighted sum solver returns an
        optimal image of a lexicographic version of the weighted sum scalarization. Hence, only supported
        nondominated images are returned.
    """
    @implements(WeightedSum)
    def _solve_weighted_sum(self, s: WeightedSum) -> Image:
        return self._best_image(s)
