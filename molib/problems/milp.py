"""
=======================================================
Multiobjective mixed-integer linear programs
=======================================================

General problem class with exact solvers for all scalarizations of molib. The single-objective programs
are solved with ``scipy.optimize.milp`` (HiGHS), so no commercial solver is required.
"""
from typing import Optional, Sequence, Union

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, hstack, vstack

from molib.core.image import Image
from molib.core.problem import Problem
from molib.core.solve import implements
from molib.scalarizations import (AugmentedWeightedTchebycheff, ElasticConstraint, EpsilonConstraint, Gap,
                                   HybridWeightedSum,
                                   ModifiedWeightedTchebycheff, PascolettiSerafini, WeightedPNorm, WeightedSum,
                                   WeightedTchebycheff)

__all__ = ["MILP"]


class MILP(Problem):
    r"""Multiobjective mixed-integer linear program

        min (max)  C x   s.t.   b_l <= A x <= b_u,   l <= x <= u,   x_j integer for all j with integrality_j = 1.

    The constraints are given in the format of ``scipy.optimize.milp``. All solvers are exact (up to the
    tolerances of HiGHS) and return nondominated images, also for weights with a zero entry. The entries
    of the images are rounded to nine decimals, so that equal images of different solutions coincide.

    Parameters
    ----------
    C : array of shape (nr_obj, n)
        Objective coefficients, one row per objective.
    constraints : LinearConstraint or sequence of LinearConstraint, optional
        Constraints b_l <= A x <= b_u. Equations have b_l = b_u; use np.inf for missing sides.
    bounds : scipy.optimize.Bounds, optional
        Bounds on the variables. Default: x >= 0.
    integrality : int or array of shape (n,), optional
        1 for integer variables and 0 for continuous variables. Default: 0.
    type : str
        "min" or "max".
    LB, UB : float or array of shape (nr_obj,), optional
        Bounds on the entries of all nondominated images. By default, they are computed when they are
        needed, by minimizing and maximizing every objective over the feasible set.
    """

    def __init__(self, C, constraints: Union[LinearConstraint, Sequence[LinearConstraint]] = (),
                 bounds: Optional[Bounds] = None, integrality=0, type: str = "min", LB=None, UB=None):
        if type not in ("min", "max"):
            raise ValueError(f'type must be "min" or "max", got {type!r}')
        self.C = np.atleast_2d(np.asarray(C, dtype=float))
        super().__init__(type, self.C.shape[0])
        n = self.C.shape[1]

        if isinstance(constraints, LinearConstraint):
            constraints = [constraints]
        blocks, lower, upper = [csr_matrix((0, n))], [], []
        for constraint in constraints:
            A = csr_matrix(np.atleast_2d(constraint.A) if isinstance(constraint.A, (list, np.ndarray)) else constraint.A)
            if A.shape[1] != n:
                raise ValueError(f"constraint matrix has {A.shape[1]} columns, but there are {n} variables")
            blocks.append(A)
            lower.append(np.broadcast_to(np.asarray(constraint.lb, dtype=float), (A.shape[0],)))
            upper.append(np.broadcast_to(np.asarray(constraint.ub, dtype=float), (A.shape[0],)))
        self._A = vstack(blocks, format="csr")
        self._b_l = np.concatenate(lower) if lower else np.zeros(0)
        self._b_u = np.concatenate(upper) if upper else np.zeros(0)

        if bounds is None:
            bounds = Bounds(0, np.inf)
        self._l = np.broadcast_to(np.asarray(bounds.lb, dtype=float), (n,))
        self._u = np.broadcast_to(np.asarray(bounds.ub, dtype=float), (n,))
        self._integrality = np.broadcast_to(np.asarray(integrality, dtype=int), (n,))
        if not np.all(np.isin(self._integrality, (0, 1))):
            raise ValueError("integrality must be 0 (continuous) or 1 (integer)")

        self._LB, self._UB = LB, UB

    # ------------------------------------------------------------------ bounds on the images
    def _extreme_values(self, sign: float) -> np.ndarray:
        values = []
        for i, c in enumerate(self.C):
            try:
                x = self._optimize(sign * c)
            except UnboundedError:
                raise ValueError(f"objective {i} is unbounded; pass finite bounds LB and UB") from None
            if x is None:
                raise ValueError("the problem is infeasible")
            values.append(c @ x)
        return np.round(values, 9) + 0.0

    @property
    def LB(self):
        if self._LB is None:
            self._LB = self._extreme_values(1.0)
        return self._LB

    @property
    def UB(self):
        if self._UB is None:
            self._UB = self._extreme_values(-1.0)
        return self._UB

    # ------------------------------------------------------------------ single-objective programs
    def _optimize(self, c, rows=None, lower=None, upper=None) -> Optional[np.ndarray]:
        """Solution of  min c^T (x, t)  subject to the constraints of the problem and
        lower <= rows (x, t) <= upper, or None if the program is infeasible.

        Here, t are free continuous variables; their number is len(c) - n. Only x is returned.
        """
        n, extra = self.C.shape[1], len(c) - self.C.shape[1]
        A = hstack([self._A, csr_matrix((self._A.shape[0], extra))], format="csr")
        b_l, b_u = self._b_l, self._b_u
        if rows is not None:
            m = rows.shape[0]
            A = vstack([A, csr_matrix(rows)], format="csr")
            b_l = np.append(b_l, np.full(m, -np.inf) if lower is None else lower)
            b_u = np.append(b_u, np.full(m, np.inf) if upper is None else upper)

        arguments = dict(
            integrality=np.append(self._integrality, np.zeros(extra, dtype=int)),
            bounds=Bounds(np.append(self._l, np.full(extra, -np.inf)), np.append(self._u, np.full(extra, np.inf))),
            constraints=LinearConstraint(A, b_l, b_u) if A.shape[0] > 0 else None)
        # The presolve of HiGHS (SciPy 1.18.1) reports suboptimal solutions as optimal for some programs with a
        # continuous variable t, see test_optimal_solution_without_presolve. Hence, it is disabled.
        result = milp(c, options={"mip_rel_gap": 0.0, "presolve": False}, **arguments)
        if result.status == 2:
            return None
        if result.status == 3:
            raise UnboundedError("the scalarization is unbounded")
        if result.status != 0:
            raise RuntimeError(f"mixed-integer program could not be solved: {result.message}")

        x = result.x[:n]
        return np.where(self._integrality == 1, np.round(x), x)

    def _sign(self) -> float:
        return 1.0 if self.type == "min" else -1.0

    def _image(self, x: np.ndarray) -> Image:
        return Image(np.round(self.C @ x, 9) + 0.0, solution=x)

    def _nondominated_image(self, x: Optional[np.ndarray]) -> Optional[Image]:
        """Nondominated image that is componentwise at least as good as the image of x.

        Solves the program of Benson (1978): the sum of the objectives is optimized over all solutions
        that are not worse than x in any objective.
        """
        if x is None:
            return None
        D = self._sign() * self.C
        better = self._optimize(D.sum(axis=0), rows=D, upper=D @ x)
        return self._image(x if better is None else better)

    # ------------------------------------------------------------------ solvers
    @implements(WeightedSum)
    def _solve_weighted_sum(self, s: WeightedSum):
        weights = s.weights / max(s.weights.max(), 1e-300)          # scaling for the tolerances of HiGHS
        x = self._optimize(self._sign() * (weights @ self.C))
        if x is None or np.all(weights > 0):                        # optimal solutions are efficient
            return None if x is None else self._image(x)
        return self._nondominated_image(x)

    @implements(WeightedTchebycheff)
    def _solve_weighted_tchebycheff(self, s: WeightedTchebycheff):
        # min t + rho * sum_i w_i d_i  s.t.  t >= w_i d_i  with d = C x - r (min) or d = r - C x (max)
        weights = s.weights / max(s.weights.max(), 1e-300)
        D = self._sign() * weights[:, None] * self.C
        r = self._sign() * weights * s.reference_point
        x = self._optimize(np.append(s.augmentation * D.sum(axis=0), 1.0),
                           rows=np.c_[D, -np.ones(self.nr_obj)], upper=r)
        return self._nondominated_image(x)

    @implements(EpsilonConstraint)
    def _solve_epsilon_constraint(self, s: EpsilonConstraint):
        others = np.arange(self.nr_obj) != s.objective
        D = self._sign() * self.C
        x = self._optimize(D[s.objective], rows=D[others], upper=self._sign() * s.bounds[others])
        return self._nondominated_image(x)

    @implements(Gap)
    def _solve_gap(self, s: Gap):
        # min t  s.t.  t >= f_i / b_i, f <= b  (min)  or  min t  s.t.  t >= -f_i / b_i, f >= b  (max)
        D = self._sign() * self.C / s.bounds[:, None]
        p, n = self.C.shape
        x = self._optimize(np.append(np.zeros(n), 1.0),
                           rows=np.r_[np.c_[D, -np.ones(p)], np.c_[D, np.zeros(p)]],
                           upper=np.append(np.zeros(p), np.full(p, self._sign())))
        return self._nondominated_image(x)

    @implements(AugmentedWeightedTchebycheff)
    def _solve_augmented_weighted_tchebycheff(self, s: AugmentedWeightedTchebycheff):
        # min t + rho * sum_i d_i  s.t.  t >= w_i d_i  with d = C x - r (min) or d = r - C x (max)
        scale = s.weights.max() if s.weights.max() > 0 else 1.0     # also scales rho
        weights = s.weights / scale
        x = self._optimize(np.append(s.augmentation / scale * self._sign() * self.C.sum(axis=0), 1.0),
                           rows=np.c_[self._sign() * weights[:, None] * self.C, -np.ones(self.nr_obj)],
                           upper=self._sign() * weights * s.reference_point)
        return self._nondominated_image(x)

    @implements(ModifiedWeightedTchebycheff)
    def _solve_modified_weighted_tchebycheff(self, s: ModifiedWeightedTchebycheff):
        # min t  s.t.  t >= w_i (d_i + rho * sum_j d_j)  with d = C x - r (min) or d = r - C x (max)
        weights = s.weights / max(s.weights.max(), 1e-300)
        M = weights[:, None] * (np.eye(self.nr_obj) + s.augmentation)
        x = self._optimize(np.append(np.zeros(self.C.shape[1]), 1.0),
                           rows=np.c_[self._sign() * M @ self.C, -np.ones(self.nr_obj)],
                           upper=self._sign() * M @ s.reference_point)
        return self._nondominated_image(x)

    @implements(WeightedPNorm)
    def _solve_weighted_p_norm(self, s: WeightedPNorm):
        """Cutting plane method (outer approximation of the norm).

        For v = w * d >= 0 with d = C x - r (min) or d = r - C x (max), every point v' yields the valid
        inequality ||v||_p >= g(v')^T v with the gradient g(v') = (v' / ||v'||_p)^(p-1), which is tight at v'.
        The method stops if the largest right-hand side at the current solution equals its norm up to the
        relative tolerance 1e-7. No image is visited twice, so it is finite for integer programs. For p = 1
        and p = np.inf, the initial inequalities already describe the norm.
        """
        p, n = self.nr_obj, self.C.shape[1]
        s = WeightedPNorm(s.weights / max(s.weights.max(), 1e-300), s.reference_point, s.p)
        D = self._sign() * s.weights[:, None] * self.C
        r = self._sign() * s.weights * s.reference_point
        G = np.vstack([np.eye(p), np.full(p, p ** (1.0 / s.p - 1.0))])
        while True:
            x = self._optimize(np.append(np.zeros(n), 1.0), rows=np.c_[G @ D, -np.ones(len(G))], upper=G @ r)
            if x is None:
                return None
            v = s.weighted_deviations(self.C @ x, self.type)[0]
            norm = s.value(self.C @ x, self.type)[0]
            if norm <= (1 + 1e-7) * np.max(G @ v):
                return self._nondominated_image(x)
            G = np.vstack([G, (v / norm) ** (s.p - 1.0)])

    @implements(PascolettiSerafini)
    def _solve_pascoletti_serafini(self, s: PascolettiSerafini):
        # min t  s.t.  C x - t r <= a  (min)  or  -C x - t r <= -a  (max)
        r = s.search_direction / s.search_direction.max()
        x = self._optimize(np.append(np.zeros(self.C.shape[1]), 1.0),
                           rows=np.c_[self._sign() * self.C, -r], upper=self._sign() * s.reference_point)
        return self._nondominated_image(x)

    @implements(HybridWeightedSum)
    def _solve_hybrid_weighted_sum(self, s: HybridWeightedSum):
        weights = s.weights / max(s.weights.max(), 1e-300)
        D = self._sign() * self.C
        x = self._optimize(weights @ D, rows=D, upper=self._sign() * s.bounds)
        return self._nondominated_image(x)

    @implements(ElasticConstraint)
    def _solve_elastic_constraint(self, s: ElasticConstraint):
        # min f_k + sum_j mu_j t_j  s.t.  f_j - t_j <= b_j, t_j >= 0  (min), with -f and -b for max
        others = np.arange(self.nr_obj) != s.objective
        D = self._sign() * self.C
        m, n = self.nr_obj - 1, self.C.shape[1]
        x = self._optimize(np.append(D[s.objective], s.penalties[others]),
                           rows=np.r_[np.c_[D[others], -np.eye(m)], np.c_[np.zeros((m, n)), -np.eye(m)]],
                           upper=np.append(self._sign() * s.bounds[others], np.zeros(m)))
        return self._nondominated_image(x)


class UnboundedError(ValueError):
    """A single-objective program is unbounded."""
