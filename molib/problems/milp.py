"""
=======================================================
Multiobjective mixed-integer linear programs
=======================================================

General problem class with exact solvers for all scalarizations of molib. The single-objective programs
are solved with ``scipy.optimize.milp`` (HiGHS), so no commercial solver is required.
"""
from typing import NamedTuple, Optional, Sequence, Union

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, hstack, vstack

from molib.core.image import Image
from molib.core.problem import Problem
from molib.core.guarantees import Guarantee
from molib.core.solve import ScalarizationResult, implements
from molib.scalarizations import (AugmentedWeightedTchebycheff, ElasticConstraint, EpsilonConstraint, Gap,
                                   HybridWeightedSum,
                                   ModifiedWeightedTchebycheff, PascolettiSerafini, WeightedPNorm, WeightedSum,
                                   WeightedTchebycheff)

__all__ = ["MILP"]


class _Solution(NamedTuple):
    """Solution of a single-objective program (minimization)."""
    x: Optional[np.ndarray]     # None if no solution was found
    bound: float                # lower bound on the optimal value, np.inf if infeasible
    status: str                 # "solved", "infeasible" or "time_limit"


def _gap_guarantee(minimized: bool = False):
    """Guarantee of a solver for the gap and time limit of the problem. The scalarization is minimized for
    all problems (``minimized``) or has the optimization direction of the problem."""
    def guarantee(problem) -> Guarantee:
        if problem.time_limit is not None:
            return Guarantee.none()
        return Guarantee.from_mip_gap(problem.mip_rel_gap, "min" if minimized else problem.type)
    return guarantee


class MILP(Problem):
    r"""Multiobjective mixed-integer linear program

        min (max)  C x   s.t.   b_l <= A x <= b_u,   l <= x <= u,   x_j integer for all j with integrality_j = 1.

    The constraints are given in the format of ``scipy.optimize.milp``. By default, all solvers are exact (up to
    the tolerances of HiGHS) and return nondominated images, also for weights with a zero entry. The entries
    of the images are rounded to nine decimals, so that equal images of different solutions coincide.

    Every result contains the dual bound of HiGHS as bound on the optimal value of the scalarization. With a
    positive ``mip_rel_gap`` or a ``time_limit``, the images need not be optimal or nondominated, but the
    algorithms use these bounds, so the error of the returned set is known.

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
    mip_rel_gap : float
        Relative gap ``|value - bound| / |value|`` at which HiGHS stops. The solvers then have the guarantee
        ``Guarantee.from_mip_gap(mip_rel_gap)``, which requires nonnegative values of the scalarization.
    time_limit : float, optional
        Time limit in seconds for each single-objective program. The solvers then have no guarantee
        in advance, so algorithms that require a factor cannot be used.
    """

    def __init__(self, C, constraints: Union[LinearConstraint, Sequence[LinearConstraint]] = (),
                 bounds: Optional[Bounds] = None, integrality=0, type: str = "min", LB=None, UB=None,
                 mip_rel_gap: float = 0.0, time_limit: Optional[float] = None):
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

        if not mip_rel_gap >= 0:
            raise ValueError(f"mip_rel_gap must be nonnegative, got {mip_rel_gap}")
        if time_limit is not None and not time_limit > 0:
            raise ValueError(f"time_limit must be positive, got {time_limit}")
        self.mip_rel_gap, self.time_limit = float(mip_rel_gap), time_limit

        self._LB, self._UB = LB, UB

    # ------------------------------------------------------------------ bounds on the images
    def _extreme_values(self, sign: float) -> np.ndarray:
        values = []
        for i, c in enumerate(self.C):
            try:
                solution = self._optimize(sign * c)
            except UnboundedError:
                raise ValueError(f"objective {i} is unbounded; pass finite bounds LB and UB") from None
            if solution.status == "infeasible":
                raise ValueError("the problem is infeasible")
            if self.mip_rel_gap == 0 and solution.status == "solved":
                values.append(c @ solution.x)
            elif np.isfinite(solution.bound):
                values.append(sign * solution.bound)
            else:
                raise ValueError(f"no bound on objective {i} within the time limit; pass LB and UB")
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
    def _optimize(self, c, rows=None, lower=None, upper=None, constant: float = 0.0) -> _Solution:
        """Solution of  min c^T (x, t) + constant  subject to the constraints of the problem and
        lower <= rows (x, t) <= upper.

        Here, t are free continuous variables; their number is len(c) - n. Only x is returned. The constant is
        the cost of a variable that is fixed to 1, so that the relative gap refers to the whole objective.
        """
        n, extra = self.C.shape[1], len(c) - self.C.shape[1]
        A = hstack([self._A, csr_matrix((self._A.shape[0], extra))], format="csr")
        b_l, b_u = self._b_l, self._b_u
        if rows is not None:
            m = rows.shape[0]
            A = vstack([A, csr_matrix(rows)], format="csr")
            b_l = np.append(b_l, np.full(m, -np.inf) if lower is None else lower)
            b_u = np.append(b_u, np.full(m, np.inf) if upper is None else upper)

        integrality = np.append(self._integrality, np.zeros(extra, dtype=int))
        l, u = np.append(self._l, np.full(extra, -np.inf)), np.append(self._u, np.full(extra, np.inf))
        if constant != 0:
            c, integrality, l, u = np.append(c, constant), np.append(integrality, 0), np.append(l, 1.0), np.append(u, 1.0)
            A = hstack([A, csr_matrix((A.shape[0], 1))], format="csr")

        arguments = dict(
            integrality=integrality, bounds=Bounds(l, u),
            constraints=LinearConstraint(A, b_l, b_u) if A.shape[0] > 0 else None)
        # The presolve of HiGHS (SciPy 1.18.1) reports suboptimal solutions as optimal for some programs with a
        # continuous variable t, see test_optimal_solution_without_presolve. Hence, it is disabled.
        options = {"mip_rel_gap": self.mip_rel_gap, "presolve": False}
        if self.time_limit is not None:
            options["time_limit"] = self.time_limit
        result = milp(c, options=options, **arguments)
        if result.status == 2:
            return _Solution(None, np.inf, "infeasible")
        if result.status == 3:
            raise UnboundedError("the scalarization is unbounded")
        if result.status not in (0, 1):
            raise RuntimeError(f"mixed-integer program could not be solved: {result.message}")

        status = "solved" if result.status == 0 else "time_limit"
        # there is no dual bound for linear programs, whose optimal value is exact
        bound = getattr(result, "mip_dual_bound", None)
        if bound is None:
            bound = result.fun if result.status == 0 else -np.inf
        if result.x is None:
            return _Solution(None, float(bound), status)
        x = result.x[:n]
        return _Solution(np.where(self._integrality == 1, np.round(x), x), float(bound), status)

    def _sign(self) -> float:
        return 1.0 if self.type == "min" else -1.0

    def _image(self, x: np.ndarray) -> Image:
        return Image(np.round(self.C @ x, 9) + 0.0, solution=x)

    def _nondominated_image(self, x: np.ndarray) -> Image:
        """Image that is componentwise at least as good as the image of x. It is nondominated if the program is
        solved to optimality.

        Solves the program of Benson (1978): the sum of the objectives is optimized over all solutions
        that are not worse than x in any objective.
        """
        D = self._sign() * self.C
        better = self._optimize(D.sum(axis=0), rows=D, upper=D @ x).x
        return self._image(x if better is None else better)

    def _result(self, s, solution: _Solution, scale: float = 1.0, efficient: bool = False) -> Optional[ScalarizationResult]:
        """Result for a scalarization whose value is ``scale`` times the objective value of the program
        (negated if the scalarization is maximized). ``efficient``: optimal solutions are efficient."""
        if solution.status == "infeasible":
            return None
        image = None
        if solution.x is not None:
            optimal = self.mip_rel_gap == 0 and solution.status == "solved"
            image = self._image(solution.x) if efficient and optimal else self._nondominated_image(solution.x)
        if s.direction(self.type) == "min":
            return ScalarizationResult(image, status=solution.status, lower=scale * solution.bound)
        return ScalarizationResult(image, status=solution.status, upper=-scale * solution.bound)

    # ------------------------------------------------------------------ solvers
    # The weights are divided by their maximum because of the tolerances of HiGHS.
    @implements(WeightedSum, guarantee=_gap_guarantee())
    def _solve_weighted_sum(self, s: WeightedSum):
        scale = _scale(s.weights)
        solution = self._optimize(self._sign() * (s.weights / scale @ self.C))
        return self._result(s, solution, scale, efficient=bool(np.all(s.weights > 0)))

    @implements(WeightedTchebycheff, guarantee=_gap_guarantee(minimized=True))
    def _solve_weighted_tchebycheff(self, s: WeightedTchebycheff):
        # min t + rho * sum_i w_i d_i  s.t.  t >= w_i d_i  with d = C x - r (min) or d = r - C x (max)
        scale = _scale(s.weights)
        weights = s.weights / scale
        D = self._sign() * weights[:, None] * self.C
        r = self._sign() * weights * s.reference_point
        solution = self._optimize(np.append(s.augmentation * D.sum(axis=0), 1.0),
                                  rows=np.c_[D, -np.ones(self.nr_obj)], upper=r, constant=-s.augmentation * r.sum())
        return self._result(s, solution, scale)

    @implements(EpsilonConstraint, guarantee=_gap_guarantee())
    def _solve_epsilon_constraint(self, s: EpsilonConstraint):
        others = np.arange(self.nr_obj) != s.objective
        D = self._sign() * self.C
        return self._result(s, self._optimize(D[s.objective], rows=D[others], upper=self._sign() * s.bounds[others]))

    @implements(Gap, guarantee=_gap_guarantee())
    def _solve_gap(self, s: Gap):
        # min t  s.t.  t >= f_i / b_i, f <= b  (min)  or  min t  s.t.  t >= -f_i / b_i, f >= b  (max)
        D = self._sign() * self.C / s.bounds[:, None]
        p, n = self.C.shape
        return self._result(s, self._optimize(np.append(np.zeros(n), 1.0),
                                              rows=np.r_[np.c_[D, -np.ones(p)], np.c_[D, np.zeros(p)]],
                                              upper=np.append(np.zeros(p), np.full(p, self._sign()))))

    @implements(AugmentedWeightedTchebycheff, guarantee=_gap_guarantee(minimized=True))
    def _solve_augmented_weighted_tchebycheff(self, s: AugmentedWeightedTchebycheff):
        # min t + rho * sum_i d_i  s.t.  t >= w_i d_i  with d = C x - r (min) or d = r - C x (max)
        scale = _scale(s.weights)                                   # also scales rho
        weights, rho = s.weights / scale, s.augmentation / scale
        solution = self._optimize(np.append(rho * self._sign() * self.C.sum(axis=0), 1.0),
                                  rows=np.c_[self._sign() * weights[:, None] * self.C, -np.ones(self.nr_obj)],
                                  upper=self._sign() * weights * s.reference_point,
                                  constant=-rho * self._sign() * s.reference_point.sum())
        return self._result(s, solution, scale)

    @implements(ModifiedWeightedTchebycheff, guarantee=_gap_guarantee(minimized=True))
    def _solve_modified_weighted_tchebycheff(self, s: ModifiedWeightedTchebycheff):
        # min t  s.t.  t >= w_i (d_i + rho * sum_j d_j)  with d = C x - r (min) or d = r - C x (max)
        scale = _scale(s.weights)
        M = (s.weights / scale)[:, None] * (np.eye(self.nr_obj) + s.augmentation)
        solution = self._optimize(np.append(np.zeros(self.C.shape[1]), 1.0),
                                  rows=np.c_[self._sign() * M @ self.C, -np.ones(self.nr_obj)],
                                  upper=self._sign() * M @ s.reference_point)
        return self._result(s, solution, scale)

    @implements(WeightedPNorm, guarantee=_gap_guarantee(minimized=True))
    def _solve_weighted_p_norm(self, s: WeightedPNorm):
        """Cutting plane method (outer approximation of the norm).

        For v = w * d >= 0 with d = C x - r (min) or d = r - C x (max), every point v' yields the valid
        inequality ||v||_p >= g(v')^T v with the gradient g(v') = (v' / ||v'||_p)^(p-1), which is tight at v'.
        The method stops if the largest right-hand side at the current solution equals its norm up to the
        relative tolerance 1e-7. No image is visited twice, so it is finite for integer programs. For p = 1
        and p = np.inf, the initial inequalities already describe the norm. Every program is a relaxation, so
        its bound is a lower bound on the norm.
        """
        p, n = self.nr_obj, self.C.shape[1]
        scale = _scale(s.weights)
        scaled = WeightedPNorm(s.weights / scale, s.reference_point, s.p)
        D = self._sign() * scaled.weights[:, None] * self.C
        r = self._sign() * scaled.weights * s.reference_point
        G = np.vstack([np.eye(p), np.full(p, p ** (1.0 / s.p - 1.0))])
        while True:
            solution = self._optimize(np.append(np.zeros(n), 1.0), rows=np.c_[G @ D, -np.ones(len(G))], upper=G @ r)
            if solution.x is None:
                return self._result(s, solution, scale)
            v = scaled.weighted_deviations(self.C @ solution.x, self.type)[0]
            norm = scaled.value(self.C @ solution.x, self.type)[0]
            if norm <= (1 + 1e-7) * np.max(G @ v) or solution.status != "solved":
                return self._result(s, solution, scale)
            G = np.vstack([G, (v / norm) ** (s.p - 1.0)])

    @implements(PascolettiSerafini, guarantee=_gap_guarantee(minimized=True))
    def _solve_pascoletti_serafini(self, s: PascolettiSerafini):
        # min t  s.t.  C x - t r <= a  (min)  or  -C x - t r <= -a  (max)
        scale = s.search_direction.max()
        solution = self._optimize(np.append(np.zeros(self.C.shape[1]), 1.0),
                                  rows=np.c_[self._sign() * self.C, -s.search_direction / scale],
                                  upper=self._sign() * s.reference_point)
        return self._result(s, solution, 1 / scale)

    @implements(HybridWeightedSum, guarantee=_gap_guarantee())
    def _solve_hybrid_weighted_sum(self, s: HybridWeightedSum):
        scale = _scale(s.weights)
        D = self._sign() * self.C
        return self._result(s, self._optimize(s.weights / scale @ D, rows=D, upper=self._sign() * s.bounds), scale)

    @implements(ElasticConstraint, guarantee=_gap_guarantee())
    def _solve_elastic_constraint(self, s: ElasticConstraint):
        # min f_k + sum_j mu_j t_j  s.t.  f_j - t_j <= b_j, t_j >= 0  (min), with -f and -b for max
        others = np.arange(self.nr_obj) != s.objective
        D = self._sign() * self.C
        m, n = self.nr_obj - 1, self.C.shape[1]
        return self._result(s, self._optimize(
            np.append(D[s.objective], s.penalties[others]),
            rows=np.r_[np.c_[D[others], -np.eye(m)], np.c_[np.zeros((m, n)), -np.eye(m)]],
            upper=np.append(self._sign() * s.bounds[others], np.zeros(m))))


def _scale(weights: np.ndarray) -> float:
    return float(weights.max()) if weights.max() > 0 else 1.0


class UnboundedError(ValueError):
    """A single-objective program is unbounded."""
