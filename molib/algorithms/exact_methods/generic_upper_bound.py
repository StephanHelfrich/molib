"""
==========================
Generic upper bound method
==========================

Computation of the nondominated set of a multiobjective minimization problem by successively
exploring the search zones of local upper bounds with a scalarization, e.g., the (augmented) weighted
Tchebycheff or the epsilon-constraint scalarization, cf.

K. Klamroth, R. Lacour, D. Vanderpooten. "On the representation of the search region in
multi-objective optimization." European Journal of Operational Research 245(3):767-778, 2015.

With positive ``approximation_thresholds``, search zones whose box is small enough are not
explored, and the method returns a representation of the nondominated set whose quality is
controlled by the thresholds. With a ``target``, it returns an approximation set with a guaranteed
error. With ``initial_images`` (e.g., the result of a weighted sum sweep) and a ``time_limit``, the
method can be used as an anytime heuristic.
"""
import time
from functools import partial
from typing import Iterable, Optional, Sequence, Tuple, Type, Union

import numpy as np

from molib.core.approximation_set import ParetoApproximationSet
from molib.core.dominance import leqq, nondominated, strict_leq
from molib.core.guarantees import EXACT, Guarantee
from molib.core.image import Image
from molib.core.local_upper_bound import LocalUpperBoundSet
from molib.core.problem import Problem
from molib.core.solve import (UnsupportedScalarizationError, check_solver, solve, solver_info,
                              warn_missing_bounds)
from molib.scalarizations import EpsilonConstraint, Scalarization, WeightedTchebycheff

__all__ = ["generic_upper_bound"]


def _as_vector(value, p: int, name: str) -> np.ndarray:
    try:
        return np.broadcast_to(np.asarray(value, dtype=float), (p,)).copy()
    except ValueError as err:
        raise ValueError(f"{name} must be a scalar or a vector of length {p}") from err


def _default_scalarization(problem: Problem) -> Type[Scalarization]:
    for scalarization in (WeightedTchebycheff, EpsilonConstraint):
        if solver_info(problem, scalarization) is not None:
            return scalarization
    raise UnsupportedScalarizationError(
        f"{type(problem).__name__} provides no solver for WeightedTchebycheff or EpsilonConstraint; register a "
        f"method of the problem class with @implements(WeightedTchebycheff) or @implements(EpsilonConstraint), "
        f"or pass another scalarization")


def generic_upper_bound(
    problem: Problem,
    LB: Optional[Union[float, Sequence[float]]] = None,
    UB: Optional[Union[float, Sequence[float]]] = None,
    approximation_thresholds: Optional[Union[float, Sequence[float]]] = None,
    initial_images: Optional[Iterable] = None,
    augmentation: Optional[float] = None,
    margin: float = 1.0,
    update_method: str = "ra",
    largest_first: bool = True,
    time_limit: Optional[float] = None,
    return_upper_bound_set: bool = False,
    scalarization: Optional[Type[Scalarization]] = None,
    scalarization_options: Optional[dict] = None,
    target: Guarantee = EXACT,
) -> Union[ParetoApproximationSet, Tuple[ParetoApproximationSet, LocalUpperBoundSet]]:
    r"""Generic upper bound method of Klamroth, Lacour and Vanderpooten (2015).

    The box [LB - margin, UB + margin) is described by a local upper bound set. In each
    iteration, a non-verified local upper bound u is chosen, and a scalarization is solved that finds an
    image z in the search zone {z < u} if there is one (``Scalarization.for_search_zone``). If the
    returned image lies in the search zone, the local upper bound set is updated with z, also if z is not
    optimal. Otherwise, u is verified.

    With a ``target``, e.g. the additive error delta, u is also verified if the bound on the optimal value of the
    scalarization proves that {z < u - delta} contains no image. Then every image in the search zone
    is approximated with the error delta. The bounds of all solves determine the error of the returned set.

    The following scalarizations are available, with the reference point r = LB - margin:

    - ``WeightedTchebycheff`` with weights w_i = 1 / (u_i - r_i). Option ``augmentation`` (default 1e-6).
    - ``EpsilonConstraint``: min f_k(x) s.t. f_j(x) <= u_j - delta for j != k. Options ``objective``
      (index k, default 0) and ``delta`` (default 1e-4). Images whose entries differ by less than
      delta can be missed.
    - ``HybridWeightedSum``: min sum_i w_i f_i(x) s.t. f_i(x) <= u_i - delta for all i. Options ``weights``
      (default 1) and ``delta`` (default 1e-4), with the same restriction.
    - ``ModifiedWeightedTchebycheff`` with the same weights as ``WeightedTchebycheff``. Option
      ``augmentation`` (default 1e-6).
    - ``AugmentedWeightedTchebycheff`` with the same weights. Option ``augmentation`` (default 1e-6),
      relative to the smallest weight.
    - ``PascolettiSerafini`` with the point r and the direction u - r.

    Every other type of scalarization that implements ``for_search_zone`` can be used as well.

    For maximization problems, the method is applied to the negated problem g = -f, i.e., with the
    box [-UB - margin, -LB + margin) and the reference point UB + margin of the original problem.
    The returned images are those of the original problem.

    Parameters
    ----------
    problem : Problem
        Problem with a solver for the scalarization (see ``molib.core.solve``). If the solver is exact and
        returns nondominated images, the result is the nondominated set.
    LB, UB : float or sequence of float, optional
        Componentwise lower and upper bounds on all nondominated images. Default: problem.LB and
        problem.UB. For minimization, UB has to be an upper bound on the nadir point (for
        maximization, LB a lower bound on it); for three or more objectives, the payoff table
        does in general not yield such a bound.
    approximation_thresholds : float or sequence of float, optional
        A local upper bound whose box widths are componentwise at most these values is not
        explored. Default: 0 (exact computation). The widths refer to the images that define the local upper bound, so
        a search zone without such an image is always explored. See ``target`` for a stopping criterion
        that guarantees an error.
    initial_images : iterable, optional
        Images that are inserted before the main loop, e.g., from a weighted sum sweep. Dominated
        images are allowed; they are filtered from the result.
    augmentation : float, optional
        Short form of ``scalarization_options={"augmentation": ...}`` for ``WeightedTchebycheff``.
    margin : float
        The box is enlarged by ``margin`` in every component, so that images attaining LB_i or
        UB_i still refine the local upper bound set. If the solver guarantees only a factor alpha, the
        box is additionally stretched by alpha, so that its bounds also hold up to the boundary of the box.
    update_method : str
        Update method of the local upper bound set ('ra', 're' or 're_advanced').
    largest_first : bool
        Explore the local upper bound with the largest box first (default) or the smallest.
    time_limit : float, optional
        Time limit in seconds. If it is reached, the method stops and returns the images found so
        far; the non-verified local upper bounds describe the unexplored region.
    return_upper_bound_set : bool
        If True, additionally return the final local upper bound set. For maximization, it refers
        to the negated problem, i.e., -u are the local lower bounds of the original problem.
    scalarization : type, optional
        Type of the scalarization. Default: ``WeightedTchebycheff`` if the problem provides a solver for
        it, and ``EpsilonConstraint`` otherwise.
    scalarization_options : dict, optional
        Keyword arguments for ``scalarization.for_search_zone``.
    target : Guarantee, optional
        Quality of the returned set at which the search stops, e.g. ``Guarantee.additive(5)`` or
        ``Guarantee.multiplicative(1.05)``. The additive error refers to every objective. Default: exact.
        An inexact solver can lead to a larger error, which the returned set reports.

    Returns
    -------
    ParetoApproximationSet or (ParetoApproximationSet, LocalUpperBoundSet)
        Images found (with solutions) that are not dominated by other ones. The methods ``additive_error()`` and
        ``multiplicative_factor()`` return the quality of this approximation set, also if the time limit was reached. An
        InexactSolverWarning is issued if the solver yields no bounds.
    """
    if scalarization is None:
        scalarization = _default_scalarization(problem)
    check_solver(problem, scalarization)
    options = dict(scalarization_options or {})
    if augmentation is not None:
        options["augmentation"] = augmentation

    # For maximization, the method runs on the negated problem g = -f. The scalarizations refer to the
    # original problem: the search zone {g < u} is {f > -u}, and the reference point is -r.
    sign = 1.0 if problem.type == "min" else -1.0

    p = problem.nr_obj
    if LB is None or UB is None:
        LB_problem, UB_problem = problem.get_bounds()
        LB = LB_problem if LB is None else LB
        UB = UB_problem if UB is None else UB
    LB = _as_vector(LB, p, "LB")
    UB = _as_vector(UB, p, "UB")
    if np.any(LB > UB):
        raise ValueError("LB must be componentwise at most UB")

    if approximation_thresholds is None:
        thresholds = np.zeros(p)
    else:
        thresholds = _as_vector(approximation_thresholds, p, "approximation_thresholds")

    # bounds of the (negated) minimization problem
    LB_g, UB_g = (LB, UB) if sign > 0 else (-UB, -LB)
    reference_point = LB_g - margin
    guarantee = solver_info(problem, scalarization).guarantee
    stretch = guarantee.factor if guarantee.kind == "multiplicative" else 1.0
    box = reference_point + stretch * (UB_g - reference_point) + margin
    upper_bound_set = LocalUpperBoundSet(reference_point, box, update_method=update_method)

    result = ParetoApproximationSet(sense=problem.type, LB=LB, UB=UB)

    def target_corner(u: np.ndarray) -> np.ndarray:
        """Corner of the part of the search zone that must not contain images (original orientation).
        Components in which u is not restricted by an image are reduced such that they still exceed UB."""
        if target.kind == "additive":
            corner = u - target.factor
        elif target.kind == "multiplicative" and sign > 0:
            corner = np.where(u > 0, u / target.factor, u)
        elif target.kind == "multiplicative":
            corner = np.where(u < 0, u * target.factor, u)
        else:
            corner = u
        return sign * np.where(u >= box, (UB_g + box) / 2, corner)

    def to_min(y) -> Image:
        """Image of the minimization problem; the solutions of y are kept."""
        if sign > 0:
            return y
        g = Image(-np.asarray(y, dtype=float))
        g.solutions = list(y.solutions)
        return g

    found = set()   # images of the original problem
    for y in (initial_images if initial_images is not None else []):
        y = y if isinstance(y, Image) else Image(y)
        if np.any(np.asarray(y) < LB - 1e-9) or np.any(np.asarray(y) > UB + 1e-9):
            raise ValueError(f"Initial image {np.asarray(y).tolist()} is not contained in [LB, UB]")
        upper_bound_set.update(to_min(y))
        found.add(y)

    start = time.perf_counter()
    while True:
        if time_limit is not None and time.perf_counter() - start >= time_limit:
            break

        u = upper_bound_set.get_non_verified_upper_bound(largest_first=largest_first)
        if u is None:
            break

        if np.any(thresholds > 0) and leqq(u.widths, thresholds):
            defining = [z for z in u.images if not any(z is dummy for dummy in upper_bound_set.dummy_images)]
            if defining:
                if guarantee.is_exact and initial_images is None:
                    # an image better than all defining images would dominate them, but they are nondominated
                    result.exclude(sign * np.min(np.array([np.asarray(z, dtype=float) for z in defining]), axis=0))
                u.set_verified()
                continue

        u_min = np.asarray(u, dtype=float)
        s = scalarization.for_search_zone(sign * u_min, sign * reference_point, problem.type, **options)
        solved = solve(problem, s)
        if solved.found and not np.isfinite(solved.bound):
            result.unbounded_solves += 1
        result.exclude(partial(s.excluded_corner, sign * u_min, sign * reference_point, solved.bound, problem.type))

        y = solved.image
        in_zone = y is not None and strict_leq(to_min(y), u)
        if in_zone:
            found.add(y)
        if not in_zone:
            u.set_verified()
        elif not target.is_exact and s.excludes(target_corner(u_min), solved.bound, problem.type):
            result.exclude(target_corner(u_min))
            u.set_verified()
        else:
            upper_bound_set.update(to_min(y))

    result.update(nondominated(found, sense=problem.type))
    warn_missing_bounds(result, problem, scalarization, "generic_upper_bound")
    if return_upper_bound_set:
        return result, upper_bound_set
    return result
