"""
=================================================================
Additive epsilon indicators for multiobjective approximation sets
=================================================================

Additive counterparts of the epsilon indicator and of the convex epsilon indicator. In contrast to these,
the images do not have to be positive.
"""
import numpy as np
from scipy.optimize import linprog

__all__ = ["get_additive_epsilon_indicator", "get_additive_epsilon_convex_indicator"]


def _oriented(images, type: str) -> np.ndarray:
    if type not in ("min", "max"):
        raise ValueError(f'type must be "min" or "max", got {type!r}')
    Y = np.array([np.asarray(y, dtype=float) for y in images])
    return Y if type == "min" else -Y


def get_additive_epsilon_indicator(images, Y_N, type: str) -> float:
    """Smallest delta >= 0 such that every y in Y_N has some z in ``images`` with z <= y + delta (minimization)
    or z >= y - delta (maximization) in every component.

    Parameters
    ----------
    images : set or list of Image
        Images of the approximation set.
    Y_N : set or list of Image
        Reference set that contains all nondominated images.
    type : str
        "min" or "max".
    """
    Q, Y = _oriented(images, type), _oriented(Y_N, type)
    return max(0.0, max(float(np.min(np.max(Q - y, axis=1))) for y in Y))


def get_additive_epsilon_convex_indicator(images, Y_N, type: str) -> float:
    """Smallest delta >= 0 such that every y in Y_N has some z in the convex hull of ``images`` with
    z <= y + delta (minimization) or z >= y - delta (maximization) in every component.

    One linear program is solved per image of Y_N (scipy/HiGHS). It suffices that Y_N contains all extreme
    supported nondominated images.

    Parameters
    ----------
    images : set or list of Image
        Images of the approximation set.
    Y_N : set or list of Image
        Reference set.
    type : str
        "min" or "max".
    """
    Q, Y = _oriented(images, type), _oriented(Y_N, type)
    n, p = Q.shape
    error = 0.0
    for y in Y:
        # min delta  s.t.  Q^T theta - delta <= y,  sum(theta) = 1,  theta >= 0
        res = linprog(np.append(np.zeros(n), 1.0), A_ub=np.c_[Q.T, -np.ones(p)], b_ub=y,
                      A_eq=np.append(np.ones(n), 0.0)[None, :], b_eq=[1.0],
                      bounds=[(0, None)] * n + [(None, None)], method="highs")
        if res.status != 0:
            raise RuntimeError(f"linear program could not be solved: {res.message}")
        error = max(error, float(res.fun))
    return error
