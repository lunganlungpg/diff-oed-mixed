"""Exact layouts: random starts, rounding of soft layouts, swap descent."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .model import Problem


def to_matrix(d: np.ndarray, v: int) -> np.ndarray:
    return np.eye(v)[d]


def random_design(prob: Problem, rng: np.random.Generator) -> np.ndarray:
    """A random layout that satisfies the margins."""
    d = np.empty(prob.n, int)
    for g, m in enumerate(prob.margins):
        d[prob.groups == g] = rng.permutation(np.repeat(np.arange(prob.v), m))
    return d


def round_layout(X: np.ndarray, prob: Problem) -> np.ndarray:
    """The exact layout closest to X (largest total weight) with the same margins."""
    d = np.empty(prob.n, int)
    for g, m in enumerate(prob.margins):
        plots = np.flatnonzero(prob.groups == g)
        slots = np.repeat(np.arange(prob.v), m)
        i, j = linear_sum_assignment(X[np.ix_(plots, slots)], maximize=True)
        d[plots[i]] = slots[j]
    return d


def swap_gains(d: np.ndarray, prob: Problem) -> np.ndarray:
    """Decrease of trace(K C^+) for every swap of two plots, from rank-two updates.

    Swapping plots i (treatment a) and j (treatment b) changes C by
    w u' + u w' + g u u' with u = e_b - e_a, w = X' M (e_i - e_j) and
    g = M_ii + M_jj - 2 M_ij. Woodbury's identity then needs a 2 x 2 inverse only.
    """
    X = to_matrix(d, prob.v)
    B = X.T @ prob.M
    G = np.linalg.inv(B @ X + 1 / prob.v)
    H = G @ prob.K @ G

    def forms(S):
        SB = S @ B
        q = B.T @ SB
        ww = np.add.outer(np.diag(q), np.diag(q)) - 2 * q
        s = np.diag(S)[d]
        uu = np.add.outer(s, s) - 2 * S[np.ix_(d, d)]
        t = SB[d]  # t[i, j] = (S B)[treatment of i, plot j]
        own = np.diag(t)
        uw = t.T - own[None, :] - own[:, None] + t  # u' S w
        return uu, uw, ww

    m = np.diag(prob.M)
    g = np.add.outer(m, m) - 2 * prob.M
    uu, uw, ww = forms(G)
    a, b, c = uu, 1 + uw, ww - g
    det = a * c - b * b
    kuu, kuw, kww = forms(H)
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = (c * kuu - 2 * b * kuw + a * kww) / det
    allowed = (d[:, None] != d[None, :]) & (prob.groups[:, None] == prob.groups[None, :])
    # a swap that makes the design singular has det = 0 and is never allowed
    allowed &= np.abs(det) > 1e-10
    return np.where(allowed, gain, -np.inf)


def swap_descent(d: np.ndarray, prob: Problem, max_steps: int = 10_000) -> np.ndarray:
    """Make the best swap until no swap helps."""
    d = d.copy()
    for _ in range(max_steps):
        gain = swap_gains(d, prob)
        i, j = np.unravel_index(np.argmax(gain), gain.shape)
        if gain[i, j] <= 1e-10:
            break
        d[i], d[j] = d[j], d[i]
    return d


def is_relaxed_optimum(d: np.ndarray, prob: Problem) -> bool:
    """True if no small step into the soft layouts improves the exact layout d.

    At X the criterion changes by <gradient, Y - X> per unit step towards Y. The best Y
    is an exact layout, found by assignment, so checking it checks every direction.
    """
    from .mirror import gradient

    X = to_matrix(d, prob.v)
    _, g = gradient(X, prob)
    Y = to_matrix(round_layout(-g, prob), prob.v)
    return bool(np.sum(g * (Y - X)) >= -1e-9)
