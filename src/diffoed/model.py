"""The linear mixed model of a trial and what it says about a layout.

Model: y = X tau + W beta + e with var(y) = V.  X is the n x v treatment
incidence matrix, W holds fixed nuisance effects (intercept, replicates) and V
collects random block effects and correlated errors.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def ar1(n: int, rho: float) -> np.ndarray:
    """AR(1) correlation matrix of size n."""
    d = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    return np.where(d == 0, 1.0, float(rho) ** d)


def field_covariance(
    rows: int, cols: int, rho_row: float, rho_col: float, nugget: float = 0.0
) -> np.ndarray:
    """AR(1) x AR(1) covariance of a rectangular field in row-major order.

    The total variance of one plot is 1. `nugget` is the part without correlation.
    """
    s = np.kron(ar1(rows, rho_row), ar1(cols, rho_col))
    return (1 - nugget) * s + nugget * np.eye(rows * cols)


def add_random(V: np.ndarray, labels, variance: float) -> np.ndarray:
    """Add a random block effect with the given labels and variance to V."""
    labels = np.asarray(labels)
    return V + variance * (labels[:, None] == labels[None, :])


def indicator(labels) -> np.ndarray:
    """0/1 incidence matrix of a factor."""
    labels = np.asarray(labels)
    return (labels[:, None] == np.unique(labels)[None, :]).astype(float)


def information_kernel(V: np.ndarray, W: np.ndarray) -> np.ndarray:
    """M = V^-1 - V^-1 W (W' V^-1 W)^- W' V^-1, so that C = X' M X.

    M is symmetric, non-negative definite and M W = 0.
    """
    Vi = np.linalg.inv(V)
    ViW = Vi @ W
    M = Vi - ViW @ np.linalg.pinv(W.T @ ViW) @ ViW.T
    return (M + M.T) / 2


@dataclass(frozen=True)
class Problem:
    """A design problem: kernel M, balance constraints and contrasts of interest.

    groups[i] is the group (usually the replicate) of plot i and margins[g, k] says
    how often treatment k must occur in group g. K is the weight matrix of the
    criterion trace(K C^+); it must satisfy K 1 = 0. The default weights all
    pairwise comparisons equally.
    """

    M: np.ndarray
    groups: np.ndarray
    margins: np.ndarray
    K: np.ndarray = field(default=None)

    def __post_init__(self):
        v = self.margins.shape[1]
        if self.K is None:
            object.__setattr__(self, "K", np.eye(v) - 1 / v)
        size = np.bincount(self.groups, minlength=len(self.margins))
        if not np.array_equal(size, self.margins.sum(1)):
            raise ValueError("margins must add up to the group sizes")
        if not np.allclose(self.K.sum(1), 0):
            raise ValueError("K must weight contrasts only: K 1 = 0")
        if not np.allclose(self.M.sum(1), 0, atol=1e-8):
            raise ValueError("the fixed effects must contain an intercept: M 1 = 0")

    @property
    def n(self) -> int:
        return len(self.M)

    @property
    def v(self) -> int:
        return self.margins.shape[1]


def resolvable(M: np.ndarray, v: int, K: np.ndarray | None = None) -> Problem:
    """Every treatment once in each run of v consecutive plots."""
    n = len(M)
    if n % v:
        raise ValueError("the number of plots must be a multiple of v")
    return Problem(M, np.repeat(np.arange(n // v), v), np.ones((n // v, v), int), K)


def factorial_weights(levels: list[int], order: int = 1) -> np.ndarray:
    """K for a factorial: average variance of all effects up to the given order.

    Treatments are in lexicographic order. order=1 weights main effects only.
    """
    from itertools import combinations

    v = int(np.prod(levels))
    K = np.zeros((v, v))
    for size in range(1, order + 1):
        for chosen in combinations(range(len(levels)), size):
            P = np.ones((1, 1))
            for f, m in enumerate(levels):
                mean = np.full((m, m), 1 / m)
                P = np.kron(P, np.eye(m) - mean if f in chosen else mean)
            K += P / np.trace(P)
    return K


def criterion(X: np.ndarray, prob: Problem) -> float:
    """trace(K C^+) for a hard or soft incidence matrix; inf if a contrast is lost.

    C 1 = 0, so C^+ and (C + J/v)^-1 agree on contrasts whenever C has rank v-1.
    """
    A = X.T @ prob.M @ X + 1 / prob.v
    if np.linalg.eigvalsh(A)[0] < 1e-10:
        return float("inf")
    return float(np.sum(prob.K * np.linalg.inv(A)))


def mean_pair_variance(X: np.ndarray, prob: Problem) -> float:
    """Average variance of the pairwise differences, 2 trace(C^+) / (v - 1)."""
    return 2 * criterion(X, Problem(prob.M, prob.groups, prob.margins)) / (prob.v - 1)
