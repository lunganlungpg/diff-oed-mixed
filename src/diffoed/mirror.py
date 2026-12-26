"""Mirror descent: the same relaxation without automatic differentiation.

The gradient of trace(K C^+) has a closed form, and a multiplicative step followed by
Sinkhorn scaling is a mirror-descent step for the entropy. Needs NumPy only.
"""

from __future__ import annotations

import numpy as np

from .model import Problem


def gradient(X: np.ndarray, prob: Problem) -> tuple[float, np.ndarray]:
    """Criterion and its gradient -2 M X A^-1 K A^-1 with A = X' M X + J/v."""
    G = np.linalg.inv(X.T @ prob.M @ X + 1 / prob.v)
    return float(np.sum(prob.K * G)), -2 * prob.M @ X @ (G @ prob.K @ G)


def balance(X: np.ndarray, prob: Problem, iterations: int = 100) -> np.ndarray:
    """Sinkhorn scaling to the margins of every group; rows sum to 1 exactly."""
    X = np.maximum(X, 1e-300)
    for g, m in enumerate(prob.margins):
        idx = prob.groups == g
        Y = X[idx]
        m = np.maximum(m, 1e-30)  # a treatment that is not grown in this group
        for _ in range(iterations):
            Y = Y * (m / Y.sum(0))
            Y /= Y.sum(1, keepdims=True)
        X[idx] = Y
    return X


def mirror_descent(
    prob: Problem, rng: np.random.Generator, steps: int = 200, rate: float = 1.0
) -> tuple[np.ndarray, list[float]]:
    """Soft layout after `steps` multiplicative updates, and the criterion on the way."""
    X = balance(np.exp(rng.normal(size=(prob.n, prob.v))), prob)
    path = []
    for _ in range(steps):
        value, g = gradient(X, prob)
        path.append(value)
        X = balance(X * np.exp(-rate * (g - g.min(1, keepdims=True)) / np.abs(g).max()), prob, 30)
    return X, path
