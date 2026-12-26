"""Gradient search over soft layouts with exact balance (JAX).

A soft layout X has entries in [0, 1], row sums 1 and the prescribed column sums in
every group. Sinkhorn scaling maps free parameters onto this set, so automatic
differentiation can follow the criterion through the balance constraints.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from .exact import round_layout, swap_descent, to_matrix
from .model import Problem, criterion

jax.config.update("jax_enable_x64", True)


def sinkhorn(logits, group_matrix, margins, iterations: int = 30):
    """Scale exp(logits) to row sums 1 and column sums `margins[g]` in each group.

    group_matrix is the G x n indicator of groups. The last step scales the rows, so
    row sums are exact and column sums converge geometrically. A margin of 0 (the treatment is
    not grown in this group) becomes a share of 1e-30, so that all logarithms stay finite.
    """
    log_margin = jnp.log(jnp.maximum(margins, 1e-30))
    member = group_matrix.T @ jnp.arange(len(margins))
    member = member.astype(int)

    def step(L, _):
        L = L - logsumexp(L, axis=1, keepdims=True)
        top = jax.ops.segment_max(L, member, len(margins))
        col = top + jnp.log(jax.ops.segment_sum(jnp.exp(L - top[member]), member, len(margins)))
        return L + (log_margin - col)[member], None

    L, _ = jax.lax.scan(step, logits, None, length=iterations)
    return jnp.exp(L - logsumexp(L, axis=1, keepdims=True))


def soft_criterion(X, M, K):
    v = X.shape[1]
    A = X.T @ M @ X + 1 / v
    return jnp.sum(K * jnp.linalg.inv(A))


@partial(jax.jit, static_argnames=("steps",))
def _optimise(theta0, key, M, K, group_matrix, margins, steps, lr, t0, t1, noise):
    """Adam on the logits while temperature and Gumbel noise fall to zero."""

    def loss(theta, temperature, g):
        X = sinkhorn((theta + g) / temperature, group_matrix, margins)
        return jnp.log(soft_criterion(X, M, K))

    def step(state, inputs):
        theta, m, s = state
        k, key = inputs
        frac = k / steps
        temperature = t0 * (t1 / t0) ** frac
        g = noise * (1 - frac) * jax.random.gumbel(key, theta.shape)
        value, grad = jax.value_and_grad(loss)(theta, temperature, g)
        grad = jnp.nan_to_num(grad)
        m = 0.9 * m + 0.1 * grad
        s = 0.99 * s + 0.01 * grad**2
        mh, sh = m / (1 - 0.9 ** (k + 1)), s / (1 - 0.99 ** (k + 1))
        theta = theta - lr * mh / (jnp.sqrt(sh) + 1e-9)
        return (theta, m, s), jnp.exp(value)

    zero = jnp.zeros_like(theta0)
    keys = jax.random.split(key, steps)
    (theta, _, _), path = jax.lax.scan(step, (theta0, zero, zero), (jnp.arange(steps), keys))
    return sinkhorn(theta / t1, group_matrix, margins, 200), path


def optimise(
    prob: Problem,
    starts: int = 16,
    steps: int = 300,
    seed: int = 0,
    lr: float = 0.1,
    t0: float = 1.0,
    t1: float = 0.1,
    noise: float = 0.3,
    polish: bool = True,
) -> dict:
    """Search from several random starts at once and return the best exact layout.

    Result keys: design, value (criterion of the design), rounded (best value before the
    swap descent), soft (soft layouts), path (criterion of the soft layouts per step).
    """
    key = jax.random.PRNGKey(seed)
    k1, k2 = jax.random.split(key)
    theta0 = jax.random.normal(k1, (starts, prob.n, prob.v))
    group_matrix = jnp.asarray(prob.groups[None, :] == np.arange(len(prob.margins))[:, None], float)
    run = jax.vmap(_optimise, in_axes=(0, 0, None, None, None, None, None, None, None, None, None))
    soft, path = run(
        theta0,
        jax.random.split(k2, starts),
        jnp.asarray(prob.M),
        jnp.asarray(prob.K),
        group_matrix,
        jnp.asarray(prob.margins, float),
        steps,
        lr,
        t0,
        t1,
        noise,
    )
    soft = np.asarray(soft)
    designs = [round_layout(X, prob) for X in soft]
    before = [criterion(to_matrix(d, prob.v), prob) for d in designs]
    if polish:
        designs = [swap_descent(d, prob) for d in designs]
    values = [criterion(to_matrix(d, prob.v), prob) for d in designs]
    best = int(np.argmin(values))
    return {
        "design": designs[best],
        "value": values[best],
        "values": np.array(values),
        "rounded": min(before),
        "soft": soft,
        "path": np.asarray(path),
    }
