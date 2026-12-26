import jax
import jax.numpy as jnp
import numpy as np
import pytest

import diffoed as D


def make(v=6, r=4, rows=6, cols=4, K=None):
    V = D.field_covariance(rows, cols, 0.6, 0.4, 0.2)
    W = D.indicator(np.repeat(np.arange(r), v))
    return D.resolvable(D.information_kernel(V, W), v, K)


@pytest.fixture
def prob():
    return make()


def test_kernel_removes_fixed_effects(prob):
    W = D.indicator(prob.groups)
    assert np.allclose(prob.M @ W, 0)
    assert np.allclose(prob.M, prob.M.T)
    assert np.linalg.eigvalsh(prob.M)[0] > -1e-10


def test_criterion_is_trace_of_pseudo_inverse(prob):
    X = D.to_matrix(D.random_design(prob, np.random.default_rng(0)), prob.v)
    C = X.T @ prob.M @ X
    assert np.allclose(C.sum(1), 0)
    assert D.criterion(X, prob) == pytest.approx(np.trace(np.linalg.pinv(C)))


def test_complete_blocks_with_independent_errors_have_known_value():
    v, r = 5, 3
    W = D.indicator(np.repeat(np.arange(r), v))
    p = D.resolvable(D.information_kernel(np.eye(v * r), W), v)
    X = D.to_matrix(D.random_design(p, np.random.default_rng(1)), v)
    assert D.mean_pair_variance(X, p) == pytest.approx(2 / r)


def test_mixing_layouts_loses_information(prob):
    """X -> X'MX is convex in the Loewner order."""
    rng = np.random.default_rng(2)
    X = [D.to_matrix(D.random_design(prob, rng), prob.v) for _ in range(4)]
    w = rng.dirichlet(np.ones(4))
    mixed = sum(a * x for a, x in zip(w, X))
    gap = sum(a * x.T @ prob.M @ x for a, x in zip(w, X)) - mixed.T @ prob.M @ mixed
    assert np.linalg.eigvalsh(gap)[0] > -1e-10


def test_uniform_layout_has_no_information(prob):
    assert D.criterion(np.full((prob.n, prob.v), 1 / prob.v), prob) == float("inf")


def test_sinkhorn_reaches_margins(prob):
    logits = jnp.asarray(np.random.default_rng(3).normal(size=(prob.n, prob.v)) * 3)
    member = jnp.asarray(prob.groups[None] == np.arange(4)[:, None], float)
    X = np.asarray(D.sinkhorn(logits, member, jnp.asarray(prob.margins, float), 200))
    assert np.allclose(X.sum(1), 1)
    for g in range(4):
        assert np.allclose(X[prob.groups == g].sum(0), 1, atol=1e-6)


def test_gradients_agree(prob):
    X = np.random.default_rng(4).dirichlet(np.ones(prob.v), prob.n)
    value, g = D.mirror.gradient(X, prob)
    auto = jax.grad(D.soft_criterion)(jnp.asarray(X), jnp.asarray(prob.M), jnp.asarray(prob.K))
    assert np.allclose(g, np.asarray(auto))
    assert value == pytest.approx(float(D.soft_criterion(X, prob.M, prob.K)))


@pytest.mark.parametrize(
    "K", [None, D.factorial_weights([2, 3], 1), D.factorial_weights([2, 3], 2)]
)
def test_swap_gains_are_exact(K):
    p = make(K=K)
    d = D.random_design(p, np.random.default_rng(5))
    gain = D.swap_gains(d, p)
    base = D.criterion(D.to_matrix(d, p.v), p)
    for i, j in np.argwhere(np.isfinite(gain))[::7]:
        e = d.copy()
        e[i], e[j] = e[j], e[i]
        assert gain[i, j] == pytest.approx(base - D.criterion(D.to_matrix(e, p.v), p), abs=1e-9)


def test_rounding_keeps_exact_layouts_and_margins(prob):
    rng = np.random.default_rng(6)
    d = D.random_design(prob, rng)
    assert np.array_equal(D.round_layout(D.to_matrix(d, prob.v), prob), d)
    e = D.round_layout(rng.random((prob.n, prob.v)), prob)
    for g, m in enumerate(prob.margins):
        assert np.array_equal(np.bincount(e[prob.groups == g], minlength=prob.v), m)


def test_optimise_beats_random_layouts(prob):
    rng = np.random.default_rng(7)
    out = D.optimise(prob, starts=4, steps=80, polish=False)
    rnd = [D.criterion(D.to_matrix(D.random_design(prob, rng), prob.v), prob) for _ in range(50)]
    assert out["value"] < np.mean(rnd)
    polished = D.optimise(prob, starts=4, steps=80)
    assert polished["value"] <= polished["rounded"] + 1e-12


def test_unequal_margins():
    V = D.field_covariance(4, 5, 0.5, 0.5, 0.1)
    M = D.information_kernel(V, np.ones((20, 1)))
    p = D.Problem(M, np.zeros(20, int), np.array([[8, 4, 4, 4]]))
    out = D.optimise(p, starts=2, steps=40)
    assert np.array_equal(np.bincount(out["design"]), [8, 4, 4, 4])


def test_bad_problems_are_refused():
    M = np.eye(4) - 0.25
    with pytest.raises(ValueError):
        D.Problem(M, np.zeros(4, int), np.array([[2, 1]]))
    with pytest.raises(ValueError):
        D.Problem(np.eye(4), np.zeros(4, int), np.array([[2, 2]]))
    with pytest.raises(ValueError):
        D.Problem(M, np.zeros(4, int), np.array([[2, 2]]), np.eye(2))


def test_blocks_that_grow_only_some_treatments():
    """Margins of 0: both searches find the best of all 6^4 layouts."""
    from itertools import permutations, product

    margins = np.array(
        [[1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1], [1, 0, 0, 1, 0, 1], [0, 1, 1, 0, 1, 0]]
    )
    groups = np.repeat(np.arange(4), 3)
    V = D.field_covariance(4, 3, 0.7, 0.8, 0.1)
    prob = D.Problem(D.information_kernel(V, D.indicator(groups)), groups, margins)
    sets = [np.flatnonzero(m) for m in margins]
    best = min(
        D.criterion(D.to_matrix(np.concatenate(d), 6), prob)
        for d in product(*[list(map(np.array, permutations(s))) for s in sets])
    )
    r = D.optimise(prob, starts=8, steps=120)
    assert r["value"] == pytest.approx(best)
    assert np.isfinite(r["path"]).all() and np.allclose(r["soft"].sum(2), 1)
    found = []
    for seed in range(8):
        X, path = D.mirror_descent(prob, np.random.default_rng(seed), 60)
        assert np.isfinite(path).all() and np.allclose(X.sum(1), 1)
        assert X[:3, 3:].max() < 1e-12  # treatments 3 to 5 stay out of the first block
        found.append(
            D.criterion(D.to_matrix(D.swap_descent(D.round_layout(X, prob), prob), 6), prob)
        )
    assert min(found) == pytest.approx(best)
