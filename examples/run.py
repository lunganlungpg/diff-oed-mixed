"""Worked examples. `python examples/run.py` rewrites results/ and assets/.

--quick runs small versions and does not touch the stored files.
"""

import sys
import time

import figstyle as fs
import numpy as np

import diffoed as D

QUICK = "--quick" in sys.argv
if QUICK:
    fs.save = lambda fig, name: fs.plt.close(fig)
    fs.table = lambda name, rows, digits=5: print(name, rows[0])


def trial(v, r, rows, cols, K=None):
    V = D.field_covariance(rows, cols, 0.6, 0.6, 0.1)
    return D.resolvable(D.information_kernel(V, D.indicator(np.repeat(np.arange(r), v))), v, K)


def value(d, p):
    return D.mean_pair_variance(D.to_matrix(d, p.v), p)


def compare_methods():
    """Example 1: how good is each search in the same time?"""
    rows, kept = [], {}
    sizes = [(12, 4, 8, 6)] if QUICK else [(12, 4, 8, 6), (24, 4, 12, 8), (40, 4, 16, 10)]
    for v, r, a, b in sizes:
        p = trial(v, r, a, b)
        rng = np.random.default_rng(1)
        steps = 30 if QUICK else 300
        rnd = [value(D.random_design(p, rng), p) for _ in range(200)]
        D.optimise(p, starts=16, steps=steps, seed=9, polish=False)  # compile first
        t = time.perf_counter()
        soft = D.optimise(p, starts=16, steps=steps, seed=1, polish=False)
        seconds = time.perf_counter() - t
        polished = D.optimise(p, starts=16, steps=steps, seed=1)
        t, swaps, best = time.perf_counter(), [], None
        while time.perf_counter() - t < seconds:
            d = D.swap_descent(D.random_design(p, rng), p)
            swaps.append(value(d, p))
            if best is None or swaps[-1] < value(best, p):
                best = d
        one = value(polished["design"], p)
        rows.append(
            dict(
                treatments=v, plots=v * r, random_mean=float(np.mean(rnd)),
                gradient=value(soft["design"], p), gradient_then_swaps=one,
                swaps_same_time=min(swaps), seconds=round(seconds, 1), swap_starts=len(swaps),
            )
        )  # fmt: skip
        kept[v] = (p, soft, rnd, swaps)
    fs.table("comparison", rows, 4)

    p, soft, rnd, swaps = kept[12]
    fig, ax = fs.plt.subplots(1, 2, figsize=(9, 3.4))
    path = soft["path"] * 2 / 11
    for line in path:
        ax[0].plot(line, color=fs.BLUE, alpha=0.35, lw=1)
    ax[0].axhline(np.mean(rnd), color=fs.GREY, ls="--", lw=1.2)
    ax[0].text(len(path[0]), np.mean(rnd), "average random layout", ha="right", va="bottom")
    ax[0].set(xlabel="gradient step", ylabel="average pairwise variance", ylim=(0.17, 0.35))
    ax[0].set_title("16 soft layouts during the search", fontsize=10)
    names = ["random\nlayouts", "gradient\nsearch", "swap\ndescent"]
    groups = [rnd, soft["values"] * 2 / 11, swaps[:200]]
    for i, (g, c) in enumerate(zip(groups, (fs.GREY, fs.BLUE, fs.ORANGE))):
        jitter = np.random.default_rng(0).uniform(-0.18, 0.18, len(g))
        ax[1].plot(i + jitter, g, ".", color=c, ms=5, alpha=0.6)
    ax[1].set(xticks=range(3), xticklabels=names, ylabel="average pairwise variance")
    ax[1].set_title("Exact layouts found, one point per start", fontsize=10)
    fs.save(fig, "comparison")


def traps():
    """Example 2: how many exact layouts trap the gradient?"""
    rows = []
    for v, r, a, b in [(6, 4, 6, 4), (12, 4, 8, 6), (24, 4, 12, 8)][: 1 if QUICK else 3]:
        p, rng = trial(v, r, a, b), np.random.default_rng(3)
        ds = [D.random_design(p, rng) for _ in range(100)]
        stuck = [d for d in ds if D.is_relaxed_optimum(d, p)]
        better = [D.swap_gains(d, p).max() > 1e-9 for d in stuck]
        rows.append(
            dict(treatments=v, random_layouts=100, soft_optima=len(stuck),
                 still_improved_by_a_swap=int(np.sum(better)))
        )  # fmt: skip
    fs.table("traps", rows)


def factorial():
    """Example 3: a 2 x 2 x 3 factorial where main effects matter most."""
    levels, r = [2, 2, 3], 4
    main, two = D.factorial_weights(levels, 1), D.factorial_weights(levels, 2)
    pm, pt, pa = (trial(12, r, 8, 6, K) for K in (main, two, None))
    rng = np.random.default_rng(5)
    n = 5 if QUICK else 100

    def search(p):
        ds = [D.swap_descent(D.random_design(p, rng), p) for _ in range(n)]
        return min(ds, key=lambda d: D.criterion(D.to_matrix(d, 12), p))

    rnd = [D.random_design(pm, rng) for _ in range(200)]
    mean = {k: np.mean([D.criterion(D.to_matrix(d, 12), p) for d in rnd])
            for k, p in (("main", pm), ("two", pt), ("pairs", pa))}  # fmt: skip
    rows = []
    for name, p in (("main effects", pm), ("up to two-way", pt), ("all pairs", pa)):
        X = D.to_matrix(search(p), 12)
        rows.append(
            dict(optimised_for=name, main_effects=D.criterion(X, pm) / mean["main"],
                 up_to_two_way=D.criterion(X, pt) / mean["two"],
                 all_pairs=D.criterion(X, pa) / mean["pairs"])
        )  # fmt: skip
    fs.table("factorial", [{k: float(x) if k != "optimised_for" else x for k, x in r.items()}
                           for r in rows], 3)  # fmt: skip


if __name__ == "__main__":
    compare_methods()
    traps()
    factorial()
