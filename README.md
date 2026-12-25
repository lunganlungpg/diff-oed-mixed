![diff-oed-mixed](assets/banner.svg)

[![tests](https://github.com/lunganlungpg/diff-oed-mixed/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/diff-oed-mixed/actions/workflows/tests.yml)

A field layout is a discrete object: plot 7 gets treatment C or it does not. This package lets every plot hold a *mixture* of treatments, follows the gradient of the A-criterion through exact balance constraints (Sinkhorn scaling, JAX), and rounds the result to a real layout. It also contains the classical competitor, swap descent with rank-two updates, and compares the two fairly.

**[Try it in the browser](https://lunganlungpg.github.io/diff-oed-mixed/)** · [Maths](docs/methods.md)

## What came out

| Treatments | Plots | Random layout | Gradient search | Gradient, then swaps | Swap descent, same time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 48 | 0.2131 | 0.1952 | 0.1846 | **0.1831** |
| 24 | 96 | 0.2152 | 0.2055 | 0.1950 | **0.1942** |
| 40 | 160 | 0.2157 | 0.2091 | 0.1996 | **0.1995** |

*Average variance of a treatment comparison (lower is better), AR(1)×AR(1) errors with correlation 0.6, 16 gradient starts, two CPU cores.*

- The gradient finds clearly better layouts than chance, but **swap descent wins** at every size tested. It needs a few milliseconds per start.
- The reason is geometry. Of 300 random exact layouts, **299 were already local optima of the soft problem**, and all 299 could be improved by a single swap. The gradient stops at the first corner it reaches.
- So do not use the gradient as a replacement for swaps in this problem. It is useful as a starting point, or where no swap formula exists, because any differentiable criterion can be put in its place.

![Search paths and results](assets/comparison.svg)

## Quick start

```bash
git clone https://github.com/lunganlungpg/diff-oed-mixed
cd diff-oed-mixed
pip install -e ".[dev]"
pytest
python examples/run.py      # rebuilds results/ and assets/
```

```python
import numpy as np
import diffoed as D

v, reps = 12, 4  # 48 plots in 8 rows and 6 columns
V = D.field_covariance(8, 6, rho_row=0.6, rho_col=0.6, nugget=0.1)
W = D.indicator(np.repeat(np.arange(reps), v))  # fixed replicate effects
problem = D.resolvable(D.information_kernel(V, W), v)

result = D.optimise(problem, starts=16, steps=300)
print(result["design"].reshape(8, 6), result["value"])
```

## The model in brief

For $y = X\tau + W\beta + e$ with $\operatorname{var}(y) = V$, the information about the treatments is

$$C(X) = X^\top M X, \qquad M = V^{-1} - V^{-1}W(W^\top V^{-1}W)^{-}W^\top V^{-1}.$$

The search minimises $\operatorname{tr}\lbrace K\thinspace C(X)^{+}\rbrace  = \operatorname{tr}\lbrace K\thinspace (C(X) + \tfrac1v \mathbf 1\mathbf 1^\top)^{-1}\rbrace $ over matrices $X \ge 0$ with row sums 1 and fixed column sums in every replicate. $K$ selects what matters: all pairs of treatments, or the main effects of a factorial.

**Factorial example.** For a 2 × 2 × 3 factorial, optimising for main effects lowers their variance to 55 % of a random layout. The price is 12 % more variance for the effects up to two-way interactions. Optimising for all pairs gives 86 % and 88 %.

```mermaid
flowchart LR
  A[Model: V, W, K] --> B[Kernel M]
  B --> C[Soft layout X]
  C -->|Sinkhorn: exact balance| D[tr K C⁺]
  D -->|gradient| C
  C -->|assignment| E[Exact layout]
  E -->|rank-two swaps| F[Final layout]
```

## Limits

- The soft problem is not convex. Its value is not a lower bound that proves a layout optimal.
- JAX can run the same code on a GPU. Only CPUs were tested here.
- The covariance parameters are taken as known. For uncertain values see [prior-elicitor-doe](https://github.com/lunganlungpg/prior-elicitor-doe).

## References

- Butler, D. G., Smith, A. B. and Cullis, B. R. (2014). On the design of field experiments with correlated treatment effects. *JABES* 19, 539–555.
- Cook, R. D. and Nachtsheim, C. J. (1980). A comparison of algorithms for constructing exact D-optimal designs. *Technometrics* 22, 315–324.
- Jang, E., Gu, S. and Poole, B. (2017). Categorical reparameterization with Gumbel-softmax. *ICLR*.
- Mena, G., Belanger, D., Linderman, S. and Snoek, J. (2018). Learning latent permutations with Gumbel-Sinkhorn networks. *ICLR*.
- Sinkhorn, R. and Knopp, P. (1967). Concerning nonnegative matrices and doubly stochastic matrices. *Pacific Journal of Mathematics* 21, 343–348.

MIT licence. To cite, see [CITATION.cff](CITATION.cff).
