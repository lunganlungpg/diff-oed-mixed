# Methods

## Notation and assumptions

| Symbol | Meaning |
| --- | --- |
| $n, v$ | number of plots and treatments |
| $X$ | $n \times v$ incidence matrix, one 1 in each row |
| $W$ | fixed nuisance effects; its columns span the vector $\mathbf 1$ |
| $V$ | variance of $y$, known and positive definite: random blocks, correlated errors, nugget |
| $K$ | $v \times v$ weight matrix with $K \ge 0$, $K\mathbf 1 = 0$ |

Generalised least squares gives $\operatorname{var}(L\hat\tau) = L\thinspace C^{+}L^\top$ for contrasts $L\mathbf 1 = 0$, where $C = X^\top M X$. With $K = L^\top L$ the total variance of the contrasts is $\operatorname{tr}(K C^{+})$. For $K = I - \mathbf 1\mathbf 1^\top / v$ it is $\tfrac{v-1}{2}$ times the average variance of a pairwise difference.

## The shifted inverse

Because $X\mathbf 1 = \mathbf 1$ and $M\mathbf 1 = 0$, also $C\mathbf 1 = 0$. If all contrasts are estimable, $C$ has rank $v-1$, and

$$\left(C + \tfrac1v\mathbf 1\mathbf 1^\top\right)^{-1} = C^{+} + \tfrac1v\mathbf 1\mathbf 1^\top .$$

Multiplying by $K$ removes the last term. An ordinary inverse is smooth, so it can be differentiated. This stays true for soft layouts, since only the row sums of $X$ are used.

## The relaxation

For each replicate $g$ with counts $m_{gk}$ let

$$\mathcal B = \Big\lbrace X \ge 0 : \textstyle\sum_k X_{ik} = 1,\ \sum_{i \in g} X_{ik} = m_{gk}\Big\rbrace .$$

The corners of $\mathcal B$ are exactly the exact layouts (Birkhoff's theorem). Sinkhorn scaling of $\exp\lbrace (\Theta + \text{Gumbel noise})/T\rbrace $ gives a point of $\mathcal B$. The search changes $\Theta$ by Adam while the temperature $T$ and the noise fall.

The gradient has the closed form

$$\nabla_X \operatorname{tr}(K A^{-1}) = -2\thinspace M X A^{-1} K A^{-1}, \qquad A = X^\top M X + \tfrac1v\mathbf 1\mathbf 1^\top,$$

which `mirror_descent` uses with multiplicative steps. The tests compare it with automatic differentiation.

## Why mixing is bad, and why the gradient gets stuck

**Mixing loses information.** For layouts $X_1, X_2, \dots$ with weights $w_i \ge 0$, $\sum w_i = 1$,

$$\sum_i w_i X_i^\top M X_i - \Big(\sum_i w_iX_i\Big)^{\top} M \Big(\sum_i w_iX_i\Big) = \sum_i w_i (X_i - \bar X)^\top M (X_i - \bar X) \succeq 0 .$$

A mixture is never better informed than the average of its parts. In the centre of $\mathcal B$, where all treatments are mixed equally, $C = 0$. The soft problem therefore pulls towards the corners. This is convenient, because little is lost in rounding, but it also means that a corner is hard to leave.

**A test for traps.** An exact layout $X$ is a first-order local optimum if $\langle \nabla, Y - X\rangle \ge 0$ for all $Y \in \mathcal B$. The minimum over $Y$ is attained at a corner, so one assignment problem per replicate decides it (`is_relaxed_optimum`). In the examples 299 of 300 random layouts passed. A full swap jumps over the ridge between two corners, a gradient step does not.

## Swap descent

Let plots $i$ and $j$ carry treatments $a \ne b$. Put $u = e_b - e_a$, $w = X^\top M(e_i - e_j)$ and $g = M_{ii} + M_{jj} - 2M_{ij}$. After the swap

$$A' = A + wu^\top + uw^\top + g\thinspace uu^\top,$$

and Woodbury's identity needs only the $2\times2$ matrix built from $u^\top A^{-1}u$, $u^\top A^{-1}w$ and $w^\top A^{-1}w$. `swap_gains` evaluates all $n(n-1)/2$ swaps at once in $O(n^2 v)$ operations.

## Checks

- The criterion equals the trace of the Moore–Penrose inverse, and $2/r$ for complete blocks with independent errors.
- Swap gains agree with recomputed criteria for three choices of $K$.
- Rounding returns an exact layout unchanged and always keeps the margins.
- Mixing never increases information (smallest eigenvalue of the gap $\ge 0$).

The factorial weights in `factorial_weights` give each effect the same weight per degree of freedom.
