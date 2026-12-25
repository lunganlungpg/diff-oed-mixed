"""Differentiable optimal design for linear mixed models."""

from .exact import (
    is_relaxed_optimum,
    random_design,
    round_layout,
    swap_descent,
    swap_gains,
    to_matrix,
)
from .mirror import mirror_descent
from .model import (
    Problem,
    add_random,
    ar1,
    criterion,
    factorial_weights,
    field_covariance,
    indicator,
    information_kernel,
    mean_pair_variance,
    resolvable,
)
from .relax import optimise, sinkhorn, soft_criterion

__all__ = [
    "Problem", "add_random", "ar1", "criterion", "factorial_weights", "field_covariance",
    "indicator", "information_kernel", "is_relaxed_optimum", "mean_pair_variance", "mirror_descent", "optimise",
    "random_design", "resolvable", "round_layout", "sinkhorn", "soft_criterion",
    "swap_descent", "swap_gains", "to_matrix",
]  # fmt: skip
__version__ = "0.1.0"
