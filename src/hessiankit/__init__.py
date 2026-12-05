"""Hessian approximations for PyTorch models.

hessiankit computes the exact diagonal of the generalized Gauss-Newton (GGN) matrix and
the Kronecker factors of KFAC, in its expand and reduce forms, for the layers of a model.
It takes the model, a batch, and output factors of the loss Hessian, and returns per-batch
sums together with the total weight of the examples that counted. Masks and per-example
weights are supported. The model runs once through forward hooks; the gradients come from
plain autograd.
"""

from hessiankit.errors import (
    CaptureError,
    FactorError,
    FunctionalReuseError,
    HessiankitError,
    UnsupportedLayerError,
)
from hessiankit.factors import (
    Grouping,
    Kind,
    OutputFactors,
    bernoulli,
    categorical,
    from_dense,
    gaussian,
)
from hessiankit.rules import DEFAULT_RULES, Conv2dRule, LayerRule, LinearRule

__all__ = [
    "CaptureError",
    "Conv2dRule",
    "DEFAULT_RULES",
    "FactorError",
    "FunctionalReuseError",
    "Grouping",
    "HessiankitError",
    "Kind",
    "LayerRule",
    "LinearRule",
    "OutputFactors",
    "UnsupportedLayerError",
    "bernoulli",
    "categorical",
    "from_dense",
    "gaussian",
]
