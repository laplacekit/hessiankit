"""Hessian approximations for PyTorch models.

hessiankit computes the exact diagonal of the generalized Gauss-Newton (GGN) matrix and
the Kronecker factors of KFAC, in its expand and reduce forms, for the layers of a model.
It takes the model, a batch, and output factors of the loss Hessian, and returns per-batch
sums together with the total weight of the examples that counted. Masks and per-example
weights are supported. The model runs once through forward hooks; the gradients come from
plain autograd.

The entry point is `compute`. The output factors come from `categorical`, `bernoulli`,
`gaussian` or `from_dense`, or from a likelihood object (`Categorical`, `Bernoulli`,
`Gaussian`, `FromHessian`) that also knows the output's event axes and void labels.
Layers without a built-in rule take a `LayerRule`.
"""

from hessiankit.compute import KFACType, compute
from hessiankit.errors import (
    CaptureError,
    FactorError,
    FunctionalReuseError,
    HessiankitError,
    UnsupportedLayerError,
)
from hessiankit.factors import (
    Fisher,
    Grouping,
    Kind,
    OutputFactors,
    bernoulli,
    categorical,
    from_dense,
    gaussian,
)
from hessiankit.likelihoods import Bernoulli, Categorical, FromHessian, Gaussian, Likelihood
from hessiankit.results import LayerDiagonal, LayerKron, Result
from hessiankit.rules import DEFAULT_RULES, Conv2dRule, LayerRule, LinearRule

__all__ = [
    "Bernoulli",
    "CaptureError",
    "Categorical",
    "Conv2dRule",
    "DEFAULT_RULES",
    "FactorError",
    "Fisher",
    "FromHessian",
    "FunctionalReuseError",
    "Gaussian",
    "Grouping",
    "HessiankitError",
    "KFACType",
    "Kind",
    "LayerDiagonal",
    "LayerKron",
    "LayerRule",
    "Likelihood",
    "LinearRule",
    "OutputFactors",
    "Result",
    "UnsupportedLayerError",
    "bernoulli",
    "categorical",
    "compute",
    "from_dense",
    "gaussian",
]
