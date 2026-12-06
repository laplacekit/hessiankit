"""Hessian approximations for PyTorch models.

hessiankit computes the exact diagonal of the generalized Gauss-Newton (GGN) matrix and
the Kronecker factors of KFAC, in its expand and reduce forms, for the layers of a model.
It takes the model, a batch, and output factors of the loss Hessian, and returns per-batch
sums together with the total weight of the examples that counted. Masks and per-example
weights are supported. The model runs once through forward hooks; the gradients come from
plain autograd.

The front door is `kfac` and `diagonal`: the model, an iterable of batches and a likelihood
(`Categorical`, `Bernoulli`, `Gaussian`, `FromHessian`), with the layers, the Fisher and the
KFAC form picked from the likelihood and the output's shape. `plan` states those choices
without computing. Underneath is `compute`, one batch with every choice made by hand; its
output factors come from `categorical`, `bernoulli`, `gaussian` or `from_dense`.

Three seams take new code, each a protocol passed as an argument: a `LayerRule` for a layer
type without a built-in rule, a `Likelihood` for another loss, and a `Reduction` for
another approximation, which `compute(reductions=...)` and `estimate` run like the built-in
`Diagonal` and `KFAC`. `hessiankit.testing` checks a reduction against the dense GGN.
"""

from importlib.metadata import version

from hessiankit._form import REDUCE_CANCEL_RATIO, REDUCE_COHERENCE
from hessiankit.compute import compute
from hessiankit.defaults import EXACT_MAX_PASSES, MC_SAMPLES, LayerInfo, Plan
from hessiankit.errors import (
    ArgumentTypeError,
    CaptureError,
    ConfigurationError,
    FactorError,
    FunctionalReuseError,
    HessiankitError,
    HessiankitWarning,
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
from hessiankit.front import Batch, diagonal, estimate, kfac, plan
from hessiankit.likelihoods import Bernoulli, Categorical, FromHessian, Gaussian, Likelihood
from hessiankit.reductions import (
    KFAC,
    APositions,
    Capture,
    ConvGroups,
    Diagonal,
    KFACType,
    Layer,
    Reduction,
    Requirements,
)
from hessiankit.results import LayerDiagonal, LayerKron, Result
from hessiankit.rules import DEFAULT_RULES, Conv2dRule, LayerRule, LinearRule

__version__ = version("hessiankit")
"""The installed version of hessiankit."""

__all__ = [
    "APositions",
    "ArgumentTypeError",
    "Batch",
    "Bernoulli",
    "Capture",
    "CaptureError",
    "Categorical",
    "ConfigurationError",
    "Conv2dRule",
    "ConvGroups",
    "DEFAULT_RULES",
    "Diagonal",
    "EXACT_MAX_PASSES",
    "FactorError",
    "Fisher",
    "FromHessian",
    "FunctionalReuseError",
    "Gaussian",
    "Grouping",
    "HessiankitError",
    "HessiankitWarning",
    "KFAC",
    "KFACType",
    "Kind",
    "Layer",
    "LayerDiagonal",
    "LayerInfo",
    "LayerKron",
    "LayerRule",
    "Likelihood",
    "LinearRule",
    "MC_SAMPLES",
    "OutputFactors",
    "Plan",
    "REDUCE_CANCEL_RATIO",
    "REDUCE_COHERENCE",
    "Reduction",
    "Requirements",
    "Result",
    "UnsupportedLayerError",
    "bernoulli",
    "categorical",
    "compute",
    "diagonal",
    "estimate",
    "from_dense",
    "gaussian",
    "kfac",
    "plan",
]
