"""Hessian approximations for PyTorch models.

hessiankit computes the exact diagonal of the generalized Gauss-Newton (GGN) matrix, the
Kronecker factors of KFAC, in its expand and reduce forms, and EKFAC, for the layers of a
model.
It takes the model, a batch, and output factors of the loss Hessian, and returns per-batch
sums together with the total weight of the examples that counted. Masks and per-example
weights are supported. The model runs forward once per batch, with hooks on the layers; the
gradients come from autograd.

The front door is `kfac`, `ekfac` and `diagonal`. Each takes the model, an iterable of batches
and a likelihood (`Categorical`, `Bernoulli`, `Gaussian`, `FromHessian`, `FromLoss`), and picks
the layers, the Fisher and the KFAC form from the likelihood, the output's shape and, for the
form, the first batch's output gradients. `plan` states those choices without computing.
Underneath is `compute`, one batch with every choice made by hand; its output factors come
from `categorical`, `bernoulli`, `gaussian` or `from_dense`.

Three protocols take new code, each passed as an argument: a `LayerRule` for a layer
type without a built-in rule, a `Likelihood` for another loss, and a `Reduction` for
another approximation, which `compute(reductions=...)` and `estimate` run like the built-in
`Diagonal`, `KFAC` and `EKFAC`. `hessiankit.testing` checks a reduction against the dense GGN.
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
from hessiankit.front import Batch, diagonal, ekfac, estimate, kfac, plan
from hessiankit.likelihoods import (
    Bernoulli,
    Categorical,
    FromHessian,
    FromLoss,
    Gaussian,
    Likelihood,
)
from hessiankit.reductions import (
    EKFAC,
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
from hessiankit.results import LayerDiagonal, LayerEKFAC, LayerKron, Result
from hessiankit.rules import (
    DEFAULT_RULES,
    BatchNormRule,
    Conv1dRule,
    Conv2dRule,
    GroupNormRule,
    LayerNormRule,
    LayerRule,
    LinearRule,
    RMSNormRule,
)

__version__ = version("hessiankit")
"""The installed version of hessiankit."""

__all__ = [
    "APositions",
    "ArgumentTypeError",
    "Batch",
    "BatchNormRule",
    "Bernoulli",
    "Capture",
    "CaptureError",
    "Categorical",
    "ConfigurationError",
    "Conv1dRule",
    "Conv2dRule",
    "ConvGroups",
    "DEFAULT_RULES",
    "Diagonal",
    "EKFAC",
    "EXACT_MAX_PASSES",
    "FactorError",
    "Fisher",
    "FromHessian",
    "FromLoss",
    "FunctionalReuseError",
    "Gaussian",
    "GroupNormRule",
    "Grouping",
    "HessiankitError",
    "HessiankitWarning",
    "KFAC",
    "KFACType",
    "Kind",
    "Layer",
    "LayerDiagonal",
    "LayerEKFAC",
    "LayerInfo",
    "LayerKron",
    "LayerNormRule",
    "LayerRule",
    "Likelihood",
    "LinearRule",
    "MC_SAMPLES",
    "OutputFactors",
    "Plan",
    "REDUCE_CANCEL_RATIO",
    "REDUCE_COHERENCE",
    "RMSNormRule",
    "Reduction",
    "Requirements",
    "Result",
    "UnsupportedLayerError",
    "bernoulli",
    "categorical",
    "compute",
    "diagonal",
    "ekfac",
    "estimate",
    "from_dense",
    "gaussian",
    "kfac",
    "plan",
]
