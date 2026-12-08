"""Hessian approximations for PyTorch models.

hessiankit computes the exact diagonal of the generalized Gauss-Newton (GGN) matrix, the
Kronecker factors of KFAC, in its expand and reduce forms, EKFAC, and the dense GGN block of
each layer (`Dense`, `LayerDense`), for the layers of a model. `low_rank` keeps the top
eigenpairs of EKFAC's or the dense blocks across layers (`LayerLowRank`).
It takes the model, a batch, and output factors of the loss Hessian (vectors at the
model output whose signed outer products sum to that Hessian), and returns sums over the
batch together with the total weight of the examples included. Masks and per-example
weights are supported. The model runs forward once per batch, with hooks on the layers; the
gradients come from autograd.

The one-call functions `kfac`, `ekfac`, `diagonal`, `dense` and `estimate` compute over
all batches in one call. Each takes the model, an iterable of batches and a likelihood
(`Categorical`, `Bernoulli`, `Gaussian`, `FromHessian`, `FromLoss`), and picks the layers,
the Fisher and the KFAC form from the likelihood, the output's shape and, for the form, the
first batch's output gradients. `plan` reports those choices without computing anything.
They call `compute`, which handles one batch and takes every choice as an argument; its
output factors come from `categorical`, `bernoulli`, `gaussian` or `from_dense`.

Three protocols take new code, each passed as an argument: a `LayerRule` for a layer
type without a built-in rule, a `Likelihood` for another loss, and a `Reduction` for
another approximation, which `compute(reductions=...)` and `estimate` run like the built-in
`Diagonal`, `KFAC`, `EKFAC` and `Dense`. `hessiankit.testing` checks a reduction against
the dense GGN.
"""

from importlib.metadata import version

from hessiankit._form import REDUCE_CANCEL_RATIO, REDUCE_COHERENCE
from hessiankit.compute import compute
from hessiankit.defaults import DENSE_MAX_ENTRIES, EXACT_MAX_PASSES, MC_SAMPLES, LayerInfo, Plan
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
from hessiankit.front import Batch, dense, diagonal, ekfac, estimate, kfac, plan
from hessiankit.likelihoods import (
    Bernoulli,
    Categorical,
    FromHessian,
    FromLoss,
    Gaussian,
    Likelihood,
)
from hessiankit.lowrank import low_rank
from hessiankit.reductions import (
    EKFAC,
    KFAC,
    APositions,
    Capture,
    ConvGroups,
    Dense,
    Diagonal,
    KFACType,
    Layer,
    Reduction,
    Requirements,
)
from hessiankit.results import (
    LayerDense,
    LayerDiagonal,
    LayerEKFAC,
    LayerKron,
    LayerLowRank,
    Result,
)
from hessiankit.rules import (
    DEFAULT_RULES,
    BatchNormRule,
    Conv1dRule,
    Conv2dRule,
    EmbeddingRule,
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
    "DENSE_MAX_ENTRIES",
    "Dense",
    "Diagonal",
    "EKFAC",
    "EXACT_MAX_PASSES",
    "EmbeddingRule",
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
    "LayerDense",
    "LayerDiagonal",
    "LayerEKFAC",
    "LayerInfo",
    "LayerKron",
    "LayerLowRank",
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
    "dense",
    "diagonal",
    "ekfac",
    "estimate",
    "from_dense",
    "gaussian",
    "kfac",
    "low_rank",
    "plan",
]
