# %% [markdown]
# ---
# title: Your own layers
# jupyter: python3
# ---
#
# **hessiankit** needs a *rule* for each layer type, which says how to read the layer's input and output gradient. It has rules for `nn.Linear`, `nn.Conv1d`, `nn.Conv2d`, the affine parameters of the torch norms (`nn.LayerNorm`, `nn.RMSNorm`, `nn.GroupNorm`, `nn.BatchNorm1d`, `2d` and `3d`), and `nn.Embedding`, for the diagonal.
# Any other layer whose own parameters are a weight and an optional bias can get a rule too, and we write one here for `nn.Conv3d`.
#
# A rule has three methods.
# `check` raises `UnsupportedLayerError` for a layer or input the rule can't handle, `inputs` gives the layer's input as `[N, T, G, D_in]`, and `grads` gives the gradient at its output as `[N, T, D_out]`.
# `T` is the number of positions in an example (here the output voxels), and `G` the number of groups of output channels.
# The weight gradient of one position is then the outer product of the two, so the weight must flatten to `[D_out, D_in]` in the same order as the input (a rule whose layer stores it as `[D_in, D_out]` sets `transposed = True`).
# For a convolution, `D_in` is a patch of the input: `C_in / G` channels times `kd * kh * kw` taps, channel-major, the order `weight.flatten(1)` gives for a `[C_out, C_in / G, kd, kh, kw]` kernel.
# `F.unfold` only cuts patches from images, so we slide a window along each of the three axes with `Tensor.unfold`.

# %%
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

import hessiankit as hk


@dataclass(frozen=True)
class Conv3dRule:
    def check(self, module, x, name):
        if not isinstance(module, nn.Conv3d) or x.ndim != 5:
            raise hk.UnsupportedLayerError(
                f"{name}: needs an nn.Conv3d on [N, C, D, H, W]"
            )

        if (
            isinstance(module.padding, str)
            or module.padding_mode != "zeros"
            or module.dilation != (1, 1, 1)
        ):
            raise hk.UnsupportedLayerError(
                f"{name}: only integer zero padding and no dilation"
            )

    def inputs(self, module, x):
        pd, ph, pw = module.padding
        x = F.pad(x, (pw, pw, ph, ph, pd, pd))

        # A window along each spatial axis: [N, C, D', H', W', kd, kh, kw].
        for axis, (k, s) in enumerate(
            zip(module.kernel_size, module.stride, strict=True)
        ):
            x = x.unfold(2 + axis, k, s)

        # The positions first, then each patch channel-major: [N, T, C, kd, kh, kw].
        x = x.permute(0, 2, 3, 4, 1, 5, 6, 7).flatten(1, 3)

        return x.reshape(*x.shape[:2], module.groups, -1)

    def grads(self, module, g):
        return g.flatten(2).transpose(
            1, 2
        )  # [N, C_out, D', H', W'] -> [N, T, C_out]


# %% [markdown]
# A layer gets the rule of the first class in its MRO that `rules` lists, so a subclass
# of `nn.Linear` gets `LinearRule` unless we list the subclass itself. We add ours to the
# built-in ones:

# %%
torch.manual_seed(0)
model = (
    nn.Sequential(
        nn.Conv3d(2, 4, 3, padding=1, stride=2, groups=2),
        nn.Tanh(),
        nn.Flatten(),
        nn.Linear(4 * 3 * 3 * 3, 3),
    )
    .double()
    .eval()
)
x = torch.randn(16, 2, 5, 5, 5, dtype=torch.float64)  # [N, C, D, H, W]

rules = {**hk.DEFAULT_RULES, nn.Conv3d: Conv3dRule()}


def factors(f):
    return hk.categorical(f, kind="exact")


result = hk.compute(
    model, None, x, factors, layers=["0", "3"], diagonal=True, rules=rules
)
print(result.diagonal["0"].weight.shape)

# %% [markdown]
# Without the rule, `compute` raises an error that says how to pass one:

# %%
try:
    hk.compute(model, None, x, factors, layers=["0"], diagonal=True)
except hk.UnsupportedLayerError as error:
    print(error)

# %% [markdown]
# Before trusting a new rule, we compare it with the dense GGN from `torch.func`, computed without **hessiankit**:

# %%
params = {k: v.detach() for k, v in model.named_parameters()}


def output(p, xi):
    return torch.func.functional_call(model, p, (xi.unsqueeze(0),))[0]


def ggn_diagonal(xi):
    jac = torch.func.jacrev(output)(params, xi)  # each [C, *param.shape]
    p = output(params, xi).softmax(-1)
    H = torch.diag(p) - torch.outer(p, p)

    return {
        k: torch.einsum("k...,kl,l...->...", j, H, j) for k, j in jac.items()
    }


dense = {k: v.sum(0) for k, v in torch.func.vmap(ggn_diagonal)(x).items()}

print(torch.allclose(result.diagonal["0"].weight, dense["0.weight"]))
print(torch.allclose(result.diagonal["0"].bias, dense["0.bias"]))

# %% [markdown]
# `compute` also checks a rule as it goes, with the gradient check (`check_reuse`).
# On the first output factor that reaches the layer, it rebuilds the weight gradient from `inputs` and `grads` and compares it with the one autograd computes.
# A rule that gets the order of the positions wrong fails the gradient check:


# %%
class Flipped(Conv3dRule):
    def grads(self, module, g):
        return g.flatten(2).transpose(1, 2).flip(1)  # the positions reversed


try:
    hk.compute(
        model,
        None,
        x,
        factors,
        layers=["0"],
        diagonal=True,
        rules={**hk.DEFAULT_RULES, nn.Conv3d: Flipped()},
    )
except hk.FunctionalReuseError as error:
    print(error)

# %% [markdown]
# `check_reuse=False` turns the gradient check off.
# It can't catch everything: a rule that permutes the positions of `inputs` and `grads` the same way passes it, and gives the right diagonal anyway.

# %% [markdown]
# ## Layers of other libraries
#
# Some layers of other libraries compute what a built-in rule computes, and the built-in rule takes them with an option.
# GPT-2's `Conv1D` computes `x @ weight + bias` with its weight stored `[in, out]`, the transpose of `nn.Linear`'s.
# Llama's `LlamaRMSNorm` is an RMSNorm of its own class that keeps its epsilon as `variance_epsilon`:
#
# ```python
# from transformers.models.llama.modeling_llama import LlamaRMSNorm
# from transformers.pytorch_utils import Conv1D
#
# rules = {
#     **hk.DEFAULT_RULES,
#     Conv1D: hk.LinearRule(transposed=True),
#     LlamaRMSNorm: hk.RMSNormRule(eps=model.config.rms_norm_eps),
# }
# result = hk.kfac(model, batches, likelihood, rules=rules)
# ```
#
# With `transposed=True`, KFAC's factors, EKFAC, the dense blocks and the low-rank vectors are in the order of `[D_out, D_in]`, the transpose of the stored weight; the diagonal comes in the weight's own shape.
# The gradient check refuses a layer whose autograd gradient isn't the one the rule rebuilds.
#
# ## Token ids {#token-ids}
#
# An `nn.Embedding` is a linear layer on one-hot inputs of size $V$, the vocabulary.
# Those inputs would be $V$ wide at every position, so `hk.EmbeddingRule` sets `one_hot = True` and its `inputs` gives the token ids `[N, T]` instead, `-1` for a position that adds to no row.
# The gradient of row $v$ for example $n$ is then $\sum_{t:\, i_{n,t} = v} d_{n,t}$, and the diagonal squares it per example, so memory doesn't grow with $V$.
#
# Only a reduction whose `requires` has `one_hot=True` takes such a layer, and among the built-ins that is `hk.Diagonal`: KFAC's $A$ of an embedding is $V \times V$.
# `hk.kfac` lists the embedding in `uncovered`, and `hk.diagonal` covers it.
# To have both in one pass (the diagonal for the embedding, KFAC for the rest), we give a KFAC that takes the layer and leaves it alone:
#
# ```python
# class KFACSkippingIds(hk.KFAC):
#     requires = hk.Requirements(signs_allowed=False, one_hot=True)
#
#     def init(self, layer):
#         return None if layer.one_hot else super().init(layer)
#
#     def update(self, state, capture):
#         return state if capture.layer.one_hot else super().update(state, capture)
#
#     def merge(self, a, b):
#         return a if a is None else super().merge(a, b)
#
#
# reductions = {"rest": KFACSkippingIds("expand"), "diagonal": hk.Diagonal()}
# result = hk.estimate(model, batches, likelihood, reductions)
# result.extra["rest"]["head"], result.diagonal["embed"]
# ```
