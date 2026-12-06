# %% [markdown]
# ---
# title: Basics
# jupyter: python3
# ---
#
# We take a small classifier and a few batches, and ask **hessiankit** for the KFAC factors of its layers in one call.

# %%
import torch
from torch import nn

import hessiankit as hk

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 3)).eval()
batches = [(torch.randn(32, 6), torch.randint(0, 3, (32,))) for _ in range(4)]
likelihood = hk.Categorical()  # softmax cross-entropy

result = hk.kfac(model, batches, likelihood)

kron = result.kron["2"]
print(kron.a.shape, kron.g.shape, kron.total_weight)

# %% [markdown]
# `batches` can be any iterable of `(inputs, targets)`, a `DataLoader` say, and the result is the sum over all of them.
# The model is in eval mode: **hessiankit** runs it as it is, and in training mode batch statistics would couple the examples and dropout would make the result random.
# `hk.kfac` would warn us then, once per call.
# `total_weight` is the number of examples that went in, $W$, and the per-example average GGN of the last layer is approximated by $(G / W) \otimes (A / W)$.
#
# We didn't name any layer, nor say which Fisher or which KFAC form to use.
# `hk.plan` tells us what was picked, and why:

# %%
print(hk.plan(model, batches[0], likelihood))

# %% [markdown]
# Both `nn.Linear` layers are in, and each row gives its positions per example `T`, its number of parameters, and the sizes of its two factors.
# With three classes, the exact Fisher takes three backward passes per batch, which is cheap, so we get it exactly.
# With a vocabulary of 50,000 tokens it wouldn't be, and the plan would switch to Monte Carlo.
# The `r` and `form` columns are KFAC's form, picked per layer: here each layer sees one position per example, so `r` is 1, and expand and reduce agree. [Expand or reduce](kfac.py#expand-or-reduce) shows where they don't.
# `plan` runs the model forward and backward twice: once to see which layers the output depends on, and once to estimate `r`. It computes no Hessian, so we can call it before an expensive run.
# It also adds a note when the model is in training mode.
#
# Every choice can be overridden:

# %%
result = hk.kfac(
    model, batches, likelihood, layers=["2"], fisher="mc", mc_samples=4
)

print(list(result.kron), result.uncovered)
print(result.fisher, result.mc_samples, result.form)

# %% [markdown]
# `uncovered` names each parameter we left out, with the reason.
# The result also records what it ran with: the Fisher, its samples, and the KFAC form.
# The defaults leave out some trainable parameters too, and list them the same way: an `nn.Embedding`'s, since it has no rule, or the trainable bias of a frozen layer.
#
# ## A diagonal Laplace posterior
#
# `hk.diagonal` takes the same arguments, except `form`, and gives the exact diagonal of the GGN, summed over the batches.
# With a Gaussian prior of precision $\tau$, the diagonal of the posterior precision is that sum plus $\tau$, and the posterior variance is one over it:

# %%
diag = hk.diagonal(model, batches, likelihood)

tau = 1.0
variance = {
    name: (d + tau).reciprocal() for name, d in diag.by_parameter().items()
}
print(variance["2.weight"][0])

# %% [markdown]
# ::: {.callout-note collapse="true" title="The math"}
# For example $n$ with output $f_n$, let $J_n = \partial f_n / \partial \theta$ and $H_n$ the Hessian of the loss in $f_n$.
# The GGN of the loss summed over the data is $G = \sum_n J_n^\top H_n J_n$.
# **hessiankit** writes $H_n = \sum_e v_{n,e} v_{n,e}^\top$ with output factors $v_{n,e}$ and runs one backward pass per factor.
# There is one factor per entry of $f_n$, per class here, so the exact $H_n$ gets expensive for large outputs.
# Monte Carlo replaces it by $g_n g_n^\top$ with $g_n$ the gradient of the loss at a label sampled from the model, which takes one backward pass per sample and has expectation $H_n$.
#
# KFAC approximates the block of $G$ of one layer by $G_\ell \otimes A_\ell$, from the layer's inputs and output gradients.
# When a layer sees several positions per example (tokens, pixels), the expand form treats the positions as examples, and the reduce form sums them first ([Eschenhagen et al., 2023](https://arxiv.org/abs/2311.00636)).
# With one output position per example, the default picks per layer: reduce where the positions add up in the output (a pooled CNN), expand elsewhere, since reduce cancels to zero when positions enter the output with opposite signs. With several output positions (tokens, pixels) it takes expand.
# With a prior $\mathcal{N}(0, \tau^{-1} I)$, the Laplace posterior is $\mathcal{N}(\theta_\text{MAP}, (G + \tau I)^{-1})$.
# :::
#
# The defaults look at the likelihood, the shape of the output and, for KFAC's form, the output gradients on the first batch.
# Padding in models with several positions per example (tokens) goes in `position_mask=`, and models that don't return their output as a tensor take `forward=`; [By hand](by_hand.py) shows the layer underneath, where we make every choice ourselves.
#
# The pages under Hessian type go through what we approximate (the GGN, the Fisher, the empirical Fisher, any loss), and those under Hessian factorization the structure we keep of each layer's block (the diagonal, KFAC, EKFAC, dense blocks, low-rank).
