# %% [markdown]
# ---
# title: Basics
# jupyter: python3
# ---
#
# We take a small classifier and a few batches, and ask **hessiankit** for the [KFAC](kfac.py) factors of its layers in one call.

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
# We put the model in eval mode, since **hessiankit** runs it as it is.
# In training mode, batch norm would make each example's output depend on the rest of the batch, and dropout would make the result random; `hk.kfac` warns once per call if the model is in training mode.
# `total_weight` is the number of examples that went in, $W$, and the per-example average GGN of the last layer is approximated by $(G / W) \otimes (A / W)$, with $A$ = `kron.a` and $G$ = `kron.g`.
#
# We didn't name any layer, nor say which Fisher or which KFAC form to use.
# `hk.plan` shows what `hk.kfac` picked, and why:

# %%
print(hk.plan(model, batches[0], likelihood))

# %% [markdown]
# Both `nn.Linear` layers are included. Each row gives the layer's number of positions per example `T` (tokens or pixels; 1 here), its number of parameters, and the sizes of its two factors.
# With three classes, the exact Fisher takes three backward passes per batch, which is cheap, so `hk.kfac` uses it.
# With a vocabulary of 50,000 tokens it would take 50,000, and `hk.kfac` would use the [Monte Carlo Fisher](fisher.py) instead.
# The `form` column is KFAC's form, expand or reduce, picked per layer from `r`: the trace of $G$ under reduce divided by its trace under expand.
# Here each layer has one position per example, so `r` is 1 and the two forms agree. [Expand or reduce](kfac.py#expand-or-reduce) shows where they don't.
# `plan` runs the model forward and backward twice: once to find the layers the output depends on, and once to estimate `r`. It computes no Hessian, so we can call it before an expensive run.
# It also adds a note when the model is in training mode.
#
# We can override every choice:

# %%
result = hk.kfac(
    model, batches, likelihood, layers=["2"], fisher="mc", mc_samples=4
)

print(list(result.kron), result.uncovered)
print(result.fisher, result.mc_samples, result.form)

# %% [markdown]
# `uncovered` names each parameter we left out, with the reason.
# The result also records the Fisher, the number of Monte Carlo samples and the KFAC form it used.
# Without `layers=`, `hk.kfac` also leaves out some trainable parameters and lists them the same way: those of an `nn.Embedding`, which has no built-in layer rule, or the trainable bias of a frozen layer.
#
# ## The diagonal
#
# `hk.diagonal` takes the same arguments, except `form`, and gives the exact diagonal of the GGN, summed over the batches.
# KFAC's block has a diagonal too, the outer product of the diagonals of $G$ and $A$, divided by $W$.
# With $d$ the exact diagonal and $\hat d$ KFAC's, we measure how far apart they are with the relative error $\lVert d - \hat d \rVert / \lVert d \rVert$:

# %%
d = hk.diagonal(model, batches, likelihood).diagonal["2"]
exact = torch.cat(
    [d.weight, d.bias[:, None]], 1
)  # [D_out, D_in + 1], as KFAC's

kron = hk.kfac(model, batches, likelihood).kron["2"]
approx = torch.outer(kron.g.diagonal(), kron.a.diagonal()) / kron.total_weight

error = torch.linalg.norm(approx - exact) / torch.linalg.norm(exact)
print(f"relative error {error:.2f}")

# %% [markdown]
# On this small MLP, KFAC's diagonal is close to the exact one.
# On conv nets it can be far off ([Conventions](../conventions.qmd#kfac-on-convolutional-nets)), and `hk.diagonal` is the one to take.
#
# ::: {.callout-note collapse="true" title="The math"}
# For example $n$ with output $f_n$, let $J_n = \partial f_n / \partial \theta$ and $H_n$ the Hessian of the loss in $f_n$.
# The GGN of the loss summed over the data is $G = \sum_n J_n^\top H_n J_n$.
# **hessiankit** writes $H_n = \sum_e v_{n,e} v_{n,e}^\top$ with output factors $v_{n,e}$ and runs one backward pass per factor.
# There is one factor per entry of $f_n$, per class here, so the exact $H_n$ gets expensive for large outputs.
# Monte Carlo replaces it by $g_n g_n^\top$ with $g_n$ the gradient of the loss at a label sampled from the model, which takes one backward pass per sample and has expectation $H_n$.
#
# KFAC approximates the block of $G$ of one layer by $G_\ell \otimes A_\ell$, from the layer's inputs and output gradients.
# When a layer has several positions per example (tokens, pixels), the expand form treats the positions as examples, and the reduce form sums them first ([Eschenhagen et al., 2023](https://arxiv.org/abs/2311.00636)).
# With one output position per example, `hk.kfac` picks per layer: reduce where the positions add up in the output (a pooled CNN), expand elsewhere, since reduce cancels to zero when positions enter the output with opposite signs. With several output positions (tokens, pixels) it takes expand.
# :::
#
# `hk.kfac`, `hk.diagonal`, `hk.ekfac`, `hk.dense` and `hk.estimate` are the one-call functions: each takes all the batches in one call and makes its choices from the likelihood, the shape of the output and, for KFAC's form, the output gradients on the first batch. `hk.plan` reports those choices.
# For padded token sequences, we pass a function that returns the attention mask as `position_mask=` ([Masks and weights](masks.py)). For a model whose output isn't a tensor, we pass `forward=`.
# [Calling `hk.compute`](by_hand.py) shows the function underneath, where we make every choice ourselves.
#
# The pages under Hessian type go through what we approximate (the GGN, the Fisher, the empirical Fisher, any loss), and those under Hessian factorization how we store each layer's block (the diagonal, KFAC, EKFAC, dense blocks, low-rank).
# [Approximation error](error.py) compares them all with the exact GGN of a small network.
# [**laplacekit**](https://laplacekit.org) builds the Laplace approximation on top of these results.
