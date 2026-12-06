# %% [markdown]
# ---
# title: Classifiers
# jupyter: python3
# ---
#
# A Laplace approximation turns a trained classifier into a Bayesian one, which is less overconfident away from its data.
# **hessiankit** gives it the Hessian approximation at the MAP estimate, here for a small CNN.
# [From factors to predictions](../quickstart/predictions.py) takes it from there to a posterior and predictions.

# %%
import torch
from torch import nn

import hessiankit as hk

torch.manual_seed(0)
model = nn.Sequential(
    nn.Conv2d(3, 8, 3, padding=1),
    nn.BatchNorm2d(8),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(8, 16, 3, padding=1),
    nn.ReLU(),
    nn.AdaptiveAvgPool2d(1),
    nn.Flatten(),
    nn.Linear(16, 10),
).eval()

batches = [
    (torch.randn(32, 3, 16, 16), torch.randint(0, 10, (32,))) for _ in range(4)
]
likelihood = hk.Categorical()

print(hk.plan(model, batches[0], likelihood))

# %% [markdown]
# The layers `plan` picks are the two convolutions, the `BatchNorm2d` and the linear head.
# A convolution has one position per output pixel ($T = 256$ and $64$).
# The global average pool averages the pixels into one output, so their output gradients point the same way.
# `plan` measures this with each layer's coherence `r`: about $T$ when the gradients at all $T$ positions agree, near 0 when they cancel.
# Here `r` is far above 4, the threshold above which `hk.kfac` uses KFAC's reduce form.
# So KFAC takes reduce for both convolutions and the `BatchNorm2d`, which sums the pixels' gradients before the outer product. The expand form would treat each pixel as an example with $1/T$ of the gradient, and its $G$ would come out up to $T$ times too small.
# Ten classes take ten backward passes per batch, so the Fisher is exact.
# The `BatchNorm2d` has a scale and a shift per channel, so its $A$ and $G$ are one $2 \times 2$ and one $1 \times 1$ per channel. It needs eval mode: in training mode its rule rejects it, and `plan` lists it as uncovered.
#
# `hk.kfac` and `hk.diagonal` take the same arguments:

# %%
kron = hk.kfac(model, batches, likelihood)
diag = hk.diagonal(model, batches, likelihood)

print(kron.kron["8"].a.shape, kron.kron["8"].g.shape, kron.uncovered)

# %% [markdown]
# We check the head against a closed form.
# It is linear in the features $\phi_n$ it gets, so its GGN diagonal is $\sum_n \lambda_{n,c}\, \phi_{n,d}^2$ for weight $W_{cd}$ and $\sum_n \lambda_{n,c}$ for bias $b_c$, with $\lambda_{n,c} = p_{n,c} (1 - p_{n,c})$ the diagonal of the softmax Hessian.
# We compute that from the features and the logits directly, and compare:

# %%
x = torch.cat([b[0] for b in batches])

with torch.no_grad():
    phi = model[:-1](x).double()
    p = model(x).double().softmax(-1)

lam = p * (1 - p)
weight, bias = lam.T @ phi**2, lam.sum(0)

head = diag.diagonal["8"]
print(torch.allclose(head.weight, weight), torch.allclose(head.bias, bias))

# %% [markdown]
# ## When to override
#
# - Only the last layer, as in last-layer Laplace: `layers=["8"]`.
# - More than 64 classes switch the Fisher to Monte Carlo, with four samples per example for KFAC and 32 for the diagonal; pass `mc_samples=` for more, or `fisher="exact"` for one backward pass per class.
# - Frozen layers are left out by default. To leave out trainable ones, list the layers you want.
# - For a diagonal posterior, take `hk.diagonal`, not the diagonal of KFAC: on conv nets the two can be far apart ([Conventions](../conventions.qmd#kfac-on-convolutional-nets)).
# - `form="expand"` treats each pixel as an example on every layer. It is what `hk.kfac` picks by itself when the classifier has no pool and the pixels feed the head through a `Flatten`, where their gradients don't add up; [Conventions](../conventions.qmd#kfac-form) has the numbers.
