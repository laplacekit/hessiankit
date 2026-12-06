# %% [markdown]
# ---
# title: GGN (exact)
# jupyter: python3
# ---
#
# **hessiankit** works with output factors: vectors in the model's output space whose outer products sum to the Hessian of the loss with respect to the output.
# Backpropagating each factor through the model and summing the outer products of the results gives the GGN.
#
# Let's take a 3-class classifier with four examples.

# %%
import torch
from torch import nn

import hessiankit as hk

torch.manual_seed(0)
f = torch.randn(4, 3, dtype=torch.float64)  # logits [N, C]

fac = hk.categorical(f, kind="exact")
print(fac.num, tuple(fac.vectors.shape))

# %% [markdown]
# That's three factors for each example, one per class. `fac.vectors` has the factor axis first, then the logits' shape: `[E, N, C]`.
# Their outer products sum to the Hessian of the cross-entropy with respect to the logits, and `dense()` gives that sum, `[N, K, K]` with $K$ the size of one output.
# We can check it against `torch.func.hessian`:


# %%
def nll(fi, yi):
    return torch.nn.functional.cross_entropy(fi, yi, reduction="sum")


y = torch.tensor([0, 2, 1, 1])
H = torch.func.vmap(torch.func.hessian(nll))(f, y)  # [N, C, C]

print(torch.allclose(fac.dense(), H))

# %% [markdown]
# ::: {.callout-note collapse="true" title="The math"}
# Write the negative log-likelihood of one example as $L(f)$, with $f$ the model's output, and $H = \nabla_f^2 L$.
# Output factors are vectors $v_1, \dots, v_E$ with
#
# $$
# H = \sum_{e=1}^{E} v_e v_e^\top .
# $$
#
# For the softmax with probabilities $p$, $H = \operatorname{diag}(p) - p p^\top$, and the factors are $v_c = \sqrt{p_c}\,(e_c - p)$.
# The GGN of a parameter block $\theta$ is $J^\top H J$ with $J = \partial f / \partial \theta$, so
#
# $$
# J^\top H J = \sum_e (J^\top v_e)(J^\top v_e)^\top ,
# $$
#
# and each $J^\top v_e$ is one backward pass.
# :::
#
# `hk.bernoulli` and `hk.gaussian` work the same way.
# `hk.gaussian` also takes `sigma`, a number or a tensor with one value per output:

# %%
sigma = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
gauss = hk.gaussian(f, kind="exact", sigma=sigma)

print(gauss.dense()[0])

# %% [markdown]
# ## Several positions
#
# A sequence model gives logits `[N, C, T]`, a class per token.
# `class_dim` says where the classes are.
# With `grouping="full"` (the default) every token and class gets its own factor, so there are $T \times C$ of them, each nonzero at one token only.
# `grouping="columns"` sums each class's factor over the tokens, which leaves $C$ factors.
# That is cheaper, and it is what Curvlinops does for KFAC. It is exact for KFAC's expand form when the tokens don't interact in the model, and an approximation otherwise.
# [Masks and weights](masks.py) shows how to leave out padding tokens and void pixels (pixels whose label the loss ignores).

# %%
seq = torch.randn(4, 3, 10, dtype=torch.float64)  # [N, C, T]

full = hk.categorical(seq, kind="exact", class_dim=1)
cols = hk.categorical(seq, kind="exact", class_dim=1, grouping="columns")
print(full.num, cols.num)

# %% [markdown]
# ## Likelihood objects
#
# The helpers above take the output and the targets as they are.
# A segmentation target, though, often marks void pixels with the label 255, and a language model's targets mark padding with -100.
# `hk.Categorical`, `hk.Bernoulli`, `hk.Gaussian` and `hk.FromHessian` wrap the helpers. They also record which axes of the output form one event, such as the class axis.
# Given the void label as `ignore_index`, `Categorical` builds the output mask that `hk.compute` takes, and zeroes the factors at void pixels:

# %%
logits = torch.randn(2, 5, 4, 4, dtype=torch.float64)  # [N, C, H, W]
labels = torch.randint(0, 5, (2, 4, 4))
labels[0, :2] = 255  # two void rows

seg = hk.Categorical(class_dim=1, ignore_index=255)
print(seg.event_axes(logits))
print(tuple(seg.output_mask(logits, labels).shape))

emp = seg.factors(logits, labels, fisher="empirical")
print(bool((emp.vectors[:, 0, :, :2] == 0).all()))

# %% [markdown]
# The factors are zero on the void rows.
# The label 255 never reaches the helper, so `fisher="empirical"` doesn't raise on a label out of range.
# A loss without a helper goes through `hk.FromLoss` or `hk.FromHessian` ([Any loss](any_loss.py)).
#
# ## The GGN with the one-call functions
#
# The one-call functions `hk.diagonal`, `hk.kfac`, `hk.ekfac` and `hk.dense` take the likelihood object and build the factors for each batch. With `fisher="exact"` they compute the GGN from exact factors:

# %%
model = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 3)).eval()
batches = [(torch.randn(32, 6), torch.randint(0, 3, (32,))) for _ in range(4)]

result = hk.kfac(model, batches, hk.Categorical(), fisher="exact")
print(result.fisher, result.mc_samples)

# %% [markdown]
# Exact factors take one backward pass each, so the cost grows with the size of the output.
# The default, `fisher="auto"`, uses them when the first batch needs at most `hk.EXACT_MAX_PASSES` (64) passes, and the [Monte Carlo Fisher](fisher.py) otherwise.
