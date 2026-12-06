# %% [markdown]
# ---
# title: Fisher (Monte Carlo)
# jupyter: python3
# ---
#
# An example has one exact factor per entry of its output, so with many classes or long sequences the exact GGN takes many backward passes.
# `kind="mc"` instead draws labels from the model and gives the Monte Carlo (MC) Fisher, one factor per draw.
# We take the 3-class example of the [GGN](factors.py) page again:

# %%
import torch
from torch import nn

import hessiankit as hk

torch.manual_seed(0)
f = torch.randn(4, 3, dtype=torch.float64)  # logits [N, C]
y = torch.tensor([0, 2, 1, 1])


def nll(fi, yi):
    return torch.nn.functional.cross_entropy(fi, yi, reduction="sum")


H = torch.func.vmap(torch.func.hessian(nll))(f, y)  # [N, C, C]

gen = torch.Generator().manual_seed(0)
mc = hk.categorical(f, kind="mc", generator=gen, mc_samples=10_000)

print(mc.num)
print(torch.linalg.norm(mc.dense() - H) / torch.linalg.norm(H))

# %% [markdown]
# The MC estimate is unbiased, so with more samples it gets closer to the exact Hessian.
# Pass a generator to get the same draws every time.
# `hk.bernoulli` and `hk.gaussian` take the same `kind`, `generator` and `mc_samples`.
#
# ::: {.callout-note collapse="true" title="The math"}
# The MC Fisher replaces the output Hessian $H$ by $(e_{\tilde y} - p)(e_{\tilde y} - p)^\top$ with $\tilde y \sim p$, whose mean is $H$.
# In general, it replaces $H_n$ by $g_n g_n^\top$, with $g_n$ the gradient of the loss in the output at a label sampled from the model.
# That takes one backward pass per sample and has expectation $H_n$, so the Fisher and the GGN are the same matrix here, and MC estimates it.
# :::
#
# ## Monte Carlo with the one-call functions
#
# A token model with 12 tokens and 10 classes needs $12 \times 10 = 120$ exact factors per example, more than `hk.EXACT_MAX_PASSES` (64).
# So `hk.kfac` uses the MC Fisher without being asked, and `hk.plan` prints the reason:

# %%
model = (
    nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 10))
    .double()
    .eval()
)
batches = [
    (
        torch.randn(32, 12, 8, dtype=torch.float64),
        torch.randint(0, 10, (32, 12)),
    )
    for _ in range(4)
]
likelihood = hk.Categorical()

result = hk.kfac(model, batches, likelihood)
print(result.fisher, result.mc_samples)
print(hk.plan(model, batches[0], likelihood))

# %% [markdown]
# The number of samples per example depends on the function (`hk.kfac`, `hk.diagonal`, ...), and `mc_samples=` overrides it:

# %%
print(dict(hk.MC_SAMPLES))

result = hk.diagonal(model, batches, likelihood, fisher="mc", mc_samples=8)
print(result.fisher, result.mc_samples)

# %% [markdown]
# With `generator=None`, every call seeds a new generator with 0, so every call draws the same labels.
# If we pass the same generator to several calls, each call draws new labels.
