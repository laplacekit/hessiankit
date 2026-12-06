# %% [markdown]
# ---
# title: Empirical Fisher
# jupyter: python3
# ---
#
# `kind="empirical"` uses the targets and gives the empirical Fisher, one factor per example.
# We take the 3-class example of the [GGN](factors.py) page again:

# %%
import torch
from torch import nn

import hessiankit as hk

torch.manual_seed(0)
f = torch.randn(4, 3, dtype=torch.float64)  # logits [N, C]
y = torch.tensor([0, 2, 1, 1])

emp = hk.categorical(f, kind="empirical", targets=y)
print(emp.num)

# %% [markdown]
# The one factor of an example is the gradient of its loss with respect to the logits, at its own label.
# So `dense()` is the outer product of that gradient, which we check with `torch.func.grad`:


# %%
def nll(fi, yi):
    return torch.nn.functional.cross_entropy(fi, yi, reduction="sum")


grad = torch.func.vmap(torch.func.grad(nll))(f, y)  # [N, C]
print(torch.allclose(emp.dense(), grad[:, :, None] * grad[:, None, :]))

# %% [markdown]
# Its labels come from the data, while the [Monte Carlo Fisher](fisher.py) draws them from the model, so it doesn't estimate the GGN.
# Here it is far from the Hessian:

# %%
H = torch.func.vmap(torch.func.hessian(nll))(f, y)  # [N, C, C]
print(torch.linalg.norm(emp.dense() - H) / torch.linalg.norm(H))

# %% [markdown]
# ::: {.callout-note collapse="true" title="The math"}
# The empirical Fisher replaces the output Hessian $H_n$ by $g_n g_n^\top$, with $g_n = \nabla_f L(f_n, y_n)$ the gradient of the loss at the observed label $y_n$.
# Through the model, $J_n^\top g_n$ is the gradient of the loss in the parameters, so the empirical Fisher is
#
# $$
# \sum_n \nabla_\theta L_n \, \nabla_\theta L_n^\top .
# $$
#
# The Monte Carlo Fisher draws $\tilde y \sim p(y \mid f_n)$ instead, and only that has the expectation $H_n$ ([Kunstner et al., 2019](https://arxiv.org/abs/1905.12558)).
# :::
#
# ## The empirical Fisher with the one-call functions
#
# The one-call functions (`hk.kfac`, `hk.diagonal` and the others) never pick the empirical Fisher on their own, so we ask for it with `fisher="empirical"`.
# Its factors need the targets, which they take from each batch:

# %%
model = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 3)).eval()
batches = [(torch.randn(32, 6), torch.randint(0, 3, (32,))) for _ in range(4)]

result = hk.kfac(model, batches, hk.Categorical(), fisher="empirical")
print(result.fisher, result.kron["2"].total_weight)

# %% [markdown]
# It takes one backward pass per batch, whatever the size of the output.
# Its factors carry no negative signs, so for a loss that isn't convex, `hk.FromLoss` with `fisher="empirical"` gives factors that `hk.kfac` accepts ([Any loss](any_loss.py)).
