# %% [markdown]
# ---
# title: Reward models
# jupyter: python3
# ---
#
# A reward model gives one number per answer and learns from pairs: two answers and which one a person preferred.
# A Laplace approximation gives each reward an error bar, and **hessiankit** gives it the Hessian approximation.
# On pairs, KFAC's reduce form gives a zero $G$, so `hk.kfac` picks the expand form by itself.

# %%
import warnings

import torch
from torch import nn

import hessiankit as hk

torch.manual_seed(0)
scorer = nn.Sequential(nn.Linear(6, 32), nn.Tanh(), nn.Linear(32, 1)).eval()


def difference(m, x):
    """r(a) - r(b) for pairs x [N, 2, 6]: both answers in one call."""

    r = m(x)  # [N, 2, 1]
    return r[:, 0] - r[:, 1]


batches = [
    (torch.randn(32, 2, 6), torch.randint(0, 2, (32, 1)).float())
    for _ in range(4)
]
# Bradley-Terry: p(a preferred) = sigmoid(r(a) - r(b))
likelihood = hk.Bernoulli()

print(hk.plan(scorer, batches[0], likelihood, forward=difference))

# %% [markdown]
# The two answers of a pair are two positions of each layer ($T = 2$), and the output, the difference of their rewards, has one position.
# With one output position, `hk.kfac` picks KFAC's form per layer from the coherence `r`, which measures how much the gradients at the two answers add up: 2 if they were the same, 0 if they cancel.
# Here they cancel, so `r` is about 0 and KFAC takes expand, which treats the two answers as separate examples:

# %%
result = hk.kfac(scorer, batches, likelihood, forward=difference)

print(result.kron["2"].g)

# %% [markdown]
# The reduce form, `form="reduce"`, sums each layer's output gradients over its positions first.
# Here that sum cancels: the two answers enter the output with opposite signs, so the head's gradients at them are equal and opposite, and its $G$ is zero.
# Given `form="reduce"`, `hk.kfac` warns for each layer whose `r` is below 0.1, here only the head:

# %%
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    reduce = hk.kfac(
        scorer, batches, likelihood, forward=difference, form="reduce"
    )

print(reduce.kron["2"].g)
print(caught[-1].message)

# %% [markdown]
# A zero $G$ would leave the head's posterior at the prior, as if the data carried no information about it.
# The output's shape alone can't show this, so `hk.kfac` computes `r` on the first batch.
#
# `hk.diagonal` is exact and has no form to choose, so we use it as a check.
# The head's bias adds the same number to both rewards, so it cancels in the difference, and the likelihood doesn't depend on it: its diagonal is zero, while its weights' is not.

# %%
diag = hk.diagonal(scorer, batches, likelihood, forward=difference)

print(diag.diagonal["2"].bias, diag.diagonal["2"].weight.abs().max())

# %% [markdown]
# ::: {.callout-note collapse="true" title="The math"}
# For the head with weight $w$, the output of pair $n$ is $w^\top (h_{n,a} - h_{n,b})$, with $h$ the features of each answer; the bias cancels.
# Its exact GGN block is $\sum_n \lambda_n (h_{n,a} - h_{n,b})(h_{n,a} - h_{n,b})^\top$, with $\lambda_n = p_n (1 - p_n)$.
# The reduce form multiplies the mean of the inputs, $(h_{n,a} + h_{n,b}) / 2$, with the sum of the output gradients, $g_n - g_n = 0$.
# The expand form uses $\frac12 (h_{n,a} h_{n,a}^\top + h_{n,b} h_{n,b}^\top)$ and $2 g_n g_n^\top$. That isn't exact either, since it drops the cross terms $-(h_{n,a} h_{n,b}^\top + h_{n,b} h_{n,a}^\top)$, but it is positive semidefinite and doesn't vanish.
# :::
#
# ## When to override
#
# - Leave `form` alone: `hk.kfac` picks expand here. `form="reduce"` gives the head a zero $G$ and warns. For the diagonal without KFAC's approximation, use `hk.diagonal`, which is exact.
# - Score both answers in one call, as positions `[N, 2, ...]`. A `forward` that calls the model once per answer runs every layer twice, and `hk.kfac` then leaves every layer out, since each ran twice (`ran 2 times` in `plan`).
