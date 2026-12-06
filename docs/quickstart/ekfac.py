# %% [markdown]
# ---
# title: EKFAC
# jupyter: python3
# ---
#
# KFAC's eigenvalues are products $\lambda^G_i \lambda^A_j$, which is all a Kronecker product can give.
# EKFAC ([George et al., 2018](https://arxiv.org/abs/1806.03884)) keeps KFAC's eigenbases and replaces those products by the diagonal of the GGN in that basis.
# That takes a second pass over the data, and `hk.ekfac` runs both, here on the token model of the [KFAC](kfac.py) page:

# %%
import torch
from torch import nn

import hessiankit as hk

torch.manual_seed(0)
model = (
    nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 5)).double().eval()
)
batches = [
    (torch.randn(32, 12, 8, dtype=torch.float64), torch.randint(0, 5, (32, 12)))
    for _ in range(4)
]

both = hk.ekfac(model, batches, hk.Categorical())

e, k = both.ekfac["2"], both.kron["2"]
print(e.qa.shape, e.qg.shape, e.scale.shape)

# %% [markdown]
# `both.kron` is the first pass, what `hk.kfac` gives (with 32 samples when it goes Monte Carlo), and `both.ekfac` the second: the eigenbases `qa` and `qg`, and `scale`, the GGN's diagonal in them, laid out like `[W, b]` and summed over the batches like everything else.
# A change of basis keeps the trace, so the scale sums to the trace of the GGN block, which the diagonal gives us.
# KFAC's eigenvalues don't:

# %%
exact = hk.diagonal(model, batches, hk.Categorical()).diagonal["2"].flat().sum()
print(f"exact {exact:.2f}, EKFAC {e.scale.sum():.2f}")
print(f"KFAC {k.g.trace() * k.a.trace() / k.total_weight:.2f}")

# %% [markdown]
# The second pass needs the same output Hessian as the first: the same Fisher, and with Monte Carlo the same samples and draws.
# `hk.ekfac` uses the same in both passes, with 32 samples per example when it goes Monte Carlo (`hk.MC_SAMPLES["ekfac"]`), and `batches` must be something we can go through twice, a list or a `DataLoader`.
#
# ## An EKFAC Laplace posterior
#
# The posterior is KFAC's ([A Kronecker Laplace posterior](kfac.py#a-kronecker-laplace-posterior)) with `scale` in place of the products of the eigenvalues:

# %%
tau = 1.0
n_data = e.total_weight

precision = n_data * e.scale / e.total_weight + tau  # [D_out, D_in + 1]
variance = (e.qg**2) @ precision.reciprocal() @ (e.qa**2).T

q = torch.kron(e.qg, e.qa)
dense = q @ torch.diag(precision.flatten()) @ q.T
print(torch.allclose(variance.flatten(), torch.linalg.inv(dense).diagonal()))

# %% [markdown]
# For a grouped convolution, the bases and the scale are stacked per group, as KFAC's factors are, and the same code runs with `.mT` for `.T`.
# [From factors to predictions](predictions.py#ekfac) takes the EKFAC posterior through to the predictive, and [Low-rank](low_rank.py) keeps only its largest eigenvalues.
#
# ::: {.callout-note collapse="true" title="The math"}
# Let $Q = Q_G \otimes Q_A$, with $Q_G$ and $Q_A$ the eigenvectors of KFAC's $G$ and $A$, and $B$ the GGN block of the layer, summed over the data.
# With $g_{n,e} = \sum_t d_{n,t,e}\, x_{n,t}^\top$ the gradient matrix of example $n$ along output factor $e$,
#
# $$
# \lambda^* = \operatorname{diag}(Q^\top B Q) = \sum_n w_n \sum_e \big(Q_G^\top g_{n,e} Q_A\big)^{\odot 2} ,
# $$
#
# squared entry by entry.
# EKFAC approximates $B / W$ by $Q \operatorname{diag}(\lambda^* / W)\, Q^\top$.
# Of all matrices diagonal in $Q$, it is the closest to $B / W$ in Frobenius norm, and KFAC's $(G/W) \otimes (A/W) = Q (\Lambda_G \otimes \Lambda_A) Q^\top / W^2$ is one of them.
# Its trace is $\operatorname{tr}(B) / W$, since $Q$ is orthogonal.
# The posterior precision is $Q \operatorname{diag}(N \lambda^* / W + \tau)\, Q^\top$, so its variances and samples are KFAC's with $N \lambda^*_{ij} / W$ for $N \lambda^G_i \lambda^A_j$.
# :::
