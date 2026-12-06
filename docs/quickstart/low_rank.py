# %% [markdown]
# ---
# title: Low-rank
# jupyter: python3
# ---
#
# A few large eigenvalues of a GGN block often carry most of its trace.
# `hk.low_rank` keeps the top `k` eigenpairs of EKFAC's blocks or of the dense blocks, across all the layers we give it.
# It works on a result, without another pass over the data.
# We start from EKFAC, on every layer of an MLP:

# %%
import torch
from torch import nn

import hessiankit as hk

torch.manual_seed(0)
model = (
    nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 3)).double().eval()
)
batches = [
    (torch.randn(32, 6, dtype=torch.float64), torch.randint(0, 3, (32,)))
    for _ in range(4)
]
likelihood = hk.Categorical()

ekfac = hk.ekfac(model, batches, likelihood)
low = hk.low_rank(ekfac.ekfac, 20)

for name, layer in low.items():
    print(name, tuple(layer.vectors.shape), layer.values[:3])

# %% [markdown]
# The 20 pairs are shared between the layers: the largest eigenvalues of both layers, pooled, so a layer with smaller eigenvalues gets fewer pairs.
# Each `LayerLowRank` holds orthonormal `vectors`, `[P, k_l]` in the order of the gradient matrix `[D_out, D_in + 1]`, and their `values`, sums over the data like the blocks, never divided by `total_weight`.
#
# From the dense blocks it works the same way.
# How much of the trace do the top 20 keep?

# %%
dense = hk.dense(model, batches, likelihood)
top = hk.low_rank(dense.dense, 20)

p = sum(len(block.matrix) for block in dense.dense.values())
kept = sum(layer.values.sum() for layer in top.values())
trace = sum(block.matrix.trace() for block in dense.dense.values())
print(f"{kept / trace:.1%} of the trace with 20 of {p} eigenvalues")

# %% [markdown]
# With every pair, nothing is left out, and $U \operatorname{diag}(\lambda) U^\top$ gives back the dense block:

# %%
everything = hk.low_rank(dense.dense, p)

for name, layer in everything.items():
    rebuilt = layer.vectors @ torch.diag(layer.values) @ layer.vectors.T
    print(name, torch.allclose(rebuilt, dense.dense[name].matrix))

# %% [markdown]
# Signed blocks, from a loss that isn't convex ([Any loss](any_loss.py)), are ranked by $|\lambda|$, and their values keep their signs.
# [From factors to predictions](predictions.py#dense-blocks-and-low-rank) takes a low-rank posterior through to the predictive.
#
# ::: {.callout-note collapse="true" title="The math"}
# Write the block of layer $\ell$, summed over the data, as $B_\ell = \sum_i \lambda_i u_i u_i^\top$.
# From the dense block, the $\lambda_i$ and $u_i$ come from `torch.linalg.eigh`.
# From EKFAC, the block is EKFAC's $Q \operatorname{diag}(\lambda^*) Q^\top$ with $Q = Q_G \otimes Q_A$, so the eigenvalues are the entries of `scale` and the eigenvector of entry $(i, j)$ is $q^G_i \otimes q^A_j$.
# `hk.low_rank` keeps the $k$ largest $|\lambda_i|$ of all layers together, $B_\ell \approx U_\ell \operatorname{diag}(\lambda_\ell) U_\ell^\top$.
# With $N$ data points, total weight $W$ and a prior $\mathcal{N}(0, \tau^{-1} I)$, the posterior precision of the layer is $U \operatorname{diag}(N \lambda / W) U^\top + \tau I$.
# Its inverse needs no $P \times P$ solve:
#
# $$
# \Big(U \operatorname{diag}(\mu) U^\top + \tau I\Big)^{-1} = \frac{1}{\tau} \Big(I - U \operatorname{diag}\Big(\frac{\mu}{\mu + \tau}\Big) U^\top\Big), \qquad \mu = N \lambda / W .
# $$
# :::
