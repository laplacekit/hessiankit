# %% [markdown]
# ---
# title: Low-rank
# jupyter: python3
# ---
#
# A few large eigenvalues of a GGN block often carry most of its trace.
# With the eigenvalues $\lambda_i$ of a block $B$ ranked by $|\lambda_i|$, and $u_i$ their eigenvectors, a low-rank approximation keeps the top $k$:
#
# $$
# B = \sum_i \lambda_i u_i u_i^\top \approx \sum_{i \le k} \lambda_i u_i u_i^\top = U_k \operatorname{diag}(\lambda_1, \ldots, \lambda_k)\, U_k^\top .
# $$
#
# `hk.low_rank` keeps the top `k` eigenpairs of EKFAC's blocks or of the dense blocks, across all the layers we give it.
# It works on a result we already have, without another pass over the data.
# We start from EKFAC, on both layers of the small classifier the factorization pages share (4 inputs, 8 hidden units, 3 classes, trained on 64 points):

# %%
import torch
from torch import nn

import hessiankit as hk

torch.manual_seed(0)
inputs = torch.randn(64, 4, dtype=torch.float64)
labels = inputs[:, :3].argmax(1)  # the largest of the first three inputs
mlp = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 3)).double()

opt = torch.optim.Adam(mlp.parameters(), lr=0.05)
for _ in range(100):
    opt.zero_grad()
    nn.functional.cross_entropy(mlp(inputs), labels).backward()
    opt.step()

mlp.eval()
data = [(inputs, labels)]
likelihood = hk.Categorical()

ekfac = hk.ekfac(mlp, data, likelihood)
low = hk.low_rank(ekfac.ekfac, 20)

for name, layer in low.items():
    print(name, tuple(layer.vectors.shape), layer.values[:3])

# %% [markdown]
# The 20 pairs are the 20 largest eigenvalues of both layers taken together, so a layer with smaller eigenvalues gets fewer pairs.
# Each `LayerLowRank` holds orthonormal `vectors`, `[P, k_l]` in the order of the gradient matrix `[D_out, D_in + 1]`, and their `values`, sums over the data like the blocks, not divided by `total_weight`.
#
# From the dense blocks it works the same way.
# How much of the trace do the top 20 keep?

# %%
dense = hk.dense(mlp, data, likelihood)
top = hk.low_rank(dense.dense, 20)

p = sum(len(block.matrix) for block in dense.dense.values())
kept = sum(layer.values.sum() for layer in top.values())
trace = sum(block.matrix.trace() for block in dense.dense.values())
print(f"{kept / trace:.1%} of the trace with 20 of {p} eigenvalues")

# %% [markdown]
# With all pairs kept, $U \operatorname{diag}(\lambda) U^\top$ gives back the dense block:

# %%
everything = hk.low_rank(dense.dense, p)

for name, layer in everything.items():
    rebuilt = layer.vectors @ torch.diag(layer.values) @ layer.vectors.T
    print(name, torch.allclose(rebuilt, dense.dense[name].matrix))

# %% [markdown]
# ## How many to keep
#
# On the last layer alone, the error falls fast with $k$:

# %%
exact = dense.dense["2"].matrix  # [27, 27]
values = torch.linalg.eigvalsh(exact).flip(0)


def rank_k(k):
    layer = hk.low_rank({"2": dense.dense["2"]}, k)["2"]
    return layer.vectors @ torch.diag(layer.values) @ layer.vectors.T


def error(approx):
    return (torch.linalg.norm(approx - exact) / torch.linalg.norm(exact)).item()


errors = [error(rank_k(k)) for k in range(1, 28)]
print(
    f"k = 4: {errors[3]:.2f}, k = 8: {errors[7]:.3f}, k = 18: {errors[17]:.0e}"
)

# %%
#| code-fold: true
#| code-summary: "The plotting code"
#| fig-cap: "The 18 nonzero eigenvalues of the last layer's block fall by five orders of magnitude (the other 9 are zero and not drawn), so the error is below 0.1 from $k = 4$ and zero at $k = 18$."
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

grey = "#888888"  # reads on the light and on the dark theme
plt.rcParams.update({
    "figure.facecolor": "none",
    "text.color": grey,
    "axes.edgecolor": grey,
    "axes.labelcolor": grey,
    "xtick.color": grey,
    "ytick.color": grey,
})  # fmt: skip
signed = LinearSegmentedColormap.from_list(
    "signed", ["#C2410C", "#F3F4F6", "#0F766E"]
)


def heatmaps(panels):
    """Matrices side by side, on one colour scale centred at 0."""

    vmax = max(m.abs().max().item() for m in panels.values())
    widths = [1] * len(panels) + [0.05]
    fig, axes = plt.subplots(
        1, len(panels) + 1, figsize=(7, 2.5), width_ratios=widths
    )

    for ax, (title, m) in zip(axes, panels.items(), strict=False):
        image = ax.imshow(m, cmap=signed, vmin=-vmax, vmax=vmax)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.colorbar(image, cax=axes[-1])
    fig.tight_layout()
    plt.show()


teal = "#0D9488"
fig, (left, right) = plt.subplots(1, 2, figsize=(7, 2.5))

left.semilogy(range(1, 19), values[:18], "o", color=teal, markersize=4)
left.set(xlabel="$i$", title="eigenvalues $\\lambda_i$", xlim=(0, 28))
right.plot(range(1, 28), errors, "o-", color=teal, markersize=4, lw=1.5)
right.set(xlabel="$k$", title="relative error of the top $k$", xlim=(0, 28))

for ax in (left, right):
    ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
plt.show()

# %% [markdown]
# A softmax doesn't change when all three logits move together, so 9 of the 27 eigenvalues are zero and $k = 18$ gives the block back.
# Here is the block from its top 4 eigenpairs:

# %%
#| code-fold: true
#| code-summary: "The plotting code"
#| fig-cap: "The top 4 eigenpairs already give the pattern of the block; what is left is small and spread out."
approx = rank_k(4)
heatmaps({
    "exact GGN block": exact,
    f"top 4 (error {error(approx):.2f})": approx,
    "top 4 − exact": approx - exact,
})  # fmt: skip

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
