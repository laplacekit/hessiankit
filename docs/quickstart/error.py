# %% [markdown]
# ---
# title: Approximation error
# jupyter: python3
# ---
#
# Every factorization replaces the GGN $G$ of the whole network by an approximation $\hat G$, and the pages before measured how far each is from $G$ on one layer.
# Here we measure them all on the whole network, with the relative error in the Frobenius norm,
#
# $$
# \frac{\lVert G - \hat G \rVert_F}{\lVert G \rVert_F} , \qquad
# \lVert M \rVert_F^2 = \sum_{ij} M_{ij}^2 .
# $$
#
# $\hat G$ is block diagonal: a block per layer, zero between the layers.
# So we also measure it on the layer blocks alone, $\lVert G_{\ell\ell} - \hat G_{\ell\ell} \rVert_F / \lVert G_{\ell\ell} \rVert_F$, which leaves out the blocks between the layers that every factorization drops.
#
# We take the small classifier the factorization pages share, 4 inputs, 8 hidden units and 3 classes, trained on 64 points, and build its exact GGN with `torch.func`, as on the [Dense blocks](dense.py#between-the-layers) page:

# %%
import torch
from torch import nn
from torch.func import functional_call, jacrev, vmap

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

params = {name: p.detach() for name, p in mlp.named_parameters()}


def f(p, xi):
    return functional_call(mlp, p, (xi[None],))[0]


jac = vmap(jacrev(f), (None, 0))(params, inputs)
per_layer = [
    torch.cat([jac[f"{i}.weight"], jac[f"{i}.bias"][..., None]], -1)
    for i in ["0", "2"]
]  # [N, C, D_out, D_in + 1] each, in the order of the gradient matrix
J = torch.cat([j.flatten(2) for j in per_layer], 2)  # [N, C, 67]
probs = mlp(inputs).softmax(-1).detach()
H = torch.diag_embed(probs) - probs[:, :, None] * probs[:, None, :]
exact = torch.einsum("ncp,ncd,ndq->pq", J, H, J)  # [67, 67]

layers = {"0": slice(0, 40), "2": slice(40, 67)}


def errors(approx):
    """The relative error on each layer block, on both blocks, and on the whole GGN."""

    def rel(a, b):
        return (torch.linalg.norm(a - b) / torch.linalg.norm(b)).item()

    within = torch.block_diag(*(exact[i, i] for i in layers.values()))
    out = {name: rel(approx[i, i], exact[i, i]) for name, i in layers.items()}

    return out | {"blocks": rel(approx, within), "whole": rel(approx, exact)}


def table(approximations):
    print(
        f"{'':18s} {'layer 0':>8s} {'layer 2':>8s} {'blocks':>8s} {'whole':>8s}"
    )

    for name, approx in approximations.items():
        e = errors(approx)
        print(
            f"{name:18s} {e['0']:8.3f} {e['2']:8.3f} {e['blocks']:8.3f} {e['whole']:8.3f}"
        )


# %% [markdown]
# Each factorization becomes a full $67 \times 67$ matrix, its layer blocks on the diagonal.
# All are sums over the data, like the exact GGN:


# %%
def full(blocks):
    """One [P, P] matrix from one block per layer, zero between the layers."""

    return torch.block_diag(*blocks)


def wb(d):
    return torch.cat([d.weight, d.bias[:, None]], 1).flatten()


diag = hk.diagonal(mlp, data, likelihood).diagonal
both = hk.ekfac(mlp, data, likelihood)  # KFAC and EKFAC
dense = hk.dense(mlp, data, likelihood).dense


def ekfac_block(e):
    q = torch.kron(e.qg, e.qa)
    return q @ torch.diag(e.scale.flatten()) @ q.T


def low_rank_blocks(k):
    low = hk.low_rank(dense, k)
    return [
        v.vectors @ torch.diag(v.values) @ v.vectors.T for v in low.values()
    ]


factorizations = {
    "diagonal": full([torch.diag(wb(d)) for d in diag.values()]),
    "KFAC": full(
        [torch.kron(k.g, k.a) / k.total_weight for k in both.kron.values()]
    ),
    "EKFAC": full([ekfac_block(e) for e in both.ekfac.values()]),
    "low-rank, k = 5": full(low_rank_blocks(5)),
    "low-rank, k = 10": full(low_rank_blocks(10)),
    "low-rank, k = 20": full(low_rank_blocks(20)),
    "dense blocks": full([b.matrix for b in dense.values()]),
}

table(factorizations)

# %% [markdown]
# The dense blocks are exact within the layers, so their whole-network error, 0.40, is what dropping the blocks between the layers costs.
# No factorization gets below it.
# Within the layers, EKFAC (0.75) is closer than KFAC (0.84), and the diagonal (0.92) misses the most: most of the blocks' norm is off their diagonals.
# Low-rank comes from the dense blocks.
# With $k = 5$, all five pairs go to the first layer, whose eigenvalues are larger, so the last layer's block is zero and its error is 1.
# With $k = 20$ of 67, it is within 0.01 of the dense blocks.
#
# ## Hessian types
#
# The Monte Carlo Fisher and the empirical Fisher stand in for the GGN itself.
# We take their dense blocks, so their error within the layers comes from the Hessian type alone, and compare them with the same exact GGN:

# %%
hessian_types = {}

for samples in (1, 16, 256):
    gen = torch.Generator().manual_seed(0)
    mc = hk.dense(
        mlp, data, likelihood, fisher="mc", mc_samples=samples, generator=gen
    )
    hessian_types[f"MC Fisher, S = {samples}"] = full(
        [b.matrix for b in mc.dense.values()]
    )

empirical = hk.dense(mlp, data, likelihood, fisher="empirical")
hessian_types["empirical Fisher"] = full(
    [b.matrix for b in empirical.dense.values()]
)

table(hessian_types)

p_label = probs[torch.arange(len(labels)), labels]
print(f"mean probability of the training label {p_label.mean():.3f}")

# %%
#| code-fold: true
#| code-summary: "The plotting code"
#| fig-cap: "The relative error of each approximation against the exact GGN, on the layer blocks alone and on the whole network. The whole-network error also counts the blocks between the layers, which every approximation here drops."
import matplotlib.pyplot as plt

grey = "#888888"  # reads on the light and on the dark theme
plt.rcParams.update({
    "figure.facecolor": "none",
    "axes.facecolor": "none",
    "text.color": grey,
    "axes.edgecolor": grey,
    "axes.labelcolor": grey,
    "xtick.color": grey,
    "ytick.color": grey,
})  # fmt: skip
teal, orange = "#0D9488", "#C2410C"

fig, axes = plt.subplots(
    1, 2, figsize=(7, 2.5), width_ratios=[7, 4], sharex=True
)

groups = {"factorizations": factorizations, "Hessian types": hessian_types}

for ax, (title, group) in zip(axes, groups.items(), strict=True):
    names = list(group)[::-1]
    rows = range(len(names))
    found = [errors(group[name]) for name in names]
    whole = [e["whole"] for e in found]
    blocks = [e["blocks"] for e in found]

    ax.hlines(rows, blocks, whole, color=grey, lw=1, alpha=0.5)
    ax.plot(blocks, rows, "o", color=teal, markersize=6, label="layer blocks")
    ax.plot(
        whole, rows, "o", mfc="none", mec=orange, mew=1.5, markersize=6,
        label="whole network",
    )  # fmt: skip
    ax.set_yticks(rows, names, fontsize=8)
    ax.set_xlabel("relative error", fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlim(-0.03, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_title(title, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

axes[0].legend(loc="lower right", fontsize=8, frameon=False, handletextpad=0.2)
fig.tight_layout()
plt.show()

# %% [markdown]
# The model gives the training label a probability of 0.99 on average, so a sampled label is nearly always the training label.
# With one sample, every draw here was, and the MC Fisher is the empirical Fisher.
# Both are far from the GGN, 0.92 on the layer blocks: the gradients at the training labels are small, and most of the GGN comes from the other classes, which are rarely drawn but have large gradients.
# More samples reach them, and with 256 the error on the layer blocks is 0.26.
