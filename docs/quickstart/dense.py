# %% [markdown]
# ---
# title: Dense blocks
# jupyter: python3
# ---
#
# The diagonal, KFAC and EKFAC approximate the GGN block of each layer.
# For a small layer we can keep the block itself, and `hk.dense` gives it.
# What is left is the approximation every factorization makes: the GGN of the whole network, over all its parameters, is replaced by its blocks per layer, with the blocks between layers set to zero,
#
# $$
# \sum_n J_n^\top H_n J_n \approx \operatorname{blockdiag}(B_1, \ldots, B_L) ,
# $$
#
# with $B_\ell$ the GGN block of layer $\ell$, summed over the data.
# Here for the last layer of the small classifier the factorization pages share (4 inputs, 8 hidden units, 3 classes, trained on 64 points):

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

result = hk.dense(mlp, data, likelihood, layers=["2"])

block = result.dense["2"]
print(block.matrix.shape, block.total_weight)

# %% [markdown]
# The layer has $3 \times (8 + 1) = 27$ parameters, so the block is `[27, 27]`, a sum over the batches with the total weight of the examples, like every other result.
# Its parameters come in the order of the gradient matrix `[D_out, D_in + 1]`, row by row: the weights of an output unit, then its bias.
# That is the order of KFAC's `[W, b]`, so we can compare the two entry by entry, as the [KFAC](kfac.py#how-close-it-is) page does.
# The diagonal of the block is what `hk.diagonal` gives:

# %%
diag = hk.diagonal(mlp, data, likelihood, layers=["2"]).diagonal["2"]
wb = torch.cat([diag.weight, diag.bias[:, None]], 1)  # [D_out, D_in + 1]
print(torch.allclose(block.matrix.diagonal(), wb.flatten()))

# %% [markdown]
# ## Between the layers
#
# The network is small enough for the GGN over all its $40 + 27 = 67$ parameters, which we build with `torch.func`, $\sum_n J_n^\top H_n J_n$ with $H_n$ the softmax Hessian.
# We put each layer's parameters in the order of its gradient matrix, so the diagonal blocks are the ones `hk.dense` gives for both layers:

# %%
from torch.func import functional_call, jacrev, vmap

params = {name: p.detach() for name, p in mlp.named_parameters()}


def f(p, xi):
    return functional_call(mlp, p, (xi[None],))[0]


jac = vmap(jacrev(f), (None, 0))(params, inputs)
per_layer = [
    torch.cat([jac[f"{i}.weight"], jac[f"{i}.bias"][..., None]], -1)
    for i in ["0", "2"]
]  # [N, C, D_out, D_in + 1] each
J = torch.cat([j.flatten(2) for j in per_layer], 2)  # [N, C, 67]
probs = mlp(inputs).softmax(-1).detach()
H = torch.diag_embed(probs) - probs[:, :, None] * probs[:, None, :]
exact = torch.einsum("ncp,ncd,ndq->pq", J, H, J)

blocks = hk.dense(mlp, data, likelihood).dense
approx = torch.block_diag(*(b.matrix for b in blocks.values()))
for i in (slice(0, 40), slice(40, 67)):  # the blocks of layers 0 and 2
    print(torch.allclose(approx[i, i], exact[i, i]))

error = torch.linalg.norm(approx - exact) / torch.linalg.norm(exact)
print(f"relative error {error:.2f}")

# %%
#| code-fold: true
#| code-summary: "The plotting code"
#| fig-cap: "Each layer's block is exact; what the blocks miss is the GGN between the two layers, the off-diagonal blocks on the right."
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


heatmaps({
    "exact GGN": exact,
    f"dense blocks (error {error:.2f})": approx,
    "blocks − exact": approx - exact,
})  # fmt: skip

# %% [markdown]
# With a prior $\mathcal{N}(0, \tau^{-1} I)$, the posterior precision of the layer is the block divided by its total weight, times the number of data points, plus $\tau$.
# We invert it directly:

# %%
tau = 1.0
n_data = block.total_weight
eye = torch.eye(len(block.matrix), dtype=torch.float64)

precision = n_data * block.matrix / block.total_weight + tau * eye
variance = torch.linalg.inv(precision).diagonal().reshape(wb.shape)
print(variance.shape)

# %% [markdown]
# ::: {.callout-note collapse="true" title="The math"}
# For a layer with input $x_{n,t}$ (a 1 appended for the bias) and output gradient $d_{n,t,e}$ at position $t$ of example $n$ along output factor $e$, with sign $s_{n,e}$, the gradient matrix is $g_{n,e} = \sum_t d_{n,t,e}\, x_{n,t}^\top$, and the block is
#
# $$
# B = \sum_n w_n \sum_e s_{n,e} \operatorname{vec}(g_{n,e}) \operatorname{vec}(g_{n,e})^\top = \sum_n w_n J_n^\top H_n J_n ,
# $$
#
# the GGN block of the weighted loss, summed over the data, with $\operatorname{vec}$ row by row.
# With $N$ data points and total weight $W$, the posterior precision is $N B / W + \tau I$.
# :::
#
# ## Memory
#
# A layer with $P$ parameters has a block of $P^2$ entries, which grows fast.
# `hk.plan` with `method="dense"` prints each layer's parameter count and the memory of the blocks before we compute any:

# %%
print(hk.plan(mlp, data[0], likelihood, method="dense"))

# %% [markdown]
# Before it reads any data, `hk.dense` raises an error when the blocks have more than `hk.DENSE_MAX_ENTRIES` entries in all, $2^{27}$ (1 GiB in float64).
# With 4000 hidden units, the first layer alone has 20,000 parameters, and its block 400 million entries:

# %%
wide = nn.Sequential(nn.Linear(4, 4000), nn.Tanh(), nn.Linear(4000, 3))

try:
    hk.dense(wide, data, likelihood)
except hk.ConfigurationError as error:
    print(error)

# %% [markdown]
# `layers=` picks the layers we can afford, the last one say, and the [Low-rank](low_rank.py) page keeps only the largest eigenvalues of each block.
# Like the diagonal, `hk.dense` takes the signed factors of a loss that isn't convex ([Any loss](any_loss.py)), and gives an indefinite block.
# For a grouped convolution, the block keeps the entries between the groups, which KFAC sets to zero.
