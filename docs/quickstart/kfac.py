# %% [markdown]
# ---
# title: KFAC
# jupyter: python3
# ---
#
# KFAC approximates the GGN block $B$ of each layer, summed over the data, by a Kronecker product of two small matrices: $A$ from the layer's inputs and $G$ from the gradients at its output.
# With one position per example, input $x_n$ (a 1 appended for the bias) and output gradient $d_{n,e}$ along output factor $e$ ([GGN](factors.py)),
#
# $$
# \frac{B}{W} \approx \frac{G}{W} \otimes \frac{A}{W} , \qquad
# A = \sum_n x_n x_n^\top , \qquad
# G = \sum_n \sum_e d_{n,e}\, d_{n,e}^\top ,
# $$
#
# with $W$ the number of examples.
# `hk.kfac` gives them, here for a token model that maps `[N, T, D]` to logits `[N, T, C]`:

# %%
import torch
from torch import nn

import hessiankit as hk

torch.manual_seed(0)
model = (
    nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 5)).double().eval()
)
x = torch.randn(64, 12, 8, dtype=torch.float64)  # [N, T, D]
y = torch.randint(0, 5, (64, 12))  # [N, T]

kron = hk.kfac(model, [(x, y)], hk.Categorical()).kron["2"]
print(kron.a.shape, kron.g.shape, kron.total_weight)

# %% [markdown]
# ## How close it is
#
# We compare KFAC with the exact GGN block of the last layer of the small classifier the factorization pages share, 4 inputs, 8 hidden units and 3 classes, trained on 64 points.
# The layer has $3 \times (8 + 1) = 27$ parameters, and `hk.dense` gives its whole block ([Dense blocks](dense.py)).

# %%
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

exact = hk.dense(mlp, data, hk.Categorical(), layers=["2"]).dense["2"].matrix
k = hk.kfac(mlp, data, hk.Categorical(), layers=["2"]).kron["2"]
approx = torch.kron(k.g, k.a) / k.total_weight  # [27, 27]

error = torch.linalg.norm(approx - exact) / torch.linalg.norm(exact)
print(f"relative error {error:.2f}")

# %%
#| code-fold: true
#| code-summary: "The plotting code"
#| fig-cap: "KFAC repeats the layer's $A$ in every tile, positive on the diagonal tiles and negative off them, as in the exact block; within the tiles, the patterns differ."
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
    "exact GGN block": exact,
    f"KFAC (error {error:.2f})": approx,
    "KFAC − exact": approx - exact,
})  # fmt: skip

# %% [markdown]
# The parameters are in the order of the gradient matrix `[D_out, D_in + 1]`, row by row, so KFAC's block is a $3 \times 3$ grid of $9 \times 9$ tiles, each the layer's $A$ times one entry of $G$.
#
# ## Calling `compute`
#
# Underneath, `hk.kfac` runs `hk.compute` on each batch, after choosing the layers, exact or Monte Carlo factors, and the form (expand or reduce, below) on the first batch ([Calling `hk.compute`](by_hand.py) starts there).
# Here we call `compute` ourselves and ask for KFAC with `kfac=`:


# %%
def factors(f):
    return hk.categorical(f, kind="exact", grouping="columns")


result = hk.compute(model, None, x, factors, layers=["0", "2"], kfac="expand")

kron = result.kron["2"]
print(kron.a.shape, kron.g.shape, kron.total_weight)

# %% [markdown]
# Each layer gets a `LayerKron`.
# `a` is `[D_in + 1, D_in + 1]`: the bias is folded in as an input that is always 1, in the last row and column.
# `g` is `[D_out, D_out]`.
# Like the diagonal, both are sums over the batch, and `total_weight` is the number of examples that went in.
# Divided by `total_weight`, they are the two Kronecker factors of the per-example average GGN block.
#
# `grouping="columns"` puts one class of every token in one output factor, so there are 5 output factors, one per class, instead of 60.
# That is what Curvlinops does for KFAC, and with it the factors here equal Curvlinops 3.0.1's.
# The [conventions](../conventions.qmd) page has the formulas and the exact correspondence.
#
# ## Expand or reduce
#
# With several positions per example (tokens, pixels), there are two ways to form `a` and `g`.
# *Expand* treats every position as an example of its own.
# *Reduce* first sums the output gradients over the positions and averages the inputs over them, then forms one outer product per example.

# %%
reduced = hk.compute(model, None, x, factors, layers=["0", "2"], kfac="reduce")

for name in ["0", "2"]:
    e, r = result.kron[name], reduced.kron[name]
    g_ratio = (r.g.trace() / e.g.trace()).item()
    a_ratio = (r.a.trace() / e.a.trace()).item()
    print(f"layer {name}: G reduce/expand {g_ratio:.1f}, A {a_ratio:.2f}")

# %% [markdown]
# Reduce's `g` is about 12 times expand's, one for each token, since the gradients of the tokens add up before the outer product.
# Its `a` is smaller, since the average of the inputs is shorter than the inputs.
# With one position per example, the two are the same.
#
# ::: {.callout-note collapse="true" title="The math"}
# For a layer with input $x_{n,t}$ (a 1 appended for the bias) and output gradient $d_{n,t,e}$ at position $t$ of example $n$ along output factor $e$, expand gives
#
# $$
# A = \sum_n \frac{1}{T} \sum_t x_{n,t} x_{n,t}^\top , \qquad
# G = \sum_n \sum_t \sum_e d_{n,t,e}\, d_{n,t,e}^\top ,
# $$
#
# and reduce gives, with $\bar x_n = \frac{1}{T} \sum_t x_{n,t}$,
#
# $$
# A = \sum_n \bar x_n \bar x_n^\top , \qquad
# G = \sum_n \sum_e \Big(\sum_t d_{n,t,e}\Big) \Big(\sum_t d_{n,t,e}\Big)^\top .
# $$
#
# With $N$ examples, the GGN block of the loss summed over the batch is approximated by $N\, (G/N) \otimes (A/N)$.
# :::
#
# ## Over a dataset
#
# Results of several batches add with `+`.
# Here we use the empirical Fisher, whose factors need the labels of each batch:

# %%
batches = [
    (torch.randn(32, 12, 8, dtype=torch.float64), torch.randint(0, 5, (32, 12)))
    for _ in range(4)
]

total = hk.Result()
for xb, yb in batches:

    def empirical(f, yb=yb):
        return hk.categorical(f, kind="empirical", targets=yb)

    total = total + hk.compute(
        model, None, xb, empirical, layers=["0", "2"], kfac="expand"
    )

print(total.kron["2"].total_weight)

# %% [markdown]
# `compute` calls `empirical` before it returns, so it sees the current `yb` either way.
# The default argument `yb=yb` binds the current labels anyway, in case the function is kept and called later.
#
# ## A Kronecker Laplace posterior
#
# The posterior precision of a layer is the Kronecker product of the two averaged factors, times the number of data points, plus the prior precision.
# Eigendecomposing the two factors diagonalizes the precision, so we never form the full matrix (see the math below).
# We take the last layer, with the weight and bias side by side as one `[D_out, D_in + 1]` matrix:

# %%
tau = 1.0
kron = total.kron["2"]
n_data = kron.total_weight

lam_a, q_a = torch.linalg.eigh(kron.a / kron.total_weight)
lam_g, q_g = torch.linalg.eigh(kron.g / kron.total_weight)
precision = n_data * torch.outer(lam_g, lam_a) + tau  # [D_out, D_in + 1]

# Posterior variance of each entry of [W, b]: the diagonal of the inverse.
variance = (q_g**2) @ precision.reciprocal() @ (q_a**2).T
print(variance.shape)

# %% [markdown]
# We check it against the dense matrix, which is cheap for this layer:

# %%
dense = n_data * torch.kron(kron.g, kron.a) / kron.total_weight**2
dense = dense + tau * torch.eye(dense.shape[0], dtype=dense.dtype)
dense_variance = torch.linalg.inv(dense).diagonal().reshape(variance.shape)
print(torch.allclose(variance, dense_variance))

# %% [markdown]
# Samples come the same way: draw a standard normal of shape `[D_out, D_in + 1]`, divide it by the square root of the eigenvalues, and rotate it back with both eigenbases.

# %%
layer = model[2]
mean = torch.cat([layer.weight, layer.bias[:, None]], 1).detach()

z = torch.randn(4, *precision.shape, dtype=torch.float64)
samples = mean + q_g @ (z / precision.sqrt()) @ q_a.T
print(samples.shape)  # 4 samples of [W, b]

# %% [markdown]
# ::: {.callout-note collapse="true" title="The math"}
# With $N$ data points, total weight $W$ and a prior $\mathcal{N}(0, \tau^{-1} I)$, the posterior precision of a layer is
#
# $$
# N \Big(\frac{G}{W}\Big) \otimes \Big(\frac{A}{W}\Big) + \tau I .
# $$
#
# The eigendecompositions $A/W = Q_A \Lambda_A Q_A^\top$ and $G/W = Q_G \Lambda_G Q_G^\top$ diagonalize it: its eigenvalues are $N \lambda^G_i \lambda^A_j + \tau$, with eigenvectors $q^G_i \otimes q^A_j$.
# The variance of entry $(i, j)$ of $[W, b]$ is $\sum_{k,l} (Q_G)_{ik}^2 (Q_A)_{jl}^2 / (N \lambda^G_k \lambda^A_l + \tau)$, which is the line `(q_g**2) @ precision.reciprocal() @ (q_a**2).T`.
# A sample is $\theta_\text{MAP} + Q_G (Z \oslash \sqrt{P}) Q_A^\top$, with $Z$ standard normal and $P$ the matrix of eigenvalues.
# :::
#
# ## Grouped convolutions
#
# A grouped convolution gives each group of channels its own weights, so **hessiankit** gives each group its own `a` and `g`, along a leading group axis `[G, ...]`.
# We take a depthwise convolution, with 4 groups of one input channel and two output channels each:

# %%
cnn = nn.Sequential(
    nn.Conv2d(4, 8, 3, padding=1, groups=4),
    nn.ReLU(),
    nn.Flatten(),
    nn.Linear(8 * 6 * 6, 3),
).double()
images = torch.randn(32, 4, 6, 6, dtype=torch.float64)
labels = torch.randint(0, 3, (32,))

conv = hk.kfac(cnn.eval(), [(images, labels)], hk.Categorical()).kron["0"]
print(conv.a.shape, conv.g.shape)  # [G, 1 * 3 * 3 + 1, ...], [G, 8 / G, 8 / G]

# %% [markdown]
# Group `i` holds output channels `2 i` and `2 i + 1`, and KFAC approximates its block of the per-example average GGN by $(g_i / W) \otimes (a_i / W)$, as above, and sets the blocks between groups to zero, although the GGN's aren't zero.
# `torch.linalg.eigh` takes a stack of matrices, so the posterior is the code above, with the outer product of the eigenvalues taken per group:

# %%
lam_a, q_a = torch.linalg.eigh(conv.a / conv.total_weight)
lam_g, q_g = torch.linalg.eigh(conv.g / conv.total_weight)
precision = conv.total_weight * lam_g[:, :, None] * lam_a[:, None, :] + tau
variance = (q_g**2) @ precision.reciprocal() @ (q_a**2).mT  # [G, 8 / G, 10]

# The groups' rows, in order, are the rows of [W, b].
blocks = [torch.kron(g, a) for g, a in zip(conv.g, conv.a, strict=True)]
dense = torch.block_diag(*blocks) / conv.total_weight
dense = dense + tau * torch.eye(dense.shape[0], dtype=dense.dtype)
print(torch.allclose(variance.flatten(), torch.linalg.inv(dense).diagonal()))

# %% [markdown]
# Curvlinops 3.0.1 instead averages the inputs over the groups and keeps one `g` for all output channels; `hk.KFAC(conv_groups="average")` gives that.
# It is a coarser approximation, as the [conventions](../conventions.qmd#grouped-convolutions) show.
#
# [EKFAC](ekfac.py) keeps KFAC's eigenbases and replaces its eigenvalues by the GGN's diagonal in them.
