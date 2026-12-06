# %% [markdown]
# ---
# title: KFAC
# jupyter: python3
# ---
#
# KFAC approximates the GGN block of each layer by a Kronecker product $G \otimes A$: $A$ from the layer's inputs and $G$ from the gradients at its output.
# We ask for it with `kfac=`, on a token model that maps `[N, T, D]` to logits `[N, T, C]`.

# %%
import torch
from torch import nn

import hessiankit as hk

torch.manual_seed(0)
model = (
    nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 5)).double().eval()
)
x = torch.randn(64, 12, 8, dtype=torch.float64)  # [N, T, D]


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
# `grouping="columns"` puts one class of every token in one factor, so there are 5 factors, one per class, instead of 60.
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
# Results add, as with the diagonal.
# Here with the empirical Fisher, whose factors need the labels of each batch:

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
# The default argument `yb=yb` pins it anyway, in case the function is kept and called later.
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
# A grouped convolution gives each group of channels its own weights, so **hessiankit** gives each group its own `a` and `g`, stacked on a leading axis.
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
# Group `i` holds output channels `2 i` and `2 i + 1`, and KFAC approximates its block of the per-example average GGN by $(g_i / W) \otimes (a_i / W)$, as above, and the blocks between groups by zero, though the GGN's aren't.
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
# Curvlinops 3.0.1 instead averages the patches over the groups and keeps one `g` for all output channels; `hk.KFAC(conv_groups="average")` gives that.
# It is a coarser approximation, as the [conventions](../conventions.qmd#grouped-convolutions) show.

# %% [markdown]
# ## EKFAC
#
# KFAC's eigenvalues are products $\lambda^G_i \lambda^A_j$, which is all a Kronecker product can give.
# EKFAC ([George et al., 2018](https://arxiv.org/abs/1806.03884)) keeps KFAC's eigenbases and replaces those products by the diagonal of the GGN in that basis.
# That takes a second pass over the data, and `hk.ekfac` runs both:

# %%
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
# The posterior is KFAC's with `scale` in place of the products of the eigenvalues:

# %%
precision = n_data * e.scale / e.total_weight + tau  # [D_out, D_in + 1]
variance = (e.qg**2) @ precision.reciprocal() @ (e.qa**2).T

q = torch.kron(e.qg, e.qa)
dense = q @ torch.diag(precision.flatten()) @ q.T
print(torch.allclose(variance.flatten(), torch.linalg.inv(dense).diagonal()))

# %% [markdown]
# For a grouped convolution, the bases and the scale are stacked per group, as KFAC's factors are, and the same code runs with `.mT` for `.T`.
# [From factors to predictions](predictions.py#ekfac) takes the EKFAC posterior through to the predictive.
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
