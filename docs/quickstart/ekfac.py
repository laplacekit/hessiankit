# %% [markdown]
# ---
# title: EKFAC
# jupyter: python3
# ---
#
# KFAC's eigenvalues are products $\lambda^G_i \lambda^A_j$, which is all a Kronecker product can give.
# EKFAC ([George et al., 2018](https://arxiv.org/abs/1806.03884)) keeps KFAC's eigenbases, $Q = Q_G \otimes Q_A$, and replaces those products by the diagonal of the GGN block $B$ in that basis:
#
# $$
# \frac{B}{W} \approx Q \operatorname{diag}\Big(\frac{\lambda^*}{W}\Big) Q^\top , \qquad
# \lambda^* = \operatorname{diag}(Q^\top B Q) ,
# $$
#
# with $B$ summed over the data and $W$ the number of examples.
# That takes a second pass over the data, and `hk.ekfac` runs both, here on the small classifier the factorization pages share (4 inputs, 8 hidden units, 3 classes, trained on 64 points):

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

both = hk.ekfac(mlp, data, hk.Categorical())

e, k = both.ekfac["2"], both.kron["2"]
print(e.qa.shape, e.qg.shape, e.scale.shape)

# %% [markdown]
# `both.kron` is the first pass, the KFAC factors of `hk.kfac` (with 32 Monte Carlo samples instead of 4, when exact factors would take too many passes).
# `both.ekfac` is the second pass: the eigenbases `qa` and `qg`, and `scale`, the GGN's diagonal in them.
# `scale` has the shape of `[W, b]` and is a sum over the batches, like every other result.
# A change of basis keeps the trace, so `scale` sums to the trace of the GGN block, which we get from `hk.diagonal`.
# The sum of KFAC's eigenvalues doesn't:

# %%
trace = hk.diagonal(mlp, data, hk.Categorical()).diagonal["2"].flat().sum()
print(f"exact {trace:.2f}, EKFAC {e.scale.sum():.2f}")
print(f"KFAC {k.g.trace() * k.a.trace() / k.total_weight:.2f}")

# %% [markdown]
# Against the exact block of the layer, from `hk.dense` ([Dense blocks](dense.py)), EKFAC's error is smaller than KFAC's:

# %%
exact = hk.dense(mlp, data, hk.Categorical(), layers=["2"]).dense["2"].matrix
kfac = torch.kron(k.g, k.a) / k.total_weight
q = torch.kron(e.qg, e.qa)
ekfac = q @ torch.diag(e.scale.flatten()) @ q.T


def error(approx):
    return torch.linalg.norm(approx - exact) / torch.linalg.norm(exact)


print(f"KFAC {error(kfac):.2f}, EKFAC {error(ekfac):.2f}")

# %%
#| code-fold: true
#| code-summary: "The plotting code"
#| fig-cap: "EKFAC keeps KFAC's basis and so its pattern, but its trace is the exact 6.05 instead of KFAC's 8.00, and its entries are closer to the exact ones."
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
    f"KFAC (error {error(kfac):.2f})": kfac,
    f"EKFAC (error {error(ekfac):.2f})": ekfac,
})  # fmt: skip

# %% [markdown]
# The second pass needs the same output Hessian as the first: the same Fisher and, with Monte Carlo, the same number of samples and the same sampled labels.
# `hk.ekfac` uses the same in both passes; when it uses Monte Carlo, that is 32 samples per example (`hk.MC_SAMPLES["ekfac"]`).
# It goes through `batches` twice, so `batches` must be a list or a `DataLoader`, not a generator.
#
# ## An EKFAC Laplace posterior
#
# The posterior is KFAC's ([A Kronecker Laplace posterior](kfac.py#a-kronecker-laplace-posterior)) with `scale` in place of the products of the eigenvalues:

# %%
tau = 1.0
n_data = e.total_weight

precision = n_data * e.scale / e.total_weight + tau  # [D_out, D_in + 1]
variance = (e.qg**2) @ precision.reciprocal() @ (e.qa**2).T

dense = q @ torch.diag(precision.flatten()) @ q.T
print(torch.allclose(variance.flatten(), torch.linalg.inv(dense).diagonal()))

# %% [markdown]
# For a grouped convolution, the bases and the scale have a leading group axis, as KFAC's factors do, and the same code runs with `.mT` for `.T`.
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
