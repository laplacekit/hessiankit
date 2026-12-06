# %% [markdown]
# ---
# title: Diagonal
# jupyter: python3
# ---
#
# For the parameters of a layer, the GGN of the loss summed over the data is
#
# $$
# B = \sum_n J_n^\top H_n J_n ,
# $$
#
# with $J_n$ the Jacobian of example $n$'s output in the parameters and $H_n$ the Hessian of the loss in that output.
# The diagonal approximation keeps one entry per parameter and sets the rest to zero:
#
# $$
# B \approx \operatorname{diag}(B_{11}, \ldots, B_{PP}) .
# $$
#
# `hk.diagonal` gives these entries, shaped like the weight and the bias, here for a token model that maps `[N, T, D]` to logits `[N, T, C]`:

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

diag = hk.diagonal(model, [(x, y)], hk.Categorical())
print(diag.diagonal["2"].weight.shape, diag.diagonal["2"].total_weight)

# %% [markdown]
# ## How close it is
#
# Every factorization page compares its approximation with the exact GGN block on the same small classifier: 4 inputs, 8 hidden units and 3 classes, trained on 64 points.
# Its last layer has $3 \times (8 + 1) = 27$ parameters, and `hk.dense` gives its whole $27 \times 27$ block ([Dense blocks](dense.py)).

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
layer = hk.diagonal(mlp, data, hk.Categorical(), layers=["2"]).diagonal["2"]
approx = torch.diag(torch.cat([layer.weight, layer.bias[:, None]], 1).flatten())

error = torch.linalg.norm(approx - exact) / torch.linalg.norm(exact)
print(f"relative error {error:.2f}")

# %%
#| code-fold: true
#| code-summary: "The plotting code"
#| fig-cap: "The diagonal is exact on the diagonal, but the entries off it are nearly as large, so it misses most of the block."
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
    f"diagonal (error {error:.2f})": approx,
    "diagonal − exact": approx - exact,
})  # fmt: skip

# %% [markdown]
# The parameters are in the order of the gradient matrix `[D_out, D_in + 1]`, row by row: the 8 weights and the bias of the first output unit, then of the second and the third.
#
# ## Calling `compute`
#
# Underneath, `hk.diagonal` runs `hk.compute` with `diagonal=True` on each batch ([Calling `hk.compute`](by_hand.py) starts there).
# Here we call `compute` ourselves, on a model with several positions per example, a likelihood with an indefinite Hessian, and a model that doesn't return a plain tensor.
#
# ## Several positions
#
# Every token has its own logits, so `categorical` with `grouping="full"` (the default) gives $T \times C$ output factors per example, one backward pass each (output factors are explained on the [GGN](factors.py) page).


# %%
def factors(f):
    return hk.categorical(f, kind="exact")


print(factors(model(x)).num)  # T * C = 12 * 5

result = hk.compute(model, None, x, factors, layers=["0", "2"], diagonal=True)
print(result.diagonal["0"].weight.shape)
print(torch.allclose(result.diagonal["0"].weight, diag.diagonal["0"].weight))

# %% [markdown]
# With several positions, a weight's gradient for one example is a sum over its positions, and that sum has to be squared as a whole.
# So `compute` forms the per-example gradients of one layer at a time, a chunk of examples at a time.
# `chunk_bytes` caps the size of a chunk (256 MiB by default).
# It bounds the memory without changing the result:

# %%
small = hk.compute(
    model, None, x, factors, layers=["0", "2"], diagonal=True, chunk_bytes=2**12
)

print(torch.allclose(small.diagonal["0"].weight, result.diagonal["0"].weight))

# %% [markdown]
# ::: {.callout-note}
# The exact diagonal takes one backward pass per factor, and there are as many exact factors as outputs per example: $T \times C$ here.
# So its cost grows with the output size.
# For long sequences or many classes, Monte Carlo factors (`kind="mc"`) take `mc_samples` passes instead.
# :::
#
# ::: {.callout-note collapse="true" title="The math"}
# For a linear layer with input $x_{n,t}$ and output gradient $d_{n,t,e}$ at position $t$, the gradient of example $n$ along factor $e$ is
#
# $$
# g_{n,e} = \sum_t d_{n,t,e}\, x_{n,t}^\top ,
# $$
#
# and the diagonal is $\sum_n \sum_e s_{n,e}\, g_{n,e}^2$.
# The square of a sum is not the sum of the squares, so $g_{n,e}$ is formed before squaring.
# With one position this is $d_{n,e}^2 (x_n^2)^\top$ and nothing per example needs to be stored.
# :::
#
# ## Signed factors
#
# Output factors from `hk.from_dense` can carry the sign $-1$ when the output Hessian is indefinite; we call them signed factors (the Student-t of the [Any loss](any_loss.py) page).
# `compute` keeps the signs, so the result is the diagonal of $\sum_n J_n^\top H_n J_n$, which can be negative:

# %%
nu = 3.0
reg = (
    nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 2)).double().eval()
)
xr = torch.randn(64, 4, dtype=torch.float64)
yr = 3 * torch.randn(64, 2, dtype=torch.float64)


def student_t(fi, yi):
    return 0.5 * (nu + 1) * torch.log1p((yi - fi) ** 2 / nu).sum()


def t_factors(f):
    H = torch.func.vmap(torch.func.hessian(student_t))(f, yr)  # [N, K, K]

    return hk.from_dense(H, (2,))


signed = hk.compute(reg, None, xr, t_factors, layers=["0", "2"], diagonal=True)
print((signed.diagonal["2"].weight < 0).sum().item(), "negative entries")

# %% [markdown]
# For a Laplace posterior, use the GGN or a Fisher instead: they are positive semidefinite.
#
# ## Models that return more than a tensor
#
# `compute` needs one tensor with the batch on dim 0, and raises for a model that returns a dict or a tuple:


# %%
class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Linear(6, 3)

    def forward(self, x):
        return {"logits": self.body(x)}


clf = Classifier().double().eval()
xc = torch.randn(16, 6, dtype=torch.float64)

try:
    hk.compute(clf, None, xc, factors, layers=["body"], diagonal=True)
except hk.CaptureError as error:
    print(error)

# %% [markdown]
# The `call` argument picks the tensor out.
# It receives every parameter and buffer of the model by name, and the inputs, and runs the model with them:


# %%
def call(params, inputs):
    return torch.func.functional_call(clf, params, (inputs,))["logits"]


picked = hk.compute(
    clf, None, xc, factors, layers=["body"], diagonal=True, call=call
)
print(picked.diagonal["body"].weight.shape)
