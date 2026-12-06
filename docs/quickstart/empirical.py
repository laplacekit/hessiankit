# %% [markdown]
# ---
# title: Empirical Fisher
# jupyter: python3
# ---
#
# The empirical Fisher replaces the output Hessian $H_n$ in the [GGN](factors.py) by the outer product of the loss gradient at the observed label $y_n$:
#
# $$
# g_n g_n^\top , \qquad g_n = \nabla_f L(f_n, y_n) .
# $$
#
# `kind="empirical"` gives it from the targets, one factor per example.
# We take the 3-class example of the GGN page again:

# %%
import torch
from torch import nn

import hessiankit as hk

torch.manual_seed(0)
f = torch.randn(4, 3, dtype=torch.float64)  # logits [N, C]
y = torch.tensor([0, 2, 1, 1])

emp = hk.categorical(f, kind="empirical", targets=y)
print(emp.num)

# %% [markdown]
# The one factor of an example is the gradient of its loss with respect to the logits, at its own label.
# So `dense()` is the outer product of that gradient, which we check with `torch.func.grad`:


# %%
def nll(fi, yi):
    return torch.nn.functional.cross_entropy(fi, yi, reduction="sum")


grad = torch.func.vmap(torch.func.grad(nll))(f, y)  # [N, C]
print(torch.allclose(emp.dense(), grad[:, :, None] * grad[:, None, :]))

# %% [markdown]
# Its labels come from the data, while the [Monte Carlo Fisher](fisher.py) draws them from the model, so it doesn't estimate the GGN.
# Here it is far from the Hessian:

# %%
H = torch.func.vmap(torch.func.hessian(nll))(f, y)  # [N, C, C]
print(torch.linalg.norm(emp.dense() - H) / torch.linalg.norm(H))

# %% [markdown]
# ::: {.callout-note collapse="true" title="The math"}
# The empirical Fisher replaces the output Hessian $H_n$ by $g_n g_n^\top$, with $g_n = \nabla_f L(f_n, y_n)$ the gradient of the loss at the observed label $y_n$.
# Through the model, $J_n^\top g_n$ is the gradient of the loss in the parameters, so the empirical Fisher is
#
# $$
# \sum_n \nabla_\theta L_n \, \nabla_\theta L_n^\top .
# $$
#
# The Monte Carlo Fisher draws $\tilde y \sim p(y \mid f_n)$ instead, and only that has the expectation $H_n$ ([Kunstner et al., 2019](https://arxiv.org/abs/1905.12558)).
# :::
#
# ## On a trained model
#
# We take the last layer of the small classifier the factorization pages share (4 inputs, 8 hidden units, 3 classes, trained on 64 points), and build its block with `hk.dense` for the exact GGN, the MC Fisher with 16 samples and the empirical Fisher:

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


def block(fisher, **kwargs):
    result = hk.dense(
        mlp, data, hk.Categorical(), layers=["2"], fisher=fisher, **kwargs
    )
    return result.dense["2"].matrix


def error(approx):
    return torch.linalg.norm(approx - exact) / torch.linalg.norm(exact)


exact = block("exact")
mc_16 = block("mc", mc_samples=16, generator=torch.Generator().manual_seed(2))
emp = block("empirical")

print(
    f"trace: exact {exact.trace():.2f}, MC {mc_16.trace():.2f}, empirical {emp.trace():.2f}"
)

# %%
#| code-fold: true
#| code-summary: "The plotting code"
#| fig-cap: "The MC Fisher estimates the exact GGN; the empirical Fisher is a different, much smaller matrix."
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
    f"MC, 16 (error {error(mc_16):.2f})": mc_16,
    f"empirical (error {error(emp):.2f})": emp,
})  # fmt: skip

# %% [markdown]
# The model fits its labels, so the gradient at each observed label is small, and the empirical Fisher keeps about a sixteenth of the trace.
# The GGN comes from the labels the model finds unlikely, which the empirical Fisher never sees.
#
# ## The empirical Fisher with the one-call functions
#
# The one-call functions (`hk.kfac`, `hk.diagonal` and the others) never pick the empirical Fisher on their own, so we ask for it with `fisher="empirical"`.
# Its factors need the targets, which they take from each batch:

# %%
model = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 3)).eval()
batches = [(torch.randn(32, 6), torch.randint(0, 3, (32,))) for _ in range(4)]

result = hk.kfac(model, batches, hk.Categorical(), fisher="empirical")
print(result.fisher, result.kron["2"].total_weight)

# %% [markdown]
# It takes one backward pass per batch, whatever the size of the output.
# Its factors carry no negative signs, so for a loss that isn't convex, `hk.FromLoss` with `fisher="empirical"` gives factors that `hk.kfac` accepts ([Any loss](any_loss.py)).
