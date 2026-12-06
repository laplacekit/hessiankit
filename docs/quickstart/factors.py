# %% [markdown]
# ---
# title: GGN (exact)
# jupyter: python3
# ---
#
# The generalized Gauss-Newton matrix (GGN) of the parameters $\theta$ is
#
# $$
# \sum_n J_n^\top H_n J_n ,
# $$
#
# with $J_n = \partial f_n / \partial \theta$ the Jacobian of example $n$'s output $f_n$, and $H_n$ the Hessian of its loss with respect to $f_n$.
# **hessiankit** never forms $J_n$.
# It writes $H_n$ as a sum of outer products of output factors, $H_n = \sum_e v_{n,e} v_{n,e}^\top$, and backpropagates each factor, so that $J_n^\top H_n J_n = \sum_e (J_n^\top v_{n,e})(J_n^\top v_{n,e})^\top$.
#
# Let's take a 3-class classifier with four examples.

# %%
import torch
from torch import nn

import hessiankit as hk

torch.manual_seed(0)
f = torch.randn(4, 3, dtype=torch.float64)  # logits [N, C]

fac = hk.categorical(f, kind="exact")
print(fac.num, tuple(fac.vectors.shape))

# %% [markdown]
# That's three factors for each example, one per class. `fac.vectors` has the factor axis first, then the logits' shape: `[E, N, C]`.
# Their outer products sum to the Hessian of the cross-entropy with respect to the logits, and `dense()` gives that sum, `[N, K, K]` with $K$ the size of one output.
# We can check it against `torch.func.hessian`:


# %%
def nll(fi, yi):
    return torch.nn.functional.cross_entropy(fi, yi, reduction="sum")


y = torch.tensor([0, 2, 1, 1])
H = torch.func.vmap(torch.func.hessian(nll))(f, y)  # [N, C, C]

print(torch.allclose(fac.dense(), H))

# %% [markdown]
# ::: {.callout-note collapse="true" title="The math"}
# For the softmax with probabilities $p$, the Hessian of the cross-entropy in the logits is $H = \operatorname{diag}(p) - p p^\top$.
# Its factors are $v_c = \sqrt{p_c}\,(e_c - p)$, one per class $c$, with $e_c$ the $c$-th unit vector:
# $\sum_c v_c v_c^\top = \operatorname{diag}(p) - 2 p p^\top + (\sum_c p_c)\, p p^\top = H$.
# Each $J^\top v_c$ is one backward pass.
# :::
#
# `hk.bernoulli` and `hk.gaussian` work the same way.
# `hk.gaussian` also takes `sigma`, a number or a tensor with one value per output:

# %%
sigma = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
gauss = hk.gaussian(f, kind="exact", sigma=sigma)

print(gauss.dense()[0])

# %% [markdown]
# ## Several positions
#
# A sequence model gives logits `[N, C, T]`, a class per token.
# `class_dim` says where the classes are.
# With `grouping="full"` (the default) every token and class gets its own factor, so there are $T \times C$ of them, each nonzero at one token only.
# `grouping="columns"` sums each class's factor over the tokens, which leaves $C$ factors.
# That is cheaper, and it is what Curvlinops does for KFAC. It is exact for KFAC's expand form when the tokens don't interact in the model, and an approximation otherwise.
# [Masks and weights](masks.py) shows how to leave out padding tokens and void pixels (pixels whose label the loss ignores).

# %%
seq = torch.randn(4, 3, 10, dtype=torch.float64)  # [N, C, T]

full = hk.categorical(seq, kind="exact", class_dim=1)
cols = hk.categorical(seq, kind="exact", class_dim=1, grouping="columns")
print(full.num, cols.num)

# %% [markdown]
# ## Likelihood objects
#
# The helpers above take the output and the targets as they are.
# A segmentation target, though, often marks void pixels with the label 255, and a language model's targets mark padding with -100.
# `hk.Categorical`, `hk.Bernoulli`, `hk.Gaussian` and `hk.FromHessian` wrap the helpers. They also record which axes of the output form one event, such as the class axis.
# Given the void label as `ignore_index`, `Categorical` builds the output mask that `hk.compute` takes, and zeroes the factors at void pixels:

# %%
logits = torch.randn(2, 5, 4, 4, dtype=torch.float64)  # [N, C, H, W]
labels = torch.randint(0, 5, (2, 4, 4))
labels[0, :2] = 255  # two void rows

seg = hk.Categorical(class_dim=1, ignore_index=255)
print(seg.event_axes(logits))
print(tuple(seg.output_mask(logits, labels).shape))

emp = seg.factors(logits, labels, fisher="empirical")
print(bool((emp.vectors[:, 0, :, :2] == 0).all()))

# %% [markdown]
# The factors are zero on the void rows.
# The label 255 never reaches the helper, so `fisher="empirical"` doesn't raise on a label out of range.
# A loss without a helper goes through `hk.FromLoss` or `hk.FromHessian` ([Any loss](any_loss.py)).
#
# ## The GGN with the one-call functions
#
# The one-call functions `hk.diagonal`, `hk.kfac`, `hk.ekfac` and `hk.dense` take the likelihood object and build the factors for each batch. With `fisher="exact"` they compute the GGN from exact factors:

# %%
model = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 3)).eval()
batches = [(torch.randn(32, 6), torch.randint(0, 3, (32,))) for _ in range(4)]

result = hk.kfac(model, batches, hk.Categorical(), fisher="exact")
print(result.fisher, result.mc_samples)

# %% [markdown]
# Exact factors take one backward pass each, so the cost grows with the size of the output.
# The default, `fisher="auto"`, uses them when the first batch needs at most `hk.EXACT_MAX_PASSES` (64) passes, and the [Monte Carlo Fisher](fisher.py) otherwise.
#
# ## The types side by side
#
# The [Monte Carlo Fisher](fisher.py) and the [empirical Fisher](empirical.py) replace $H_n$ by other matrices, so they give other blocks.
# We take the last layer of the small classifier the factorization pages share (4 inputs, 8 hidden units, 3 classes, trained on 64 points), whose block is $27 \times 27$, and build it with `hk.dense` for each `fisher=`:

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


exact = block("exact")
mc_1 = block("mc", mc_samples=1, generator=torch.Generator().manual_seed(2))
mc_16 = block("mc", mc_samples=16, generator=torch.Generator().manual_seed(2))
emp = block("empirical")


def error(approx):
    return torch.linalg.norm(approx - exact) / torch.linalg.norm(exact)


for name, m in [("1 sample", mc_1), ("16 samples", mc_16), ("empirical", emp)]:
    print(f"{name}: relative error {error(m):.2f}")

# %%
#| code-fold: true
#| code-summary: "The plotting code"
#| fig-cap: "One Monte Carlo sample gives a noisy block, 16 samples come close to the exact GGN, and the empirical Fisher is a much smaller matrix, almost white on this scale."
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
    f"1 sample ({error(mc_1):.2f})": mc_1,
    f"16 samples ({error(mc_16):.2f})": mc_16,
    f"empirical ({error(emp):.2f})": emp,
})  # fmt: skip

# %% [markdown]
# The numbers in the titles are the relative errors against the exact GGN.
# The Monte Carlo page shows how the error falls with the number of samples, and the empirical Fisher page why that one is so small here.
