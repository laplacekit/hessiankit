# %% [markdown]
# ---
# title: Fisher (Monte Carlo)
# jupyter: python3
# ---
#
# An example has one exact factor per entry of its output, so with many classes or long sequences the exact GGN takes many backward passes.
# The Fisher replaces the output Hessian $H_n$ in the [GGN](factors.py) by the expected outer product of the loss gradient, at labels drawn from the model:
#
# $$
# \mathbb{E}_{y \sim p(y \mid f_n)}\big[g\, g^\top\big] , \qquad g = \nabla_f L(f_n, y) .
# $$
#
# For the likelihoods here this expectation is $H_n$, so the Fisher and the GGN are the same matrix.
# `kind="mc"` estimates it with $S$ labels $\tilde y_s \sim p(y \mid f_n)$, the Monte Carlo (MC) Fisher:
#
# $$
# \frac{1}{S} \sum_{s=1}^{S} \tilde g_s \tilde g_s^\top , \qquad \tilde g_s = \nabla_f L(f_n, \tilde y_s) .
# $$
#
# That is one factor $\tilde g_s / \sqrt{S}$ and one backward pass per draw.
# We take the 3-class example of the GGN page again:

# %%
import torch
from torch import nn

import hessiankit as hk

torch.manual_seed(0)
f = torch.randn(4, 3, dtype=torch.float64)  # logits [N, C]
y = torch.tensor([0, 2, 1, 1])


def nll(fi, yi):
    return torch.nn.functional.cross_entropy(fi, yi, reduction="sum")


H = torch.func.vmap(torch.func.hessian(nll))(f, y)  # [N, C, C]

gen = torch.Generator().manual_seed(0)
mc = hk.categorical(f, kind="mc", generator=gen, mc_samples=10_000)

print(mc.num)
print(torch.linalg.norm(mc.dense() - H) / torch.linalg.norm(H))

# %% [markdown]
# The MC estimate is unbiased, so with more samples it gets closer to the exact Hessian.
# Pass a generator to get the same draws every time.
# `hk.bernoulli` and `hk.gaussian` take the same `kind`, `generator` and `mc_samples`.
#
# ::: {.callout-note collapse="true" title="The math"}
# For the softmax with probabilities $p$, $g = p - e_y$, with $e_y$ the unit vector of label $y$.
# With $y \sim p$, $\mathbb{E}[e_y] = p$ and $\mathbb{E}[e_y e_y^\top] = \operatorname{diag}(p)$, so
#
# $$
# \mathbb{E}\big[(p - e_y)(p - e_y)^\top\big] = \operatorname{diag}(p) - p p^\top = H .
# $$
#
# The same holds for the Bernoulli and the Gaussian: their output Hessian doesn't depend on $y$, and for such a likelihood the expected outer product of the gradient equals the expected Hessian.
# :::
#
# ## How many samples
#
# We take the last layer of the small classifier the factorization pages share (4 inputs, 8 hidden units, 3 classes, trained on 64 points), and compare its MC block with the exact one for $S$ from 1 to 256.
# Each error is the mean over 20 generators:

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
mc_1 = block("mc", mc_samples=1, generator=torch.Generator().manual_seed(2))
mc_16 = block("mc", mc_samples=16, generator=torch.Generator().manual_seed(2))

samples = [1, 2, 4, 8, 16, 32, 64, 128, 256]
errors = []
for s in samples:
    draws = [
        error(
            block(
                "mc", mc_samples=s, generator=torch.Generator().manual_seed(i)
            )
        )
        for i in range(20)
    ]
    errors.append(sum(draws).item() / len(draws))

print([round(e, 2) for e in errors])

# %%
#| code-fold: true
#| code-summary: "The plotting code"
#| fig-cap: 'One sample gives a block made of a few unlikely draws, 16 samples come close to the exact block, and from there the mean error falls about as $1/\sqrt{S}$ (dashed).'
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

grey = "#888888"  # reads on the light and on the dark theme
teal = "#0D9488"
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

panels = {
    "exact GGN": exact,
    f"1 sample ({error(mc_1):.2f})": mc_1,
    f"16 samples ({error(mc_16):.2f})": mc_16,
}
vmax = max(m.abs().max().item() for m in panels.values())
fig, axes = plt.subplots(
    1,
    5,
    figsize=(7, 2.3),
    layout="constrained",  # tight_layout squeezes the square panels here
    width_ratios=[1, 1, 1, 0.05, 1.3],
)

for ax, (title, m) in zip(axes, panels.items(), strict=False):
    image = ax.imshow(m, cmap=signed, vmin=-vmax, vmax=vmax)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])

fig.colorbar(image, cax=axes[3])

ax = axes[4]
ax.loglog(samples, errors, "o-", color=teal, lw=1.5, markersize=4)
reference = [errors[4] * (16 / s) ** 0.5 for s in samples]  # 1/sqrt(S)
ax.loglog(samples, reference, "--", color=grey, lw=1)
ax.set_xticks(samples[::2], [str(s) for s in samples[::2]])
ax.set_yticks([0.1, 0.3, 1, 3], ["0.1", "0.3", "1", "3"])
ax.minorticks_off()
ax.set_xlabel("samples $S$")
ax.set_title("mean error", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)

plt.show()

# %% [markdown]
# The model fits its labels, so most examples put a probability near 1 on one class, and most draws return that class.
# The few draws that miss it carry most of the GGN, and with few samples they come or not by chance: with one sample, the block above is almost all one such draw.
#
# ## Monte Carlo with the one-call functions
#
# A token model with 12 tokens and 10 classes needs $12 \times 10 = 120$ exact factors per example, more than `hk.EXACT_MAX_PASSES` (64).
# So `hk.kfac` uses the MC Fisher without being asked, and `hk.plan` prints the reason:

# %%
model = (
    nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 10))
    .double()
    .eval()
)
batches = [
    (
        torch.randn(32, 12, 8, dtype=torch.float64),
        torch.randint(0, 10, (32, 12)),
    )
    for _ in range(4)
]
likelihood = hk.Categorical()

result = hk.kfac(model, batches, likelihood)
print(result.fisher, result.mc_samples)
print(hk.plan(model, batches[0], likelihood))

# %% [markdown]
# The number of samples per example depends on the function (`hk.kfac`, `hk.diagonal`, ...), and `mc_samples=` overrides it:

# %%
print(dict(hk.MC_SAMPLES))

result = hk.diagonal(model, batches, likelihood, fisher="mc", mc_samples=8)
print(result.fisher, result.mc_samples)

# %% [markdown]
# With `generator=None`, every call seeds a new generator with 0, so every call draws the same labels.
# If we pass the same generator to several calls, each call draws new labels.
