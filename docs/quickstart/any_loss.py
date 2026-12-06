# %% [markdown]
# ---
# title: Any loss
# jupyter: python3
# ---
#
# For any other loss, the GGN is the same sum as on the [GGN](factors.py) page, with the loss's own output Hessian:
#
# $$
# \sum_n J_n^\top H_n J_n , \qquad H_n = \nabla_f^2 L(f_n, y_n) .
# $$
#
# We compute $H_n$ and pass it to `hk.from_dense`.
# Here is the Student-t with $\nu = 3$ degrees of freedom, $L(f, y) = \frac{\nu + 1}{2} \sum_k \log\big(1 + (y_k - f_k)^2 / \nu\big)$.
# It isn't convex: its second derivative, $(\nu + 1)(\nu - r^2) / (\nu + r^2)^2$ for the residual $r = y_k - f_k$, is negative when $r^2 > \nu$.
# So $H_n$ can have negative eigenvalues, and their output factors carry the sign $-1$; we call them signed factors:

# %%
import torch
from torch import nn

import hessiankit as hk

torch.manual_seed(0)
nu = 3.0


def student_t(fi, yi):
    return 0.5 * (nu + 1) * torch.log1p((yi - fi) ** 2 / nu).sum()


mean = torch.randn(4, 2, dtype=torch.float64)  # [N, K]
target = mean + torch.tensor([[0.1, 3.0]], dtype=torch.float64)

H_t = torch.func.vmap(torch.func.hessian(student_t))(mean, target)  # [N, K, K]
own = hk.from_dense(H_t, (2,))
print(own.signs)

print(torch.allclose(own.dense(), H_t))

# %% [markdown]
# `dense()` takes the signs into account.
# For a likelihood of our own, `hk.FromHessian` takes a function of the output and the targets that returns its Hessian, like the `H_t` we passed to `hk.from_dense` here, and gives the exact factors.
#
# ::: {.callout-note collapse="true" title="The math"}
# `hk.from_dense` eigendecomposes each example's output Hessian, $H = Q \operatorname{diag}(\lambda) Q^\top$.
# Factor $e$ is $\sqrt{|\lambda_e|}\, q_e$ with sign $s_e = \operatorname{sign}(\lambda_e)$, so
#
# $$
# H = \sum_e s_e v_e v_e^\top , \qquad J^\top H J = \sum_e s_e (J^\top v_e)(J^\top v_e)^\top .
# $$
#
# For a convex loss every sign is $+1$, and this is the GGN as before.
# For a loss that isn't convex, $J^\top H J$ is still the GGN of the loss, but it can be indefinite.
# :::
#
# ## From the loss
#
# `hk.FromLoss` takes the loss of one example and gets its Hessian from `torch.func`.
# A torch loss module works, with `reduction="sum"`:

# %%
huber = hk.FromLoss(torch.nn.HuberLoss(reduction="sum"))  # delta = 1

pred = torch.zeros(4, 3, dtype=torch.float64)
obs = torch.tensor([[0.5, -0.2, 3.0]], dtype=torch.float64).expand(4, 3)

print(huber.factors(pred, obs, fisher="exact").dense()[0])

# %% [markdown]
# Huber's Hessian is 1 where the residual is within `delta` and 0 beyond it.
# The third output is an outlier, so it adds nothing to the GGN.
#
# The Student-t above is not convex, and `hk.FromLoss(student_t)` with `fisher="exact"` gives the same signed factors as `hk.from_dense`.
# `hk.diagonal` takes them, but `hk.kfac` refuses them.
# With `fisher="empirical"`, `FromLoss` gives the loss gradient, which carries no negative signs, and `hk.kfac` accepts it.
# We can also use the Fisher, which is positive semidefinite.
# For the Student-t it is $(\nu + 1) / ((\nu + 3) \sigma^2)$ on the diagonal, here with $\sigma = 1$, and `hk.FromHessian` takes it:

# %%
print(hk.FromLoss(student_t).factors(mean, target, fisher="exact").signs)


def student_t_fisher(f, y):
    return torch.diag_embed(torch.full_like(f, (nu + 1) / (nu + 3)))


fisher_t = hk.FromHessian(student_t_fisher)
print(fisher_t.factors(mean, target, fisher="exact").signs)

# %% [markdown]
# `hk.FromHessian` gives only `fisher="exact"`, and `hk.FromLoss` gives `"exact"` and `"empirical"`: a loss has no distribution to draw Monte Carlo labels from.
#
# ## Signed factors with the one-call functions
#
# We take a regression net of the same size as the small classifier the other pages share (4 inputs, 8 hidden units, 3 outputs), at its initialization, with the Student-t loss.
# Its outputs are all within 1 of 0.
# The first two targets are 0, close to them, and the third is $\pm 3$, past $\sqrt{\nu}$ from them, so the third diagonal entry of every $H_n$ is negative.
# `hk.diagonal` and `hk.dense` accept the signed factors, and `hk.kfac` refuses them:

# %%
torch.manual_seed(0)
reg = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 3)).double().eval()
x = torch.randn(64, 4, dtype=torch.float64)
y = torch.zeros(64, 3, dtype=torch.float64)
y[:, 2] = 3 * torch.randn(64, dtype=torch.float64).sign()  # 3 or -3
data = [(x, y)]
likelihood = hk.FromLoss(student_t)

diag = hk.diagonal(reg, data, likelihood, fisher="exact")  # takes them
ggn = (
    hk.dense(reg, data, likelihood, fisher="exact", layers=["2"])
    .dense["2"]
    .matrix
)
print(torch.linalg.eigvalsh(ggn)[:4])  # the smallest

try:
    hk.kfac(reg, data, likelihood, fisher="exact")
except hk.FactorError as error:
    print(error)

# %% [markdown]
# The head's block has 9 negative eigenvalues, one for each parameter of the third output, and 18 positive ones: this GGN is indefinite.
# Its diagonal can have negative entries too, as on the [Diagonal](diagonal.py#signed-factors) page.
# `hk.ekfac` refuses the factors, since its first pass is KFAC.
#
# For a Laplace posterior, we take the Fisher or the empirical Fisher of such a loss instead, which are positive semidefinite.
# We build both blocks of the same layer and compare their smallest eigenvalues:

# %%
fisher = (
    hk.dense(reg, data, fisher_t, fisher="exact", layers=["2"])
    .dense["2"]
    .matrix
)
emp = (
    hk.dense(reg, data, likelihood, fisher="empirical", layers=["2"])
    .dense["2"]
    .matrix
)

for name, m in [("GGN", ggn), ("Fisher", fisher), ("empirical", emp)]:
    print(f"{name}: smallest eigenvalue {torch.linalg.eigvalsh(m)[0]:.3f}")

# %%
#| code-fold: true
#| code-summary: "The plotting code"
#| fig-cap: "On a colour scale that is logarithmic beyond 1, the third output's tile of the Student-t GGN has the Fisher's pattern with the signs flipped, so its diagonal is negative; the Fisher and the empirical Fisher are positive semidefinite."
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm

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
    """Matrices side by side, on one colour scale centred at 0, logarithmic beyond 1."""

    vmax = max(m.abs().max().item() for m in panels.values())
    widths = [1] * len(panels) + [0.05]
    fig, axes = plt.subplots(
        1, len(panels) + 1, figsize=(7, 2.5), width_ratios=widths
    )

    for ax, (title, m) in zip(axes, panels.items(), strict=False):
        norm = SymLogNorm(linthresh=1, vmin=-vmax, vmax=vmax)
        image = ax.imshow(m, cmap=signed, norm=norm)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    bar = fig.colorbar(image, cax=axes[-1])
    bar.set_ticks([-10, -1, 0, 1, 10], labels=["−10", "−1", "0", "1", "10"])
    fig.tight_layout()
    plt.show()


def smallest(m):
    value = f"{torch.linalg.eigvalsh(m)[0]:.2f}".replace("-", "−")
    return f"(λ min {value})"


heatmaps({
    f"GGN {smallest(ggn)}": ggn,
    f"Fisher {smallest(fisher)}": fisher,
    f"empirical {smallest(emp)}": emp,
})  # fmt: skip
