# %% [markdown]
# ---
# title: Any loss
# jupyter: python3
# ---
#
# For any other likelihood, we compute its Hessian with respect to the output and pass it to `hk.from_dense`.
# Here is the Student-t with $\nu = 3$ degrees of freedom.
# Its Hessian is negative for large residuals, so some output factors carry the sign $-1$; we call them signed factors:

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
# We take a small regression net with the Student-t loss.
# `hk.diagonal` and `hk.dense` accept the signed factors, and `hk.kfac` refuses them:

# %%
reg = (
    nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 2)).double().eval()
)
data = [
    (
        torch.randn(32, 4, dtype=torch.float64),
        3 * torch.randn(32, 2, dtype=torch.float64),
    )
    for _ in range(4)
]
likelihood = hk.FromLoss(student_t)

diag = hk.diagonal(reg, data, likelihood, fisher="exact")  # takes them
block = hk.dense(reg, data, likelihood, fisher="exact").dense["2"]
print(torch.linalg.eigvalsh(block.matrix)[:3])  # the smallest

try:
    hk.kfac(reg, data, likelihood, fisher="exact")
except hk.FactorError as error:
    print(error)

# %% [markdown]
# The head's dense block has negative eigenvalues: this GGN is indefinite.
# Its diagonal can have negative entries too, as on the [Diagonal](diagonal.py#signed-factors) page.
# `hk.ekfac` refuses the factors, since its first pass is KFAC.
# For a Laplace posterior, we take the Fisher or the empirical Fisher of such a loss instead, which are positive semidefinite.
