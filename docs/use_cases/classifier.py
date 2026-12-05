# %% [markdown]
# ---
# title: Classifiers
# jupyter: python3
# ---
#
# The first use case of **laplacekit** is a trained classifier: a Laplace approximation turns it into a Bayesian one, which is less overconfident away from its data.
# All it needs from us is a Hessian approximation at the MAP, here for a small CNN.

# %%
import torch
from torch import nn

import hessiankit as hk

torch.manual_seed(0)
model = nn.Sequential(
    nn.Conv2d(3, 8, 3, padding=1),
    nn.BatchNorm2d(8),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(8, 16, 3, padding=1),
    nn.ReLU(),
    nn.AdaptiveAvgPool2d(1),
    nn.Flatten(),
    nn.Linear(16, 10),
).eval()

batches = [
    (torch.randn(32, 3, 16, 16), torch.randint(0, 10, (32,))) for _ in range(4)
]
likelihood = hk.Categorical()

print(hk.plan(model, batches[0], likelihood))

# %% [markdown]
# The two convolutions and the linear head are in.
# A convolution has one position per output pixel ($T = 256$ and $64$), and the output has one position per image, so KFAC takes its reduce form.
# Ten classes take ten backward passes per batch, so the Fisher is exact.
# The `BatchNorm2d` has no rule, so `plan` lists its parameters as uncovered.
#
# The default call is one line, and `hk.diagonal` takes the same arguments:

# %%
kron = hk.kfac(model, batches, likelihood)
diag = hk.diagonal(model, batches, likelihood)

print(kron.kron["8"].a.shape, kron.kron["8"].g.shape, kron.uncovered)

# %% [markdown]
# A quick check that the numbers mean something.
# With a prior precision $\tau$, the diagonal Laplace posterior of the head has variance $1 / (\text{diag} + \tau)$ per weight, and the variance of logit $c$ at features $\phi(x)$ is $\sum_d \phi_d(x)^2 \operatorname{var}(W_{cd}) + \operatorname{var}(b_c)$.
# A ReLU network's features grow linearly as we move away from the data, so this variance should grow quadratically:

# %%
tau = 1.0
var = {k: (d + tau).reciprocal() for k, d in diag.by_parameter().items()}
features = model[:-1]

x = batches[0][0]

with torch.no_grad():
    for scale in (1, 10, 100):
        phi = features(scale * x).double()
        logit_var = phi**2 @ var["8.weight"].T + var["8.bias"]
        print(scale, logit_var.mean().item())

# %% [markdown]
# ## When to override
#
# - Only the last layer, as in last-layer Laplace: `layers=["8"]`.
# - More than 64 classes switch the Fisher to Monte Carlo with one sample per example; pass `mc_samples=` for more, or `fisher="exact"` to pay for every class.
# - Frozen layers are left out by default. To leave out trainable ones, list the layers you want.
