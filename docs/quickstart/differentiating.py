# %% [markdown]
# ---
# title: Differentiating
# jupyter: python3
# ---
#
# The GGN depends on the parameters, and some training objectives use that.
# Sharpness and flatness regularizers, for one, add a penalty on the GGN's trace to the loss, which needs its gradient in the parameters:
#
# $$
# \min_\theta \; L(\theta) + \rho \operatorname{tr} G(\theta) , \qquad
# G(\theta) = \sum_n J_n^\top H_n J_n .
# $$
#
# The trace is the sum of the GGN's diagonal.
# With `create_graph=True`, the results of `compute` are differentiable in the parameters, so autograd can go through it.
#
# We fit a small regression net first.

# %%
import torch
from torch import nn

import hessiankit as hk

torch.manual_seed(0)
x = torch.linspace(-3, 3, 64, dtype=torch.float64).unsqueeze(1)  # [N, 1]
y = torch.sin(x) + 0.1 * torch.randn_like(x)
model = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 1)).double()
sigma = 0.1


def fit_loss(params):
    f = torch.func.functional_call(model, params, (x,))

    return 0.5 * ((f - y) ** 2).sum() / sigma**2


opt = torch.optim.Adam(model.parameters(), lr=1e-2)

for _ in range(1000):
    opt.zero_grad()
    fit_loss(dict(model.named_parameters())).backward()
    opt.step()

model.eval()

# %% [markdown]
# `compute` gives the GGN diagonal of both layers, and we sum it:


# %%
def factors(f):
    return hk.gaussian(f, kind="exact", sigma=sigma)


def ggn_trace(params, create_graph=True):
    result = hk.compute(
        model,
        params,
        x,
        factors,
        layers=["0", "2"],
        diagonal=True,
        create_graph=create_graph,
    )

    return sum(d.weight.sum() + d.bias.sum() for d in result.diagonal.values())


params = dict(model.named_parameters())

trace = ggn_trace(params)
grads = torch.autograd.grad(
    trace, list(params.values()), materialize_grads=True
)
print(f"trace {trace.item():.0f}")

# %% [markdown]
# `params` are the model's own parameters, and they require grad, so the trace depends on them.
# We check the gradient against autograd through the dense GGN, built with `torch.func` as $\sum_n J_n^\top J_n / \sigma^2$:

# %%
from torch.func import functional_call, grad, jacrev, vmap


def f(p, xi):
    return functional_call(model, p, (xi[None],))[0]


def dense_trace(p):
    jac = vmap(jacrev(f), (None, 0))(p, x)  # [N, 1, ...] per parameter
    J = torch.cat([j.flatten(2) for j in jac.values()], 2)  # [N, 1, P]
    G = torch.einsum("nop,noq->pq", J, J) / sigma**2  # [P, P]

    return G.trace()


fixed = {k: v.detach() for k, v in params.items()}
reference = grad(dense_trace)(fixed)

for name, g in zip(params, grads, strict=True):
    print(f"{name:9s} {torch.allclose(g, reference[name])}")

# %% [markdown]
# The GGN doesn't depend on the last bias, so autograd finds no path to it; `materialize_grads=True` gives it a zero gradient, as `torch.func` does.
#
# Without `create_graph`, the diagonal comes back as a constant, so the trace has no gradient:

# %%
print(ggn_trace(params, create_graph=False).requires_grad)

# %% [markdown]
# With the graph, the penalty goes into the loss like any other term.
# We take 200 more steps on the fit loss plus $\rho$ times the trace:

# %%
rho = 1e-3
before = fit_loss(params).item()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

for _ in range(200):
    opt.zero_grad()
    params = dict(model.named_parameters())
    (fit_loss(params) + rho * ggn_trace(params)).backward()
    opt.step()

params = {k: v.detach() for k, v in model.named_parameters()}
after = ggn_trace(params, create_graph=False)
print(f"trace {trace.item():.0f} -> {after.item():.0f}")
print(f"fit loss {before:.1f} -> {fit_loss(params).item():.1f}")

# %% [markdown]
# The trace falls by about a sixth, and the fit loss goes up by 3%.
#
# We need `create_graph=True` whenever something before `compute` should get a gradient through its result: the parameters, as here, or hyperparameters inside the model.
# When nothing before `compute` needs one, `create_graph=False` saves the memory of the graph.
#
# ::: {.callout-note}
# With `create_graph=True`, `compute` calls `factors` on the outputs with their graph.
# The Gaussian factors here don't depend on the outputs, but categorical and Bernoulli factors do, and the gradient goes through them too, so the output Hessian $H_n(f)$ is differentiated along with the Jacobians.
# A `sigma` that requires grad gets a gradient as well.
# `weights`, `masks` and `output_mask` are treated as constants.
# :::
#
# ::: {.callout-note collapse="true" title="The math"}
# With output factors $v_{n,e}$ and signs $s_{n,e}$, so that $H_n = \sum_e s_{n,e} v_{n,e} v_{n,e}^\top$, the trace of the GGN is
#
# $$
# \operatorname{tr} G(\theta) = \sum_n \sum_e s_{n,e} \big\lVert J_n^\top v_{n,e} \big\rVert^2 ,
# $$
#
# the sum of the diagonal that `compute` returns.
# Here $H_n = I / \sigma^2$, so $\operatorname{tr} G = \sum_n \lVert J_n \rVert_F^2 / \sigma^2$.
# The Jacobians $J_n$ depend on $\theta$, and for a categorical or Bernoulli likelihood so does $H_n$; `create_graph=True` keeps both.
# :::
