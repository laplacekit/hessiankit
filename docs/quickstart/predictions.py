# %% [markdown]
# ---
# title: From factors to predictions
# jupyter: python3
# ---
#
# **hessiankit** gives us a Hessian approximation: sums over the data, together with the total weight of the examples.
# It doesn't build a posterior, and it doesn't predict.
# That is the job of a Laplace library such as [**laplacekit**](https://laplacekit.org).
# The step from a Hessian approximation to predictions is short, though, and we take it here in plain torch.
# We build a Laplace posterior from the diagonal and from KFAC, choose its prior precision by the marginal likelihood, and predict with the linearized network, for a classifier and for a segmentation net.
# Along the way, we check the results against the dense matrices of a model small enough to have them.
#
# ## A small classifier
#
# We take four Gaussian blobs in 2D and a ReLU network, trained to its MAP estimate.
# The prior is $\mathcal{N}(0, \tau_0^{-1} I)$ with $\tau_0 = 1$, so the loss is the summed cross-entropy plus $\frac{\tau_0}{2} \lVert \theta \rVert^2$.

# %%
import math

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call, jacrev, jvp, vmap

import hessiankit as hk

torch.manual_seed(0)
centers = torch.tensor([[-3, -3], [-3, 3], [3, -3], [3, 3]]).double()


def blobs(n):
    y = torch.randint(0, 4, (n,))
    return centers[y] + torch.randn(n, 2, dtype=torch.float64), y


x, y = blobs(200)
x_test, y_test = blobs(500)
x_far = 6 * torch.randn(500, 2, dtype=torch.float64)
x_far = x_far + 12 * F.normalize(x_far, dim=1)  # 12 or more away from 0

model = nn.Sequential(
    nn.Linear(2, 16), nn.ReLU(),
    nn.Linear(16, 16), nn.ReLU(),
    nn.Linear(16, 4),
).double()  # fmt: skip

tau0 = 1.0
opt = torch.optim.Adam(model.parameters(), lr=1e-2)

for _ in range(1000):
    opt.zero_grad()
    theta = torch.cat([p.flatten() for p in model.parameters()])
    nll = F.cross_entropy(model(x), y, reduction="sum")
    (nll + tau0 / 2 * theta.pow(2).sum()).backward()
    opt.step()

model.eval()
params = {k: p.detach() for k, p in model.named_parameters()}
theta_map = torch.cat([p.flatten() for p in params.values()])
print(theta_map.numel(), "parameters")

# %% [markdown]
# ## The posterior
#
# The Laplace approximation is a Gaussian at the MAP estimate, $\mathcal{N}(\theta_\text{MAP}, \Lambda^{-1})$, whose precision is the GGN of the summed loss plus the prior's:
#
# $$
# \Lambda = N \bar G + \tau I .
# $$
#
# Here $\bar G$ is the per-example average GGN, $N$ the number of training points, and $\tau$ the prior precision.
# **hessiankit** returns the sum $\sum_n G_n$ and its total weight $W$, so $\bar G$ is the sum over $W$.
# When the batches go over the training set once, as here, $N = W$ and $N \bar G$ is the sum itself.
#
# We ask for the diagonal and for KFAC, over the same batches:

# %%
batches = [(x[i : i + 50], y[i : i + 50]) for i in range(0, 200, 50)]
likelihood = hk.Categorical()

diag = hk.diagonal(model, batches, likelihood)
kron = hk.kfac(model, batches, likelihood)

d = torch.cat([v.flatten() for v in diag.by_parameter().values()])
n_data = diag.diagonal["4"].total_weight
print(d.shape, n_data, diag.fisher)

# %% [markdown]
# Exact factors for four classes take four backward passes per batch, within `hk.EXACT_MAX_PASSES` (64), so `hk.diagonal` and `hk.kfac` both use them.
# The order of `by_parameter()` is the order of the model's parameters, so `d` lines up with `theta_map`.
#
# On a model this small, we can build the GGN as a dense matrix with `torch.func`, $\sum_n J_n^\top H_n J_n$ with $H_n$ the softmax Hessian, and compare its diagonal:


# %%
def f(p, xi):
    """The logits of one input, as a function of the parameters."""

    return functional_call(model, p, (xi[None],))[0]


def jacobian(xb):
    """[N, C, P]: the Jacobian of every input's logits, flattened."""

    jac = vmap(jacrev(f), (None, 0))(params, xb)
    return torch.cat([jac[k].flatten(2) for k in params], 2)


J = jacobian(x)
p = model(x).softmax(-1).detach()
H = torch.diag_embed(p) - p[:, :, None] * p[:, None, :]
ggn = torch.einsum("ncp,ncd,ndq->pq", J, H, J)

print(torch.allclose(d, ggn.diagonal()))

# %% [markdown]
# The diagonal posterior precision is `d + tau`, one number per parameter.
#
# KFAC approximates the block of each layer by $N (G / W) \otimes (A / W)$, for the layer's weight and bias as one matrix `[D_out, D_in + 1]`.
# Each factor is small, so we eigendecompose it.
# The eigenvalues of the block are then the products $N \lambda^G_i \lambda^A_j$, and those of the posterior precision are $N \lambda^G_i \lambda^A_j + \tau$ (see [KFAC](kfac.py#a-kronecker-laplace-posterior)).
# We keep, for each layer, the matrix of those products and the two eigenbases:

# %%
layers = ["0", "2", "4"]
eig = {}

for name in layers:
    k = kron.kron[name]
    lam_a, q_a = torch.linalg.eigh(k.a / k.total_weight)
    lam_g, q_g = torch.linalg.eigh(k.g / k.total_weight)
    eig[name] = (n_data * torch.outer(lam_g, lam_a), q_g, q_a)

# %% [markdown]
# ## The prior precision
#
# What $\tau$ should we take?
# The weight decay of training, $\tau_0$, is one answer.
# A better one is the $\tau$ that makes the data most likely, with the parameters integrated out.
# This is the marginal likelihood $p(\mathcal{D} \mid \tau)$, and the Laplace approximation gives it in closed form.
# For a Gaussian prior and $P$ parameters,
#
# $$
# \log p(\mathcal{D} \mid \tau) \approx \log p(\mathcal{D} \mid \theta_\text{MAP}) - \frac{\tau}{2} \lVert \theta_\text{MAP} \rVert^2 + \frac{P}{2} \log \tau - \frac{1}{2} \sum_{i=1}^{P} \log (\lambda_i + \tau) ,
# $$
#
# with $\lambda_i$ the eigenvalues of $N \bar G$.
# For the diagonal they are the entries of `d`, and for KFAC the products above, layer by layer.
# So we never need a determinant of a $P \times P$ matrix:

# %%
with torch.no_grad():
    log_lik = -F.cross_entropy(model(x), y, reduction="sum")


def log_marglik(log_tau, lam, log_lik=log_lik, theta=theta_map):
    """Laplace's log marginal likelihood, for the eigenvalues `lam` of N G."""

    tau, P = log_tau.exp(), theta.numel()
    log_det = (lam + tau).log().sum()
    prior = P / 2 * log_tau - tau / 2 * theta.pow(2).sum()
    return log_lik + prior - log_det / 2


lam_diag = d
lam_kron = torch.cat([lam.flatten() for lam, _, _ in eig.values()])

# %% [markdown]
# It is a function of one number, so we maximize it over $\log \tau$ with a few steps of Adam:


# %%
def tune(lam):
    log_tau = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([log_tau], lr=0.1)

    for _ in range(200):
        opt.zero_grad()
        (-log_marglik(log_tau, lam)).backward()
        opt.step()

    return log_tau.detach().exp()


tau_diag, tau_kron = tune(lam_diag), tune(lam_kron)
print(f"diagonal: tau = {tau_diag:.2f}, KFAC: tau = {tau_kron:.2f}")

# %% [markdown]
# A grid over $\log \tau$ finds the same maximum, within its spacing:

# %%
grid = torch.linspace(-4, 6, 201, dtype=torch.float64)
values = torch.stack([log_marglik(g, lam_kron) for g in grid])
print(f"KFAC on the grid: tau = {grid[values.argmax()].exp():.2f}")

# %% [markdown]
# We also check the formula itself against the definition: the log-likelihood plus the log-prior at the MAP estimate, plus $\frac{P}{2} \log 2\pi$, minus half the log-determinant of the dense posterior precision.
# The dense KFAC precision is block-diagonal, one Kronecker product per layer:

# %%
P = theta_map.numel()
blocks = [
    torch.kron(k.g, k.a) * n_data / k.total_weight**2
    for k in (kron.kron[name] for name in layers)
]
precision = torch.block_diag(*blocks) + tau_kron * torch.eye(P)

prior = torch.distributions.MultivariateNormal(
    torch.zeros(P), precision_matrix=tau_kron * torch.eye(P)
)
reference = (
    log_lik
    + prior.log_prob(theta_map)
    + P / 2 * math.log(2 * math.pi)
    - torch.logdet(precision) / 2
)

print(torch.allclose(log_marglik(tau_kron.log(), lam_kron), reference))

# %% [markdown]
# The dense precision orders the parameters as KFAC does, each layer's `[W, b]` row by row, which isn't the order of `theta_map` (each weight, then its bias).
# The prior and the log-determinant don't depend on the order, but the predictive below does.
#
# ::: {.callout-note collapse="true" title="The math"}
# Laplace approximates the log posterior by a quadratic at $\theta_\text{MAP}$, so the normalizer $p(\mathcal{D} \mid \tau)$ is a Gaussian integral:
#
# $$
# \log p(\mathcal{D} \mid \tau) \approx \log p(\mathcal{D} \mid \theta_\text{MAP}) + \log p(\theta_\text{MAP} \mid \tau) + \frac{P}{2} \log 2\pi - \frac{1}{2} \log \det \Lambda .
# $$
#
# With $\log p(\theta \mid \tau) = \frac{P}{2} \log \tau - \frac{P}{2} \log 2\pi - \frac{\tau}{2} \lVert \theta \rVert^2$, the $2\pi$ terms cancel.
# And $\log \det \Lambda = \sum_i \log (\lambda_i + \tau)$, since adding $\tau I$ shifts every eigenvalue by $\tau$.
#
# Strictly, $\theta_\text{MAP}$ depends on $\tau$ too.
# We keep the network as it was trained and tune $\tau$ after the fact, as is usual for a post-hoc Laplace approximation ([Immer et al., 2021](https://arxiv.org/abs/2104.04975)).
# :::
#
# ## The linearized predictive
#
# To predict, we integrate the network's prediction over the posterior.
# That integral has no closed form.
# But the network is close to linear in $\theta$ near $\theta_\text{MAP}$:
#
# $$
# f(x; \theta) \approx f(x; \theta_\text{MAP}) + J(x) (\theta - \theta_\text{MAP}) ,
# $$
#
# with $J(x)$ the Jacobian of the logits in the parameters.
# Under the posterior, the logits of this linearized network are Gaussian, $\mathcal{N}(m(x), V(x))$ with $m(x) = f(x; \theta_\text{MAP})$ and $V(x) = J(x) \Lambda^{-1} J(x)^\top$.
# This is also the right predictive for a GGN posterior, which is the posterior of the linearized network ([Immer et al., 2021](https://arxiv.org/abs/2008.08400)).
#
# For $K$ classes, $V(x)$ is $K \times K$.
# We get the $K$ rows of $J(x)$ from `jacrev`, one vector-Jacobian product per class, and apply $\Lambda^{-1}$ to them in each layer's eigenbasis: rotate, divide by the eigenvalues, and rotate back.
# For KFAC, with $Q_G$ and $Q_A$ the eigenbases of the layer and $P$ its matrix of eigenvalues, $\Lambda^{-1}$ maps a `[D_out, D_in + 1]` matrix $M$ to $Q_G \big( (Q_G^\top M Q_A) \oslash P \big) Q_A^\top$.
# For $V$ we apply a square root of $\Lambda^{-1}$ instead: rotate each row and divide by the square roots of the eigenvalues; $V$ is then the inner product of the results.


# %%
def by_layer(flat):
    """Split [..., P] into each layer's [..., D_out, D_in + 1], as [W, b]."""

    out, i = {}, 0

    for name in layers:
        w, b = params[f"{name}.weight"], params[f"{name}.bias"]
        size = w.numel() + b.numel()
        chunk = flat[..., i : i + size]
        weight = chunk[..., : w.numel()].unflatten(-1, w.shape)
        out[name] = torch.cat([weight, chunk[..., w.numel() :, None]], -1)
        i += size

    return out


def logit_variance(xb, tau, eig=eig):
    """V(x) = J Λ⁻¹ Jᵀ, [N, C, C], for the KFAC posterior."""

    rows = by_layer(jacobian(xb))  # name -> [N, C, D_out, D_in + 1]
    V = 0

    for name, (lam, q_g, q_a) in eig.items():
        rotated = q_g.T @ rows[name] @ q_a / (lam + tau).sqrt()
        V = V + torch.einsum("nkoi,nloi->nkl", rotated, rotated)

    return V


# %% [markdown]
# We check it against the inverse of the dense precision from above, on five test points, with the Jacobian in the same `[W, b]` order:

# %%
rows = by_layer(jacobian(x_test[:5]))
J_test = torch.cat([rows[name].flatten(2) for name in layers], 2)
dense = J_test @ torch.linalg.inv(precision) @ J_test.mT

print(torch.allclose(logit_variance(x_test[:5], tau_kron), dense))

# %% [markdown]
# From $V(x)$, the probit approximation gives the class probabilities without sampling,
#
# $$
# p(y \mid x, \mathcal{D}) \approx \operatorname{softmax}\left( \frac{m(x)}{\sqrt{1 + \frac{\pi}{8} \operatorname{diag} V(x)}} \right) ,
# $$
#
# with the division entry by entry.
# The softmax doesn't change when all logits move together, so we first subtract the mean over the classes from the logits: $m$ becomes $C m$ and $V$ becomes $C V C$, with $C = I - \frac{1}{K} \mathbf{1} \mathbf{1}^\top$.


# %%
def probit(xb, tau, eig=eig, variance=logit_variance):
    with torch.no_grad():
        m = model(xb)

    C = torch.eye(4, dtype=torch.float64) - 1 / 4
    v = (C @ variance(xb, tau, eig) @ C).diagonal(dim1=1, dim2=2)
    return (m @ C / (1 + math.pi / 8 * v).sqrt()).softmax(-1)


# %% [markdown]
# The other way is Monte Carlo over the logits: we sample $\theta - \theta_\text{MAP}$ from the posterior and push each sample through the linearized network.
# That is one Jacobian-vector product per sample, `torch.func.jvp`, and `vmap` runs them all at once.
# A KFAC sample of a layer is $Q_G (Z \oslash \sqrt{P}) Q_A^\top$, with $Z$ standard normal:


# %%
def sample(n, tau):
    """n draws of θ - θ_MAP from the KFAC posterior, by parameter name."""

    out = {}

    for name, (lam, q_g, q_a) in eig.items():
        z = torch.randn(n, *lam.shape, dtype=torch.float64)
        wb = q_g @ (z / (lam + tau).sqrt()) @ q_a.T
        out[f"{name}.weight"], out[f"{name}.bias"] = wb[..., :-1], wb[..., -1]

    return out


def linearized(xb, tau, n=1000):
    """[n, N, C]: logits of the linearized network at n posterior samples."""

    def push(delta):
        call = lambda p: functional_call(model, p, (xb,))  # noqa: E731
        return jvp(call, (params,), (delta,))[1]

    with torch.no_grad():
        return model(xb) + vmap(push)(sample(n, tau))


# %% [markdown]
# Its sample covariance should approach $V(x)$, up to Monte Carlo error, a couple of percent with 20,000 samples:

# %%
logits = linearized(x_test[:5], tau_kron, n=20_000)
centred = logits - logits.mean(0)
covariance = torch.einsum("snk,snl->nkl", centred, centred) / (20_000 - 1)

print(f"{(covariance - dense).norm() / dense.norm():.3f}")

# %% [markdown]
# We predict on the test points, which come from the same blobs, and on the far points, 12 or more away from the origin, where there is no data at all:


# %%
def report(name, probs, labels=None):
    line = f"{name:<12} confidence {probs.max(-1).values.mean():.3f}"

    if labels is not None:
        nll = F.nll_loss(probs.log(), labels)
        acc = (probs.argmax(-1) == labels).double().mean()
        line += f", NLL {nll:.3f}, accuracy {acc:.3f}"

    print(line)


with torch.no_grad():
    report("MAP", model(x_test).softmax(-1), y_test)
    report("MAP far", model(x_far).softmax(-1))

report("probit", probit(x_test, tau_kron), y_test)
report("probit far", probit(x_far, tau_kron))
report("MC", linearized(x_test, tau_kron).softmax(-1).mean(0), y_test)
report("MC far", linearized(x_far, tau_kron).softmax(-1).mean(0))

# %% [markdown]
# The accuracy doesn't move: the linearized predictive keeps the MAP's mean logits.
# Its confidence drops, from 0.984 to 0.859 on the test points and from 0.985 to 0.791 on the far ones, where the MAP network is as confident as on the data.
# A ReLU network's features grow away from the data, and with them $J(x)$ and $V(x)$ ([Kristiadi et al., 2020](https://arxiv.org/abs/2002.10118)).
# On the test points the drop raises the NLL from 0.025 to 0.160: the MAP gets 99% of them right, so any doubt about them is penalized.
# The far points have no labels, and there the lower confidence is what we want.
# The probit approximates the Monte Carlo average, but it is more confident here, 0.924 against 0.859 on the test points, with an NLL of 0.087.
#
# ## EKFAC
#
# EKFAC keeps KFAC's eigenbases and puts the GGN's own diagonal in them in place of the products $\lambda^G_i \lambda^A_j$ (see [EKFAC](ekfac.py)).
# Everything above uses only the eigenvalues and the two bases of each layer, so the EKFAC posterior is the same code with `n_data * scale / total_weight` as the eigenvalues:

# %%
ekfac = hk.ekfac(model, batches, likelihood)
eig_ekfac = {
    name: (n_data * e.scale / e.total_weight, e.qg, e.qa)
    for name, e in ekfac.ekfac.items()
}
lam_ekfac = torch.cat([lam.flatten() for lam, _, _ in eig_ekfac.values()])
tau_ekfac = tune(lam_ekfac)

print(f"EKFAC: tau = {tau_ekfac:.2f}")
print(f"trace: GGN {ggn.trace():.1f}, EKFAC {lam_ekfac.sum():.1f}")
print(f"       KFAC {lam_kron.sum():.1f}")

for name, lam, t in [
    ("KFAC", lam_kron, tau_kron),
    ("EKFAC", lam_ekfac, tau_ekfac),
]:
    print(f"{name}: log marginal likelihood {log_marglik(t.log(), lam):.1f}")

report("EKFAC probit", probit(x_test, tau_ekfac, eig_ekfac), y_test)
report("EKFAC far", probit(x_far, tau_ekfac, eig_ekfac))

# %% [markdown]
# EKFAC's trace is the GGN's, while KFAC's is about twice as large here.
# The marginal likelihood prefers EKFAC, -46.0 against -57.1, and its probit is less confident than KFAC's: 0.872 against 0.924 on the test points, and 0.810 against 0.867 on the far ones.
#
# ## Dense blocks and low rank
#
# The layers here are small, so we can also keep each layer's whole GGN block ([Dense blocks](dense.py)), or its top eigenpairs across layers ([Low-rank](low_rank.py)).
# With all eigenpairs, a low-rank posterior is the dense one, so one function computes the predictive for both.
# For the eigenvalues $\mu$ and vectors $U$ of a layer, $\Lambda^{-1} = \frac{1}{\tau}\big(I - U \operatorname{diag}(\frac{\mu}{\mu + \tau}) U^\top\big)$, and the eigenvalues left out are zero:


# %%
def low_rank_variance(xb, tau, low):
    """V(x) = J Λ⁻¹ Jᵀ, [N, C, C], for a low-rank posterior."""

    rows = by_layer(jacobian(xb))
    V = 0

    for name, layer in low.items():
        j = rows[name].flatten(2)  # [N, C, P_l], [W, b] row by row
        mu = n_data * layer.values / layer.total_weight
        ju = j @ layer.vectors  # [N, C, k_l]
        V = V + (j @ j.mT - ju * (mu / (mu + tau)) @ ju.mT) / tau

    return V


dense_blocks = hk.dense(model, batches, likelihood).dense
lows = {
    "dense": hk.low_rank(dense_blocks, P),
    "top 20": hk.low_rank(dense_blocks, 20),
}

# %% [markdown]
# We check the predictive with all pairs against the inverse of the dense precision, block by block, on the five test points from above:

# %%
blocks = [n_data * b.matrix / b.total_weight for b in dense_blocks.values()]
precision = torch.block_diag(*blocks) + tau_kron * torch.eye(P)
dense = J_test @ torch.linalg.inv(precision) @ J_test.mT
low = low_rank_variance(x_test[:5], tau_kron, lows["dense"])

print(torch.allclose(low, dense))

# %% [markdown]
# Then we tune $\tau$ and predict as before, with the eigenvalues that the top 20 leave out set to zero:

# %%
for name, low in lows.items():
    mu = [n_data * layer.values / layer.total_weight for layer in low.values()]
    lam = torch.cat(mu)
    lam = torch.cat([lam, lam.new_zeros(P - len(lam))])
    tau_low = tune(lam)

    marglik = log_marglik(tau_low.log(), lam)
    print(f"{name}: tau = {tau_low:.2f}, log marginal likelihood {marglik:.1f}")

    variance = low_rank_variance
    report(f"{name} probit", probit(x_test, tau_low, low, variance), y_test)
    report(f"{name} far", probit(x_far, tau_low, low, variance))

# %% [markdown]
# The dense blocks keep all of each layer's block, and the marginal likelihood prefers them to EKFAC, -39.2 against -46.0.
# Their probit is about as confident as EKFAC's: 0.878 on the test points and 0.800 on the far ones.
# The top 20 of 388 eigenvalues set the rest to zero, so in those directions the posterior keeps the prior's variance $1 / \tau$.
# The predictive is less confident, 0.812 and 0.726.
# Its marginal likelihood, -33.8, is that of a smaller GGN, so we don't compare it with the others.
#
# ## Sampling the weights
#
# Why linearize at all?
# We could sample $\theta$ from the posterior and run the network itself, as many papers do:


# %%
def sampled(xb, tau, n=1000):
    def run(delta):
        p = {k: params[k] + delta[k] for k in params}
        return functional_call(model, p, (xb,))

    return vmap(run)(sample(n, tau)).softmax(-1).mean(0)


report("sampled", sampled(x_test, tau_kron), y_test)

for scale in (10, 100):
    report(f"{scale} tau", sampled(x_test, scale * tau_kron), y_test)

# %% [markdown]
# With the tuned $\tau$, the sampled predictive is far too uncertain on the test points, which the network fits well.
# The GGN posterior is a Gaussian for the linearized network, and its samples reach far enough from $\theta_\text{MAP}$ that the real network no longer behaves like its linearization: other ReLUs switch on and off, and the logits move far from the MAP's.
# A prior ten times stronger keeps the samples close enough to give about the probit's NLL (0.101 against 0.087), and a hundred times stronger gives about the MAP's (0.028 against 0.025), at the price of a smaller variance everywhere.
# So weight sampling needs its own $\tau$, tuned on a validation set, say, and the marginal likelihood's choice is too small for it, while the linearized predictive works with that choice as it is.
#
# ## A per-pixel variance map
#
# A segmentation net gives one prediction per pixel, and we want one variance per pixel.
# $J(x)$ now has $K \times H \times W$ rows, too many for `jacrev` on a real image, but Monte Carlo doesn't need them: one JVP per sample gives a sample of every pixel's logits at once.
#
# A small conv net labels each pixel of a smooth random image by its brightest channel.
# For conv nets, we take the exact diagonal: KFAC's diagonal can be far from it with strides, pooling or upsampling (see [Conventions](../conventions.qmd#kfac-on-convolutional-nets)).


# %%
def images(n):
    """Smooth images [N, 3, 16, 16]; a pixel's label is its brightest channel."""

    x = F.avg_pool2d(torch.randn(n, 3, 20, 20), 5, stride=1)
    x = x / x.std()
    return x, x.argmax(1)


x_seg, y_seg = images(64)
seg = nn.Sequential(
    nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(),
    nn.Conv2d(8, 8, 3, padding=1), nn.ReLU(),
    nn.Conv2d(8, 3, 1),
)  # fmt: skip

opt = torch.optim.Adam(seg.parameters(), lr=1e-2)

for _ in range(300):
    opt.zero_grad()
    theta = torch.cat([p.flatten() for p in seg.parameters()])
    nll = F.cross_entropy(seg(x_seg), y_seg, reduction="sum")
    (nll + tau0 / 2 * theta.pow(2).sum()).backward()
    opt.step()

seg.eval()
seg_batches = [(x_seg[i : i + 16], y_seg[i : i + 16]) for i in range(0, 64, 16)]
seg_diag = hk.diagonal(seg, seg_batches, hk.Categorical(class_dim=1))

print(seg_diag.fisher, seg_diag.mc_samples)

# %% [markdown]
# Exact factors for 256 pixels and 3 classes would take 768 backward passes per batch, so `hk.diagonal` uses Monte Carlo factors, with 32 sampled labels per pixel.
# The prior precision comes from the same marginal likelihood, now with the diagonal's eigenvalues, on a grid this time:

# %%
seg_params = {k: p.detach() for k, p in seg.named_parameters()}
d_seg = torch.cat([v.flatten() for v in seg_diag.by_parameter().values()])
theta_seg = torch.cat([p.flatten() for p in seg_params.values()])

with torch.no_grad():
    log_lik = -F.cross_entropy(seg(x_seg), y_seg, reduction="sum")

lam = d_seg.float()
values = torch.stack([log_marglik(g, lam, log_lik, theta_seg) for g in grid])
tau_seg = grid[values.argmax()].exp().float()
variance = {
    k: (v.float() + tau_seg).reciprocal()
    for k, v in seg_diag.by_parameter().items()
}

print(f"tau = {tau_seg:.2f}")

# %% [markdown]
# The diagonal comes in float64, the default of `hk.diagonal` for its sums, and this model is in float32, so we cast it.
#
# We draw a new image and replace a $6 \times 6$ patch by noise with four times the standard deviation of the training images.
# A sample of the diagonal posterior is $\sigma \odot z$, with $\sigma^2$ the posterior variances and $z$ standard normal, and the variance of the linearized logits over the samples, summed over the classes, is the map:


# %%
image, _ = images(1)
image[:, :, 4:10, 4:10] = 4 * torch.randn(1, 3, 6, 6)


def seg_linearized(xb, n=500):
    """[n, N, C, H, W]: linearized logits at n diagonal posterior samples."""

    delta = {
        k: v.sqrt() * torch.randn(n, *v.shape) for k, v in variance.items()
    }

    def push(t):
        call = lambda p: functional_call(seg, p, (xb,))  # noqa: E731
        return jvp(call, (seg_params,), (t,))[1]

    with torch.no_grad():
        return seg(xb) + vmap(push)(delta)


logits = seg_linearized(image)
variance_map = logits.var(0).sum(1)[0]  # [16, 16]

patch = torch.zeros(16, 16, dtype=torch.bool)
patch[4:10, 4:10] = True
print(
    f"patch {variance_map[patch].mean():.1f}, rest {variance_map[~patch].mean():.1f}"
)

# %% [markdown]
# With a diagonal posterior, the variance of logit $k$ is exactly $\sum_p J_{kp}^2 \sigma_p^2$.
# This net is small enough for the dense Jacobian of all $3 \times 256$ logits, so we compare that with the sampled variance:

# %%
jac = jacrev(lambda p: functional_call(seg, p, (image,)))(seg_params)
J_seg = torch.cat([jac[k].reshape(3 * 256, -1) for k in seg_params], 1)
sigma2 = torch.cat([v.flatten() for v in variance.values()])
exact = (J_seg**2 @ sigma2).reshape(3, 16, 16)
sampled_var = logits.var(0)[0]

print(f"{(sampled_var - exact).norm() / exact.norm():.3f}")

# %% [markdown]
# With 500 samples, a variance estimate is off by about $\sqrt{2 / 500} \approx 0.06$, and that is what we see.
# Here is the map next to the MAP's predictive entropy:

# %%
with torch.no_grad():
    probs = seg(image).softmax(1)[0]

entropy = torch.special.entr(probs).sum(0)  # -p log p, with 0 log 0 = 0

fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
panels = [
    (image[0].permute(1, 2, 0).sigmoid(), "image"),
    (entropy, "MAP entropy"),
    (variance_map, "logit variance"),
]

for ax, (panel, title) in zip(axes, panels, strict=True):
    ax.imshow(panel.numpy(), cmap="viridis")
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.show()

# %% [markdown]
# The patch is bright in the variance map and mostly dark in the entropy.
# The labels are a function of the input, so the MAP net labels the noise confidently, and its entropy stays low.
# The variance is high because the data constrain the weights that make those predictions only weakly: inputs this large never appeared in training.
# For class probabilities per pixel, average the softmax of the sampled logits, or apply the probit pixel by pixel with each pixel's logit variances.
#
# For a regression net with a Gaussian likelihood, say a diffusion model's denoiser, the same map is the variance of each output pixel under the posterior, and adding $\sigma^2$ gives the predictive variance.
#
# ::: {.callout-tip}
# For an LLM, $N$ is the number of sequences, since `total_weight` counts sequences, while each sequence's terms already sum over its tokens: the precision is still $N \bar G + \tau I$.
# `torch.func.jvp` needs every op of the model to support forward-mode autograd; for a Hugging Face model, load it with `attn_implementation="eager"`.
# :::
#
# [**laplacekit**](https://laplacekit.org) does all of the above, and also has priors per layer, other predictives, and tuning on a validation set.
