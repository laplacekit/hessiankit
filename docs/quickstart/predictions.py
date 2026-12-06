# %% [markdown]
# ---
# title: From factors to predictions
# jupyter: python3
# ---
#
# **hessiankit** gives us a Hessian approximation; the posterior and the predictions are the job of a Laplace library such as [**laplacekit**](https://laplacekit.org).
# The step is short, though, and we take it here in plain torch, checking it against the dense matrices of a small model.
#
# The Laplace posterior is a Gaussian at the MAP estimate, $\mathcal{N}(\theta_\text{MAP}, \Lambda^{-1})$, whose precision $\Lambda$ is the GGN of the summed loss plus the prior precision.
# If we linearize the network at $\theta_\text{MAP}$, its logits $f_*$ at a test input $x_*$ are Gaussian too:
#
# $$
# f_* \sim \mathcal{N}\big(f(x_*; \theta_\text{MAP}),\, J_* \Lambda^{-1} J_*^\top\big) , \qquad
# \Lambda = N \bar G + \tau I ,
# $$
#
# with $J_*$ the Jacobian of the logits in the parameters, $\bar G$ the per-example average GGN, $N$ the number of training points and $\tau$ the prior precision.
# The diagonal, KFAC and the rest change only how we apply $\Lambda^{-1}$.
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
# **hessiankit** returns the sum $\sum_n G_n$ and its total weight $W$, so $\bar G$ is the sum over $W$.
# When the batches go over the training set once, as here, $N = W$ and $N \bar G$ is the sum itself.
# We ask for the diagonal and for KFAC, over the same batches:

# %%
batches = [(x[i : i + 50], y[i : i + 50]) for i in range(0, 200, 50)]
likelihood = hk.Categorical()

diag = hk.diagonal(model, batches, likelihood)
kron = hk.kfac(model, batches, likelihood)

# by_parameter() is in the model's order, so d lines up with theta_map.
d = torch.cat([v.flatten() for v in diag.by_parameter().values()])
n_data = diag.diagonal["4"].total_weight
print(d.shape, n_data, diag.fisher)

# %% [markdown]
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
# Rather than keep the weight decay of training, $\tau_0$, we take the $\tau$ that makes the data most likely with the parameters integrated out.
# Laplace gives this marginal likelihood in closed form; for a Gaussian prior and $P$ parameters,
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
# The sum of logs is the log-determinant of the dense KFAC precision, which is block-diagonal, one Kronecker product per layer:

# %%
P = theta_map.numel()
blocks = [
    torch.kron(k.g, k.a) * n_data / k.total_weight**2
    for k in (kron.kron[name] for name in layers)
]
precision = torch.block_diag(*blocks) + tau_kron * torch.eye(P)

log_det = (lam_kron + tau_kron).log().sum()
print(torch.allclose(torch.logdet(precision), log_det))

# %% [markdown]
# The dense precision orders the parameters as KFAC does, each layer's `[W, b]` row by row, which isn't the order of `theta_map` (each weight, then its bias).
# The log-determinant doesn't depend on the order, but the predictive below does.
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
# The network's prediction averaged over the posterior has no closed form.
# Near $\theta_\text{MAP}$, though, the network is close to linear in $\theta$, $f(x; \theta) \approx f(x; \theta_\text{MAP}) + J(x) (\theta - \theta_\text{MAP})$, and that gives the Gaussian at the top, $\mathcal{N}(m(x), V(x))$ with $m(x) = f(x; \theta_\text{MAP})$ and $V(x) = J(x) \Lambda^{-1} J(x)^\top$.
# This is also the right predictive for a GGN posterior, which is the posterior of the linearized network ([Immer et al., 2021](https://arxiv.org/abs/2008.08400)).
#
# For $K$ classes, $V(x)$ is $K \times K$, and we get the $K$ rows of $J(x)$ from `jacrev`, one vector-Jacobian product per class, and apply $\Lambda^{-1}$ to them in each layer's eigenbasis: rotate, divide by the eigenvalues, and rotate back.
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
# Its confidence drops, from 0.984 to 0.867 on the test points and from 0.985 to 0.792 on the far ones, where the MAP network is as confident as on the data and where we want the drop.
# A ReLU network's features grow away from the data, and with them $J(x)$ and $V(x)$ ([Kristiadi et al., 2020](https://arxiv.org/abs/2002.10118)).
# On the test points, which the MAP gets 99% right, the drop raises the NLL from 0.025 to 0.150.
# The probit approximates the Monte Carlo average, but it is more confident here, 0.924 against 0.867 on the test points, with an NLL of 0.087.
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

traces = [ggn.trace(), lam_ekfac.sum(), lam_kron.sum()]
print("trace: GGN {:.1f}, EKFAC {:.1f}, KFAC {:.1f}".format(*traces))
kfac_ml = log_marglik(tau_kron.log(), lam_kron)
ekfac_ml = log_marglik(tau_ekfac.log(), lam_ekfac)
print(f"log marginal likelihood: KFAC {kfac_ml:.1f}, EKFAC {ekfac_ml:.1f}")

report("EKFAC probit", probit(x_test, tau_ekfac, eig_ekfac), y_test)
report("EKFAC far", probit(x_far, tau_ekfac, eig_ekfac))

# %% [markdown]
# EKFAC's trace is the GGN's, while KFAC's is about twice as large.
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
# We check the predictive with all pairs against the dense precision's inverse on the five test points from above:

# %%
blocks = [n_data * b.matrix / b.total_weight for b in dense_blocks.values()]
precision = torch.block_diag(*blocks) + tau_kron * torch.eye(P)
dense = J_test @ torch.linalg.inv(precision) @ J_test.mT
low = low_rank_variance(x_test[:5], tau_kron, lows["dense"])

print(torch.allclose(low, dense))

# Tune tau and predict as before; the top 20 set the other eigenvalues to 0.
taus = {}

for name, low in lows.items():
    mu = [n_data * layer.values / layer.total_weight for layer in low.values()]
    lam = torch.cat(mu)
    lam = torch.cat([lam, lam.new_zeros(P - len(lam))])
    tau_low = taus[name] = tune(lam)

    marglik = log_marglik(tau_low.log(), lam)
    print(f"{name}: tau = {tau_low:.2f}, log marginal likelihood {marglik:.1f}")

    variance = low_rank_variance
    report(f"{name} probit", probit(x_test, tau_low, low, variance), y_test)
    report(f"{name} far", probit(x_far, tau_low, low, variance))

# %% [markdown]
# The marginal likelihood prefers the dense blocks to EKFAC, -39.2 against -46.0, and their probit is about as confident: 0.878 on the test points and 0.800 on the far ones.
# The top 20 of 388 eigenvalues set the rest to zero, so in those directions the posterior keeps the prior's variance $1 / \tau$, and the predictive is less confident, 0.812 and 0.726.
# Its marginal likelihood, -33.8, is that of a smaller GGN, so we don't compare it.
#
# ## Side by side
#
# We draw the confidence, the largest class probability, over the plane for the MAP net and for the probit with the diagonal, KFAC and the dense blocks, each with its own $\tau$.
# The diagonal posterior's precision is `d + tau`, so its $\Lambda^{-1}$ divides each parameter by $d_i + \tau$:


# %%
def diagonal_variance(xb, tau, d=d):
    """V(x) = J Λ⁻¹ Jᵀ, [N, C, C], for the diagonal posterior."""

    J = jacobian(xb)
    return J / (d + tau) @ J.mT


report("diag probit", probit(x_test, tau_diag, d, diagonal_variance), y_test)
report("diag far", probit(x_far, tau_diag, d, diagonal_variance))

side = torch.linspace(-25, 25, 61, dtype=torch.float64)
plane = torch.stack(torch.meshgrid(side, side, indexing="xy"), -1)  # [y, x, 2]
posteriors = {
    "diagonal": (tau_diag, d, diagonal_variance),
    "KFAC": (tau_kron, eig, logit_variance),
    "dense blocks": (taus["dense"], lows["dense"], low_rank_variance),
}
with torch.no_grad():
    confidence = {"MAP": model(plane).softmax(-1).max(-1).values}
confidence |= {
    name: probit(plane.reshape(-1, 2), *post).max(-1).values.reshape(61, 61)
    for name, post in posteriors.items()
}

# %%
#| code-fold: true
#| code-summary: "The plotting code"
#| fig-cap: "The MAP net is near certain everywhere away from the class borders; the Laplace predictives lower it away from the data. Over the far points, the mean confidence drops from 0.985 (MAP) to 0.763 (diagonal), 0.867 (KFAC) and 0.800 (dense blocks); over the test points, from 0.984 to 0.831, 0.924 and 0.878."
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
teal = LinearSegmentedColormap.from_list(
    "teal", ["#F3F4F6", "#0F766E", "#134E4A"]
)

fig, axes = plt.subplots(1, 5, figsize=(7, 2.5), width_ratios=[1] * 4 + [0.05])

for ax, (name, conf) in zip(axes, confidence.items(), strict=False):
    image = ax.imshow(
        conf, cmap=teal, vmin=0.5, vmax=1, origin="lower", extent=(-25, 25) * 2
    )
    ax.scatter(*x.T, s=0.5, color=grey)
    ax.set_title(name, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])

fig.colorbar(image, cax=axes[-1], label="confidence")
fig.tight_layout()
plt.show()

# %% [markdown]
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
# The GGN posterior is a Gaussian for the linearized network, and its samples reach so far from $\theta_\text{MAP}$ that other ReLUs switch on and off and the logits move far from the MAP's.
# A prior ten times stronger gives about the probit's NLL (0.099 against 0.087), and a hundred times stronger about the MAP's (0.029 against 0.025), with a smaller variance everywhere.
# So weight sampling needs its own $\tau$, tuned on a validation set, say, while the linearized predictive works with the marginal likelihood's.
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

grid = torch.linspace(-4, 6, 201, dtype=torch.float64)
lam = d_seg.float()  # the sums are float64, the model float32
values = torch.stack([log_marglik(g, lam, log_lik, theta_seg) for g in grid])
tau_seg = grid[values.argmax()].exp().float()
variance = {
    k: (v.float() + tau_seg).reciprocal()
    for k, v in seg_diag.by_parameter().items()
}

print(f"tau = {tau_seg:.2f}")

# %% [markdown]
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
inside, outside = variance_map[patch].mean(), variance_map[~patch].mean()
print(f"patch {inside:.1f}, rest {outside:.1f}")

# %% [markdown]
# Here is the map next to the MAP's predictive entropy, each on its own scale:

# %%
#| code-fold: true
#| code-summary: "The plotting code"
#| fig-cap: "The noise patch stands out in the variance map and barely shows in the entropy."
with torch.no_grad():
    probs = seg(image).softmax(1)[0]

entropy = torch.special.entr(probs).sum(0)  # -p log p, with 0 log 0 = 0

fig, axes = plt.subplots(1, 3, figsize=(7, 2.5))
panels = [
    (image[0].permute(1, 2, 0).sigmoid(), "image"),
    (entropy, "MAP entropy"),
    (variance_map, "logit variance"),
]

for ax, (panel, title) in zip(axes, panels, strict=True):
    ax.imshow(panel.numpy(), cmap=teal)  # the image is RGB and ignores it
    ax.set_title(title, fontsize=10)
    ax.axis("off")

fig.tight_layout()
plt.show()

# %% [markdown]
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
