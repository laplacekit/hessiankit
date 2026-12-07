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
# The prior is $\mathcal{N}(0, \tau^{-1} I)$ with $\tau = 1$, so the loss is the summed cross-entropy plus $\frac{\tau}{2} \lVert \theta \rVert^2$.
# We keep this $\tau$ for every posterior below.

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
x_test, _ = blobs(5)

model = nn.Sequential(
    nn.Linear(2, 16), nn.ReLU(),
    nn.Linear(16, 16), nn.ReLU(),
    nn.Linear(16, 4),
).double()  # fmt: skip

tau = 1.0
opt = torch.optim.Adam(model.parameters(), lr=1e-2)

for _ in range(1000):
    opt.zero_grad()
    theta = torch.cat([p.flatten() for p in model.parameters()])
    nll = F.cross_entropy(model(x), y, reduction="sum")
    (nll + tau / 2 * theta.pow(2).sum()).backward()
    opt.step()

model.eval()
params = {k: p.detach() for k, p in model.named_parameters()}
theta_map = torch.cat([p.flatten() for p in params.values()])
P = theta_map.numel()
print(P, "parameters")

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

lam_kron = torch.cat([lam.flatten() for lam, _, _ in eig.values()])

# %% [markdown]
# The log-determinant of $\Lambda$, which the marginal likelihood needs, is then $\sum_i \log(\lambda_i + \tau)$ over these eigenvalues, with no $P \times P$ matrix.
# We check it against `torch.logdet` of the dense KFAC precision, which is block-diagonal, one Kronecker product per layer, for a few values of $\tau$:

# %%
blocks = [
    torch.kron(k.g, k.a) * n_data / k.total_weight**2
    for k in (kron.kron[name] for name in layers)
]
kfac_dense = torch.block_diag(*blocks)

for t in (0.1, 1.0, 10.0):
    log_det = (lam_kron + t).log().sum()
    reference = torch.logdet(kfac_dense + t * torch.eye(P))
    print(t, torch.allclose(reference, log_det))

# %% [markdown]
# The dense precision orders the parameters as KFAC does, each layer's `[W, b]` row by row, which isn't the order of `theta_map` (each weight, then its bias).
# The log-determinant doesn't depend on the order, but the predictive below does.
#
# ## The linearized predictive
#
# Near $\theta_\text{MAP}$ we take the network as linear in $\theta$, $f(x; \theta) \approx f(x; \theta_\text{MAP}) + J(x) (\theta - \theta_\text{MAP})$, and that gives the Gaussian at the top, $\mathcal{N}(m(x), V(x))$ with $m(x) = f(x; \theta_\text{MAP})$ and $V(x) = J(x) \Lambda^{-1} J(x)^\top$.
#
# For $K$ classes, $V(x)$ is $K \times K$, and we get the $K$ rows of $J(x)$ from `jacrev`, one vector-Jacobian product per class, and apply $\Lambda^{-1}$ to them in each layer's eigenbasis: rotate, divide by the eigenvalues, and rotate back.
# For KFAC, with $Q_G$ and $Q_A$ the eigenbases of the layer and $E$ its matrix of eigenvalues, $\Lambda^{-1}$ maps a `[D_out, D_in + 1]` matrix $M$ to $Q_G \big( (Q_G^\top M Q_A) \oslash (E + \tau) \big) Q_A^\top$.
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


def logit_variance(xb, eig=eig):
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
rows = by_layer(jacobian(x_test))
J_test = torch.cat([rows[name].flatten(2) for name in layers], 2)
kfac_inv = torch.linalg.inv(kfac_dense + tau * torch.eye(P))
dense = J_test @ kfac_inv @ J_test.mT

print(torch.allclose(logit_variance(x_test), dense))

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
def probit(xb, eig=eig, variance=logit_variance):
    with torch.no_grad():
        m = model(xb)

    C = torch.eye(4, dtype=torch.float64) - 1 / 4
    v = (C @ variance(xb, eig) @ C).diagonal(dim1=1, dim2=2)
    return (m @ C / (1 + math.pi / 8 * v).sqrt()).softmax(-1)


# %% [markdown]
# The other way is Monte Carlo over the logits: we sample $\theta - \theta_\text{MAP}$ from the posterior and push each sample through the linearized network.
# That is one Jacobian-vector product per sample, `torch.func.jvp`, and `vmap` runs them all at once.
# A KFAC sample of a layer is $Q_G \big(Z \oslash \sqrt{E + \tau}\big) Q_A^\top$, with $Z$ standard normal:


# %%
def sample(n):
    """n draws of θ - θ_MAP from the KFAC posterior, by parameter name."""

    out = {}

    for name, (lam, q_g, q_a) in eig.items():
        z = torch.randn(n, *lam.shape, dtype=torch.float64)
        wb = q_g @ (z / (lam + tau).sqrt()) @ q_a.T
        out[f"{name}.weight"], out[f"{name}.bias"] = wb[..., :-1], wb[..., -1]

    return out


def linearized(xb, n=1000):
    """[n, N, C]: logits of the linearized network at n posterior samples."""

    def push(delta):
        call = lambda p: functional_call(model, p, (xb,))  # noqa: E731
        return jvp(call, (params,), (delta,))[1]

    with torch.no_grad():
        return model(xb) + vmap(push)(sample(n))


# %% [markdown]
# The sample covariance of the logits should approach $V(x)$, up to Monte Carlo error, a couple of percent with 20,000 samples:

# %%
logits = linearized(x_test, n=20_000)
centred = logits - logits.mean(0)
covariance = torch.einsum("snk,snl->nkl", centred, centred) / (20_000 - 1)

print(f"{(covariance - dense).norm() / dense.norm():.3f}")

# %% [markdown]
# ## EKFAC
#
# EKFAC keeps KFAC's eigenbases and puts the GGN's own diagonal in them in place of the products $\lambda^G_i \lambda^A_j$ (see [EKFAC](ekfac.py)).
# Everything above uses only the eigenvalues and the two bases of each layer, so the EKFAC posterior is the same code with `n_data * scale / total_weight` as the eigenvalues.
# Their sum is the trace of the GGN, which KFAC's isn't:

# %%
ekfac = hk.ekfac(model, batches, likelihood)
eig_ekfac = {
    name: (n_data * e.scale / e.total_weight, e.qg, e.qa)
    for name, e in ekfac.ekfac.items()
}
lam_ekfac = torch.cat([lam.flatten() for lam, _, _ in eig_ekfac.values()])

print(torch.allclose(lam_ekfac.sum(), ggn.trace()))
print(f"trace: GGN {ggn.trace():.1f}, KFAC {lam_kron.sum():.1f}")

# %% [markdown]
# ## Dense blocks and low rank
#
# The layers here are small, so we can also keep each layer's whole GGN block ([Dense blocks](dense.py)), or its top eigenpairs across layers ([Low-rank](low_rank.py)).
# With all eigenpairs, a low-rank posterior is the dense one, so one function computes the predictive for both.
# For the eigenvalues $\mu$ and vectors $U$ of a layer, $\Lambda^{-1} = \frac{1}{\tau}\big(I - U \operatorname{diag}(\frac{\mu}{\mu + \tau}) U^\top\big)$, and the eigenvalues left out are zero:


# %%
def low_rank_variance(xb, low):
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
low_all = hk.low_rank(dense_blocks, P)  # hk.low_rank(dense_blocks, 20) keeps 20

# %% [markdown]
# We check the predictive with all pairs against the inverse of the dense block-diagonal precision on the five test points:

# %%
blocks = [n_data * b.matrix / b.total_weight for b in dense_blocks.values()]
precision = torch.block_diag(*blocks) + tau * torch.eye(P)
dense = J_test @ torch.linalg.inv(precision) @ J_test.mT

print(torch.allclose(low_rank_variance(x_test, low_all), dense))

# %% [markdown]
# ## Against the exact posterior
#
# The diagonal posterior's precision is `d + tau`, so its $\Lambda^{-1}$ divides each parameter by $d_i + \tau$.
# The exact posterior takes the whole GGN, all $388 \times 388$ of it, across the layers too.
# Both are in the order of `theta_map`, as is `jacobian`:


# %%
def diagonal_variance(xb, d=d):
    """V(x) = J Λ⁻¹ Jᵀ, [N, C, C], for the diagonal posterior."""

    J = jacobian(xb)
    return J / (d + tau) @ J.mT


exact_inv = torch.linalg.inv(ggn + tau * torch.eye(P))


def exact_variance(xb):
    """V(x) = J Λ⁻¹ Jᵀ, [N, C, C], for the full GGN posterior."""

    J = jacobian(xb)
    return J @ exact_inv @ J.mT


# %% [markdown]
# We take the total variance of the logits, $\operatorname{tr} V(x)$, over the plane, for the exact posterior and for each approximation, and the relative error of each against the exact map, averaged over the plane:

# %%
side = torch.linspace(-10, 10, 81, dtype=torch.float64)
plane = torch.stack(torch.meshgrid(side, side, indexing="xy"), -1)  # [y, x, 2]
points = plane.reshape(-1, 2)
variances = {
    "exact": exact_variance(points),
    "diagonal": diagonal_variance(points),
    "KFAC": logit_variance(points),
    "EKFAC": logit_variance(points, eig_ekfac),
    "dense blocks": low_rank_variance(points, low_all),
}
total = {
    name: V.diagonal(dim1=1, dim2=2).sum(-1).reshape(81, 81)
    for name, V in variances.items()
}
error = {
    name: ((t - total["exact"]).abs() / total["exact"]).mean()
    for name, t in total.items()
}

for name, e in error.items():
    print(f"{name:<12} {e:.3f}")

# %%
#| code-fold: true
#| code-summary: "The plotting code"
#| fig-cap: "Every approximation keeps the shape of the exact map, low over the data and growing away from it. Averaged over the plane, the total variance is off by 0.70 for the diagonal (too large), 0.20 for KFAC (too small), 0.09 for EKFAC and 0.17 for the dense blocks (too large)."
from matplotlib.colors import LinearSegmentedColormap, LogNorm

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
norm = LogNorm(
    min(t.min() for t in total.values()), max(t.max() for t in total.values())
)

widths = [1] * len(total) + [0.05]
fig, axes = plt.subplots(
    1, len(total) + 1, figsize=(7, 2.5), width_ratios=widths
)

for ax, (name, t) in zip(axes, total.items(), strict=False):
    image = ax.imshow(
        t, cmap=teal, norm=norm, origin="lower", extent=(-10, 10) * 2
    )
    ax.scatter(*x.T, s=0.5, color=grey)
    title = name if name == "exact" else f"{name}\nerror {error[name]:.2f}"
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])

fig.colorbar(image, cax=axes[-1], label="tr V(x)")
fig.tight_layout()
plt.show()

# %% [markdown]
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
    (nll + tau / 2 * theta.pow(2).sum()).backward()
    opt.step()

seg.eval()
seg_batches = [(x_seg[i : i + 16], y_seg[i : i + 16]) for i in range(0, 64, 16)]
seg_diag = hk.diagonal(seg, seg_batches, hk.Categorical(class_dim=1))

print(seg_diag.fisher, seg_diag.mc_samples)

# %% [markdown]
# Exact factors for 256 pixels and 3 classes would take 768 backward passes per batch, so `hk.diagonal` uses Monte Carlo factors, with 32 sampled labels per pixel.
# The posterior variance of each parameter is $1 / (d_i + \tau)$, with the same $\tau = 1$:

# %%
seg_params = {k: p.detach() for k, p in seg.named_parameters()}
variance = {
    k: (v.float() + tau).reciprocal()  # the sums are float64, the model float32
    for k, v in seg_diag.by_parameter().items()
}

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

# %% [markdown]
# This net is small enough for the dense Jacobian of all $3 \times 256$ logits, so we compare that with the sampled variance:

# %%
jac = jacrev(lambda p: functional_call(seg, p, (image,)))(seg_params)
J_seg = torch.cat([jac[k].reshape(3 * 256, -1) for k in seg_params], 1)
sigma2 = torch.cat([v.flatten() for v in variance.values()])
exact = (J_seg**2 @ sigma2).reshape(3, 16, 16)
sampled = logits.var(0)[0]

print(f"{(sampled - exact).norm() / exact.norm():.3f}")

# %% [markdown]
# With 500 samples, a variance estimate is off by about $\sqrt{2 / 500} \approx 0.06$.
# Here is the map next to the image:

# %%
#| code-fold: true
#| code-summary: "The plotting code"
#| fig-cap: "The logit variance, summed over the classes, is largest on and around the noise patch."
fig, axes = plt.subplots(1, 2, figsize=(7, 2.5))
panels = [
    (image[0].permute(1, 2, 0).sigmoid(), "image"),
    (variance_map, "logit variance"),
]

for ax, (panel, title) in zip(axes, panels, strict=True):
    ax.imshow(panel.numpy(), cmap=teal)  # the image is RGB and ignores it
    ax.set_title(title, fontsize=10)
    ax.axis("off")

fig.tight_layout()
plt.show()

# %% [markdown]
# For class probabilities per pixel, average the softmax of the sampled logits, or apply the probit pixel by pixel with each pixel's logit variances.
#
# For a regression net with a Gaussian likelihood, say a diffusion model's denoiser, the same map is the variance of each output pixel under the posterior, and adding $\sigma^2$ gives the predictive variance.
#
# ::: {.callout-tip}
# For an LLM, $N$ is the number of sequences, since `total_weight` counts sequences, while each sequence's terms already sum over its tokens: the precision is still $N \bar G + \tau I$.
# `torch.func.jvp` needs every op of the model to support forward-mode autograd; for a Hugging Face model, load it with `attn_implementation="eager"`.
# :::
#
# [**laplacekit**](https://laplacekit.org) builds these posteriors and predictives for you, and also tunes the prior precision.
