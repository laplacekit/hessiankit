# %% [markdown]
# ---
# title: Output factors
# jupyter: python3
# ---
#
# **hessiankit** doesn't take the loss.
# It takes output factors instead: vectors at the model's output whose outer products sum to the Hessian of the loss in the output.
# Backpropagating each factor through the model then gives the GGN.
#
# Let's take a 3-class classifier with four examples.

# %%
import torch

import hessiankit as hk

torch.manual_seed(0)
f = torch.randn(4, 3, dtype=torch.float64)  # logits [N, C]

fac = hk.categorical(f, kind="exact")
print(fac.num, tuple(fac.vectors.shape))

# %% [markdown]
# That's three factors for each example, one per class, stacked in front of the logits' shape.
# Their outer products sum to the Hessian of the cross-entropy in the logits, and `dense()` gives that sum, `[N, K, K]` with $K$ the size of one output.
# We can check it against `torch.func.hessian`:


# %%
def nll(fi, yi):
    return torch.nn.functional.cross_entropy(fi, yi, reduction="sum")


y = torch.tensor([0, 2, 1, 1])
H = torch.func.vmap(torch.func.hessian(nll))(f, y)  # [N, C, C]

print(torch.allclose(fac.dense(), H))

# %% [markdown]
# ::: {.callout-note collapse="true" title="The math"}
# Write the negative log-likelihood of one example as $L(f)$, with $f$ the model's output, and $H = \nabla_f^2 L$.
# Output factors are vectors $v_1, \dots, v_E$ with
#
# $$
# H = \sum_{e=1}^{E} v_e v_e^\top .
# $$
#
# For the softmax with probabilities $p$, $H = \operatorname{diag}(p) - p p^\top$, and the factors are $v_c = \sqrt{p_c}\,(e_c - p)$.
# The GGN of a parameter block $\theta$ is $J^\top H J$ with $J = \partial f / \partial \theta$, so
#
# $$
# J^\top H J = \sum_e (J^\top v_e)(J^\top v_e)^\top ,
# $$
#
# and each $J^\top v_e$ is one backward pass.
# The MC Fisher replaces $H$ by $(e_{\tilde y} - p)(e_{\tilde y} - p)^\top$ with $\tilde y \sim p$, whose mean is $H$.
# The empirical Fisher uses the observed $y$ instead, which gives the outer product of the gradient.
# :::
#
# ## Three kinds
#
# `kind="exact"` gives the Hessian.
# `kind="mc"` draws labels from the model and gives the MC Fisher, one factor per draw.
# `kind="empirical"` uses the targets and gives the empirical Fisher, one factor per example.

# %%
gen = torch.Generator().manual_seed(0)
mc = hk.categorical(f, kind="mc", generator=gen, mc_samples=10_000)
emp = hk.categorical(f, kind="empirical", targets=y)

print(mc.num, emp.num)

print(torch.linalg.norm(mc.dense() - H) / torch.linalg.norm(H))

# %% [markdown]
# The MC estimate is unbiased, so with more samples it gets closer to the exact Hessian.
# Pass a generator to get the same draws every time.
# `hk.bernoulli` and `hk.gaussian` take the same `kind`, `targets`, `generator` and `mc_samples`.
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
# The reductions handle padding tokens and void pixels; [Masks and weights](masks.py) shows how.

# %%
seq = torch.randn(4, 3, 10, dtype=torch.float64)  # [N, C, T]

full = hk.categorical(seq, kind="exact", class_dim=1)
cols = hk.categorical(seq, kind="exact", class_dim=1, grouping="columns")
print(full.num, cols.num)

# %% [markdown]
# ## Your own likelihood
#
# For any other likelihood, compute its Hessian in the output and pass it to `hk.from_dense`.
# Here is the Student-t with $\nu = 3$ degrees of freedom.
# Its Hessian is negative for large residuals, so some factors carry the sign $-1$:

# %%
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
#
# ## Likelihood objects
#
# The helpers above take the output and the targets as they are.
# A segmentation target, though, often marks void pixels with the label 255, and a language model's targets mark padding with -100.
# `hk.Categorical`, `hk.Bernoulli`, `hk.Gaussian` and `hk.FromHessian` wrap the helpers and say which axes of the output form one event.
# Give `Categorical` the void label as `ignore_index`, and it builds the output mask that `compute` takes and zeroes the factors at void pixels:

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
# For a likelihood of your own, `hk.FromHessian` takes a function of the output and the targets that returns its Hessian, like the `H_t` we passed to `hk.from_dense` above, and gives the exact factors.
#
# ## Any loss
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
# With `fisher="empirical"`, `FromLoss` gives the loss gradient, which has no signs, and `hk.kfac` takes it.
# We can also use the Fisher, which is positive semidefinite.
# For the Student-t it is $(\nu + 1) / ((\nu + 3) \sigma^2)$ on the diagonal, here with $\sigma = 1$, and `hk.FromHessian` takes it:

# %%
print(hk.FromLoss(student_t).factors(mean, target, fisher="exact").signs)


def student_t_fisher(f, y):
    return torch.diag_embed(torch.full_like(f, (nu + 1) / (nu + 3)))


fisher_t = hk.FromHessian(student_t_fisher)
print(fisher_t.factors(mean, target, fisher="exact").signs)
