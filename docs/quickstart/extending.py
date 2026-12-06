# %% [markdown]
# ---
# title: Your own approximation
# jupyter: python3
# ---
#
# The diagonal and KFAC are two *reductions* of the same capture: for every layer and every output factor, **hessiankit** hands each reduction the layer's inputs and output gradients, and the reduction adds them to a running sum.
# A new approximation is a new reduction, written the way `hk.Diagonal` and `hk.KFAC` are.
# Here we write the exact GGN block of each layer.

# %%
from dataclasses import dataclass

import torch
from torch import nn

import hessiankit as hk


@dataclass(frozen=True)
class DenseBlock:
    requires = hk.Requirements()

    def init(self, layer):
        p = layer.num_parameters  # entries of the weight and the bias
        return torch.zeros(p, p, dtype=layer.dtype, device=layer.device)

    def update(self, block, c):
        d = c.d.unflatten(-1, (c.layer.groups, -1))  # [N, T, G, D_out / G]
        g = torch.einsum("ntgo,ntgi->ngoi", d, c.x).flatten(1, 2)
        if c.layer.has_bias:  # weight first, then bias, as LayerDiagonal.flat()
            g = torch.cat([g[..., :-1].flatten(1), g[..., -1]], 1)
        else:
            g = g.flatten(1)
        return block + torch.einsum("n,ni,nj->ij", c.weight * c.sign, g, g)

    def merge(self, a, b):
        return a + b


# %% [markdown]
# `init` gives the zero of a layer, `update` adds one capture `c` to it, and `merge` adds the sums of two batches.
# The capture holds the layer's inputs `c.x` as `[N, T, G, D_in + 1]`, the bias column of ones last, and the output gradients `c.d` for one output factor as `[N, T, D_out]`.
# `N` counts the examples, `T` their positions (tokens, pixels), `G` the groups of a grouped convolution.
# The einsum is then each example's gradient of the layer's weight and bias, summed over the positions.
# Masks and weights are already applied where they belong: a deleted position is zero in `c.x` and `c.d`, and `c.weight` is 0 for an example that doesn't count.
# `requires` says what the reduction needs; ours takes every output factor, as the diagonal does.
#
# Before we trust it, we check it.
# `check_reduction` runs it on one batch and tests the laws every reduction must keep: `init` is the zero of `merge`, the batch split in two or three parts and merged in either order gives the whole, a weight 2 counts the example twice, and float32 agrees with float64.
# Our reduction takes negative signs, so the laws are checked again with the factors of an indefinite Hessian.
# With `reference=`, it also compares each layer's result with a function of the dense GGN block that `torch.func` computes, without any hooks.
# Our reduction *is* the block:

# %%
from hessiankit.testing import check_reduction

torch.manual_seed(0)
model = nn.Sequential(
    nn.Conv2d(1, 4, 3, padding=1),
    nn.ReLU(),
    nn.Flatten(),
    nn.Linear(4 * 6 * 6, 3),
).eval()
batches = [
    (torch.randn(16, 1, 6, 6), torch.randint(0, 3, (16,))) for _ in range(4)
]

check_reduction(
    DenseBlock(), model, batches[0], hk.Categorical(), reference=lambda b: b
)
print("passed")

# %% [markdown]
# If we forget to move the bias to the end, the parameters come in another order than the reference's, and the check says so:


# %%
@dataclass(frozen=True)
class Interleaved(DenseBlock):
    def update(self, block, c):
        d = c.d.unflatten(-1, (c.layer.groups, -1))
        g = torch.einsum("ntgo,ntgi->ngoi", d, c.x).flatten(1)  # bias inside
        return block + torch.einsum("n,ni,nj->ij", c.weight * c.sign, g, g)


try:
    check_reduction(
        Interleaved(),
        model,
        batches[0],
        hk.Categorical(),
        reference=lambda b: b,
    )
except AssertionError as error:
    print(error)

# %% [markdown]
# Now we run it over the data.
# `hk.estimate` gives our reduction the front door's defaults: the layers, exact or Monte Carlo factors, the masks, and a seeded generator.
# `hk.plan` shows them first, and how much memory the blocks take:

# %%
print(
    hk.plan(
        model, batches[0], hk.Categorical(), reductions={"dense": DenseBlock()}
    )
)

result = hk.estimate(model, batches, hk.Categorical(), {"dense": DenseBlock()})
block = result.extra["dense"]["3"]
print(block.shape)

# %% [markdown]
# The states of a reduction we name go to `result.extra[name]`, one per layer; the names `"diagonal"` and `"kron"` are kept for `hk.Diagonal` and `hk.KFAC`, whose states fill `result.diagonal` and `result.kron`.
# Both can run in the same pass, and the diagonal of our block is the diagonal:

# %%
both = hk.estimate(
    model,
    batches,
    hk.Categorical(),
    {"dense": DenseBlock(), "diagonal": hk.Diagonal()},
)
for name, block in both.extra["dense"].items():
    print(name, torch.allclose(block.diagonal(), both.diagonal[name].flat()))

# %% [markdown]
# Results add with `+`, through each reduction's `merge`, so `hk.compute` on batches we loop over ourselves works the same way.
#
# ::: {.callout-note collapse="true" title="The math"}
# For a layer with parameters $\theta$ (the weight, then the bias), example $n$ and output factor $v_{n,e}$ with sign $s_{n,e}$, the gradient of $v_{n,e}^\top f_n$ in $\theta$ is
#
# $$
# g_{n,e} = J_n^\top v_{n,e} = \operatorname{vec}\Big(\sum_t d_{n,t,e}\, x_{n,t}^\top\Big),
# $$
#
# with $x_{n,t}$ the input at position $t$ (a 1 appended for the bias) and $d_{n,t,e}$ the gradient at the output.
# Since $\sum_e s_{n,e} v_{n,e} v_{n,e}^\top = H_n$, the output Hessian, the block is
#
# $$
# \sum_n w_n \sum_e s_{n,e}\, g_{n,e} g_{n,e}^\top = \sum_n w_n J_n^\top H_n J_n ,
# $$
#
# the GGN block of the weighted loss summed over the batch.
# `update` adds the term of one $e$ for all $n$; summed over the factors and the batches, it is the block.
# :::
#
# ## Several passes
#
# Some approximations need a result first.
# EKFAC keeps KFAC's eigenvectors, $U_G$ and $U_A$, and replaces its eigenvalues by the GGN's own diagonal in that basis, which takes a second pass over the data.
# The reduction of the second pass takes the first pass's result as a field, and we write the loop:


# %%
@dataclass(frozen=True)
class EigenScales:
    bases: dict  # layer -> (U_G, U_A), from KFAC's factors
    requires = hk.Requirements()

    def init(self, layer):
        ug, ua = self.bases[layer.name]
        return torch.zeros(
            len(ug), len(ua), dtype=layer.dtype, device=layer.device
        )

    def update(self, scales, c):
        ug, ua = self.bases[c.layer.name]
        g = torch.einsum("nto,nti->noi", c.d, c.x[:, :, 0])  # one group
        g = ug.T @ g @ ua  # each example's gradient in the eigenbasis
        return scales + torch.einsum("n,noi->oi", c.weight * c.sign, g**2)

    def merge(self, a, b):
        return a + b


mlp = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 3)).double()
data = [
    (torch.randn(16, 6, dtype=torch.float64), torch.randint(0, 3, (16,)))
    for _ in range(4)
]

kfac = hk.kfac(mlp.eval(), data, hk.Categorical())
bases = {
    name: (
        torch.linalg.eigh(k.g).eigenvectors,
        torch.linalg.eigh(k.a).eigenvectors,
    )
    for name, k in kfac.kron.items()
}
second = hk.estimate(
    mlp,
    data,
    hk.Categorical(),
    {"scales": EigenScales(bases), "dense": DenseBlock()},
)

# %% [markdown]
# A change of basis keeps the trace, so the scales sum to the trace of the exact block, which KFAC's own eigenvalues don't:

# %%
k = kfac.kron["2"]
print("exact", second.extra["dense"]["2"].trace().item())
print("EKFAC", second.extra["scales"]["2"].sum().item())
print("KFAC ", (k.g.trace() * k.a.trace() / k.total_weight).item())

# %% [markdown]
# The library never loops over the data on its own: a method with more passes, or power iterations, is the same loop with the previous result passed in.
