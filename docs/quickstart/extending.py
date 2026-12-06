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
# `init` gives a layer's zero state, `update` adds one capture `c` to it, and `merge` adds the sums of two batches.
# The capture holds the layer's inputs `c.x` as `[N, T, G, D_in + 1]`, the bias column of ones last, and the output gradients `c.d` for one output factor as `[N, T, D_out]`.
# `N` counts the examples, `T` their positions (tokens, pixels), `G` the groups of a grouped convolution.
# The einsum is then each example's gradient of the layer's weight and bias, summed over the positions.
# Masks and weights are already applied where they belong: a deleted position is zero in `c.x` and `c.d`, and `c.weight` is 0 for an example that doesn't count.
# `requires` says what the reduction needs from the output factors; with the defaults, ours accepts negative signs, as the diagonal does.
#
# ::: {.callout-note}
# A state is a value. `update` and `merge` return a new one and never change their arguments: `block + ...`, not `block += ...`.
# And `init` may get a `layer.device` that is `meta`: `hk.plan` and `hk.estimate` call it once per layer before the first batch, to size the states without allocating them.
# An `init` that needs data fails there, which only leaves the plan's memory unknown, so `hk.estimate` goes on.
# :::
#
# Before we trust it, we check it.
# `check_reduction` runs it on one batch and tests the laws every reduction must keep: `init` is the zero of `merge`, the batch split in two or three parts and merged gives the whole (three parts grouped either way), a weight 2 counts the example twice, and float32 agrees with float64.
# Our reduction takes negative signs, so the laws are checked again with the factors of an indefinite output Hessian.
# With `reference=`, it also compares each layer's result with a function of the dense GGN block that `torch.func` computes, without any hooks.
# `reference(block, layer)` gets the block and the layer's `hk.Layer`, with its sizes.
# Our reduction computes the block itself, so the reference returns the block unchanged:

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
    DenseBlock(),
    model,
    batches[0],
    hk.Categorical(),
    reference=lambda b, layer: b,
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
        reference=lambda b, layer: b,
    )
except AssertionError as error:
    print(error)

# %% [markdown]
# Only the reference catches it.
# The laws check only how states compose, and `Interleaved` composes as well as `DenseBlock` does.
# The same goes for a reduction that ignores the signs, one that is off by a constant factor, one that adds a per-batch term on every output factor instead of once per batch, and one that uses the first group of a grouped convolution for all of them.
# So we give `reference` whenever an exact answer exists.
#
# `Interleaved`'s order is the natural one, though: each example's gradient as a matrix `[G, D_out / G, D_in + 1]`, row by row, the bias last in each row.
# `matrix_order(layer)` reorders the block into it:

# %%
from hessiankit.testing import matrix_order


def in_matrix_order(b, layer):
    p = matrix_order(layer)
    return b[p][:, p]


check_reduction(
    Interleaved(),
    model,
    batches[0],
    hk.Categorical(),
    reference=in_matrix_order,
)
print("passed")

# %% [markdown]
# Now we run it over the data.
# `hk.estimate` gives our reduction the front door's defaults: the layers, exact or Monte Carlo factors, the masks, and a seeded generator.
# `hk.plan` shows them first, and how much memory the blocks take:

# %%
print(
    hk.plan(
        model, batches[0], hk.Categorical(), reductions={"block": DenseBlock()}
    )
)

result = hk.estimate(model, batches, hk.Categorical(), {"block": DenseBlock()})
block = result.extra["block"]["3"]
print(block.shape)

# %% [markdown]
# The states of a reduction we name go to `result.extra[name]`, one per layer; the names `"diagonal"`, `"kron"`, `"ekfac"` and `"dense"` are kept for `hk.Diagonal`, `hk.KFAC`, `hk.EKFAC` and `hk.Dense`, whose states fill `result.diagonal`, `result.kron`, `result.ekfac` and `result.dense`.
# Both can run in the same pass, and the diagonal of our block is the diagonal:

# %%
both = hk.estimate(
    model,
    batches,
    hk.Categorical(),
    {"block": DenseBlock(), "diagonal": hk.Diagonal()},
)
for name, block in both.extra["block"].items():
    print(name, torch.allclose(block.diagonal(), both.diagonal[name].flat()))

# %% [markdown]
# Results add with `+`, through each reduction's `merge`, so `hk.compute` on batches we loop over ourselves works the same way.
#
# A variation keeps less of the block: one block per output unit, its row of the weight and its bias, `[D_out, D_in + 1, D_in + 1]`.
# In the gradient matrix that is one row, so we skip the reordering, and the reference is the diagonal blocks of the block in matrix order:


# %%
@dataclass(frozen=True)
class UnitWise(DenseBlock):
    def init(self, layer):
        k = layer.d_in + layer.has_bias
        return torch.zeros(
            layer.d_out, k, k, dtype=layer.dtype, device=layer.device
        )

    def update(self, blocks, c):
        d = c.d.unflatten(-1, (c.layer.groups, -1))
        # One row of the gradient matrix per unit: [N, D_out, D_in + 1]
        g = torch.einsum("ntgo,ntgi->ngoi", d, c.x).flatten(1, 2)
        return blocks + torch.einsum("n,noi,noj->oij", c.weight * c.sign, g, g)


def unit_blocks(b, layer):
    k = layer.d_in + layer.has_bias
    b = in_matrix_order(b, layer).reshape(layer.d_out, k, layer.d_out, k)
    return b.diagonal(dim1=0, dim2=2).movedim(-1, 0)


check_reduction(
    UnitWise(), model, batches[0], hk.Categorical(), reference=unit_blocks
)
print("passed")

# %% [markdown]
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
# EKFAC is one, and it is built in: `hk.EKFAC` is a reduction that holds KFAC's eigenbases from a first pass, and `hk.ekfac` runs both passes with the same choices (see [KFAC](kfac.py#ekfac)).
# Here we write another one, KFOC: the Kronecker product $G \otimes A$ closest to the GGN block in Frobenius norm.
# The closest pair is the top singular pair of a rearrangement $R$ of the block, which we find by power iteration, one pass over the data per step.
# A step needs $R \operatorname{vec}(A)$ and $R^\top \operatorname{vec}(G)$, and both are sums over the examples, so a step is a reduction that takes the current pair as a field, and the loop is ours (see the math below).
# A grouped convolution gets one pair per group, so we keep every factor as `[groups, ., .]`, and we cast the fields to the dtype and device that `c.x` and `c.d` arrive in:


# %%
@dataclass(frozen=True)
class KFOCStep:
    factors: dict  # layer -> (G, A), each [groups, ., .]: the current pair
    requires = hk.Requirements()

    def init(self, layer):
        g, a = self.factors[layer.name]
        zeros = {"dtype": layer.dtype, "device": layer.device}
        return torch.zeros(g.shape, **zeros), torch.zeros(a.shape, **zeros)

    def update(self, state, c):
        g, a = (f.to(c.x) for f in self.factors[c.layer.name])
        d = c.d.unflatten(-1, (c.layer.groups, -1))
        grads = torch.einsum("ntgo,ntgi->ngoi", d, c.x)
        w = c.weight * c.sign
        # R vec(A) and Rᵀ vec(G), group by group
        ra = torch.einsum("n,ngoi,gij,ngpj->gop", w, grads, a, grads)
        rg = torch.einsum("n,ngoi,gop,ngpj->gij", w, grads, g, grads)
        return state[0] + ra, state[1] + rg

    def merge(self, x, y):
        return x[0] + y[0], x[1] + y[1]


# %% [markdown]
# We start from KFAC's factors, on a small net with a grouped convolution, each group's factor scaled to norm 1:

# %%
cnn = nn.Sequential(
    nn.Conv2d(2, 4, 3, padding=1, groups=2),
    nn.Tanh(),
    nn.Flatten(),
    nn.Linear(4 * 4 * 4, 3),
).double()
data = [
    (torch.randn(16, 2, 4, 4, dtype=torch.float64), torch.randint(0, 3, (16,)))
    for _ in range(4)
]
lik = hk.Categorical()
kron = hk.kfac(cnn.eval(), data, lik, fisher="exact").kron


def stacked(f):  # [groups, ., .]; a layer without groups has one
    return f.reshape(-1, *f.shape[-2:])


def unit(f):  # each group's factor with Frobenius norm 1
    return f / torch.linalg.matrix_norm(f)[:, None, None]


factors = {n: (unit(stacked(k.g)), unit(stacked(k.a))) for n, k in kron.items()}

# %% [markdown]
# The reference for one step is the same contraction of the dense block, group by group:


# %%
def contractions(b, layer):
    g, a = factors[layer.name]
    groups, m, k = len(g), g.shape[-1], a.shape[-1]
    b = in_matrix_order(b, layer).reshape(groups, m, k, groups, m, k)
    b = b.diagonal(dim1=0, dim2=3).movedim(-1, 0)  # each group's own block
    ra = torch.einsum("goipj,gij->gop", b, a)
    rg = torch.einsum("goipj,gop->gij", b, g)
    return torch.cat([ra.flatten(), rg.flatten()])


check_reduction(
    KFOCStep(factors),
    cnn,
    data[0],
    lik,
    reference=contractions,
    view=lambda s: torch.cat([s[0].flatten(), s[1].flatten()]),
)
print("passed")

# %% [markdown]
# The state is a pair, so `view` flattens it into what `contractions` gives.
#
# For the whole loop, we want the answer itself: the top singular pair of each group's $R$, by `torch.linalg.svd` of the dense block summed over the data.
# `matrix_order` takes an `hk.Layer`, which we build from the module:

# %%
from hessiankit.testing import dense_ggn


def layer_of(name):
    m = cnn.get_submodule(name)
    return hk.Layer(
        name,
        m,
        tuple(m.weight.shape),
        d_in=m.weight[0].numel(),
        d_out=len(m.weight),
        groups=getattr(m, "groups", 1),
        has_bias=True,
        dtype=torch.float64,
        device=torch.device("cpu"),
    )


blocks = {n: 0 for n in kron}
for x, y in data:
    b = dense_ggn(
        cnn,
        None,
        x,
        lambda f, y=y: lik.factors(f, y, fisher="exact"),
        layers=list(kron),
    )
    blocks = {n: blocks[n] + in_matrix_order(b[n], layer_of(n)) for n in b}


def nearest(name):
    """The block-diagonal sum of each group's closest Kronecker product."""

    g, a = factors[name]
    groups, m, k = len(g), g.shape[-1], a.shape[-1]
    out = []
    for i in range(groups):
        own = slice(i * m * k, (i + 1) * m * k)
        r = blocks[name][own, own].reshape(m, k, m, k).permute(0, 2, 1, 3)
        u, s, vh = torch.linalg.svd(r.reshape(m * m, k * k))
        out.append(s[0] * torch.kron(u[:, 0].view(m, m), vh[0].view(k, k)))
    return torch.block_diag(*out)


best = {n: nearest(n) for n in kron}

# %% [markdown]
# Now the loop.
# Each pass gives $R \operatorname{vec}(A)$ and $R^\top \operatorname{vec}(G)$ for the current pair, and with them its scale $\sigma = \langle G, R \operatorname{vec}(A) \rangle$.
# We print how far $\sigma\, G \otimes A$ is from the SVD's answer, then normalize for the next pass:


# %%
def kron_blocks(g, a, scale):
    pairs = zip(scale, g, a, strict=True)
    return torch.block_diag(*[s * torch.kron(gi, ai) for s, gi, ai in pairs])


def distance(x, y):
    return (torch.linalg.norm(x - y) / torch.linalg.norm(y)).item()


for step in range(6):
    sums = hk.estimate(
        cnn, data, lik, {"kfoc": KFOCStep(factors)}, fisher="exact"
    ).extra["kfoc"]
    kfoc = {}
    for n, (ra, _) in sums.items():
        g, a = factors[n]
        kfoc[n] = kron_blocks(g, a, (ra * g).sum((-2, -1)))
    print(step, {n: f"{distance(kfoc[n], best[n]):.0e}" for n in kfoc})
    factors = {n: (unit(ra), unit(rg)) for n, (ra, rg) in sums.items()}

# %% [markdown]
# The head converges in a couple of passes, the convolution more slowly, since the second singular value of its $R$ is closer to the first.
# Against the exact block, KFOC is closer than KFAC, as it is by construction:

# %%
for n, k in kron.items():
    ones = torch.ones(len(stacked(k.g)), dtype=torch.float64)
    kfac_n = kron_blocks(stacked(k.g), stacked(k.a), ones / k.total_weight)
    print(
        f"layer {n}: KFAC {distance(kfac_n, blocks[n]):.3f}, "
        f"KFOC {distance(kfoc[n], blocks[n]):.3f}"
    )

# %% [markdown]
# For the convolution both errors include the blocks between groups, which neither keeps.
#
# ::: {.callout-note collapse="true" title="The math"}
# Write a layer's block, summed over the data, as $B = \sum_k c_k \operatorname{vec}(g_k) \operatorname{vec}(g_k)^\top$, with $k$ running over the pairs $(n, e)$ of example and output factor, $c_k = w_n s_{n,e}$, and $g_k$ the gradient matrix `[D_out, D_in + 1]`, flattened row by row.
# Rearranging $B$ into $R$, with $R_{(o,o'),(i,i')} = B_{(o,i),(o',i')}$, turns a Kronecker product into an outer product, so
#
# $$
# \lVert B - G \otimes A \rVert_F = \lVert R - \operatorname{vec}(G) \operatorname{vec}(A)^\top \rVert_F ,
# $$
#
# and the closest $G \otimes A$ is $\sigma_1\, U_1 \otimes V_1$, from the top singular pair of $R$ (Van Loan and Pitsianis, 1993).
# The two products power iteration needs are sums over the data,
#
# $$
# R \operatorname{vec}(A) = \sum_k c_k\, g_k A g_k^\top , \qquad
# R^\top \operatorname{vec}(G) = \sum_k c_k\, g_k^\top G g_k ,
# $$
#
# which is what `update` adds.
# For a grouped convolution, the same holds for each group's own block.
# :::
#
# Both passes of a method like this must see the same output Hessian: the same `fisher=`, and with Monte Carlo the same `mc_samples=` and the same draws.
# The defaults differ between calls: `hk.MC_SAMPLES` takes 4 samples for `hk.kfac` and 32 for `hk.estimate`.
# With `generator=None`, every call seeds a new generator with 0, so every pass draws the same labels; one generator passed to every call goes on drawing new ones, unless we save its state with `get_state()` and restore it before each pass, as `hk.ekfac` does.
#
# Apart from `hk.ekfac`'s two passes, the library makes one pass per call: a method with more passes, or power iterations as here, is our loop with the previous result passed in.
