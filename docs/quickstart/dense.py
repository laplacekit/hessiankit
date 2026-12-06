# %% [markdown]
# ---
# title: Dense blocks
# jupyter: python3
# ---
#
# The diagonal, KFAC and EKFAC approximate the GGN block of each layer.
# For a small layer we can keep the block itself, and `hk.dense` gives it.
# Here for the last layer of an MLP:

# %%
import torch
from torch import nn

import hessiankit as hk

torch.manual_seed(0)
model = (
    nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 3)).double().eval()
)
batches = [
    (torch.randn(32, 6, dtype=torch.float64), torch.randint(0, 3, (32,)))
    for _ in range(4)
]
likelihood = hk.Categorical()

result = hk.dense(model, batches, likelihood, layers=["2"])

block = result.dense["2"]
print(block.matrix.shape, block.total_weight)

# %% [markdown]
# The layer has $3 \times (16 + 1) = 51$ parameters, so the block is `[51, 51]`, a sum over the batches with the total weight of the examples, like every other result.
# Its parameters come in the order of the gradient matrix `[D_out, D_in + 1]`, row by row: the weights of an output unit, then its bias.
# That is the order of KFAC's `[W, b]`, so we can compare the two entry by entry.
# The diagonal of the block is what `hk.diagonal` gives, and we can see how far KFAC's $G \otimes A$ is from the block:

# %%
diag = hk.diagonal(model, batches, likelihood, layers=["2"]).diagonal["2"]
wb = torch.cat([diag.weight, diag.bias[:, None]], 1)  # [D_out, D_in + 1]
print(torch.allclose(block.matrix.diagonal(), wb.flatten()))

k = hk.kfac(model, batches, likelihood, layers=["2"]).kron["2"]
kfac = torch.kron(k.g, k.a) / k.total_weight
print(torch.linalg.norm(kfac - block.matrix) / torch.linalg.norm(block.matrix))

# %% [markdown]
# With a prior $\mathcal{N}(0, \tau^{-1} I)$, the posterior precision of the layer is the block divided by its total weight, times the number of data points, plus $\tau$.
# We invert it directly:

# %%
tau = 1.0
n_data = block.total_weight
eye = torch.eye(len(block.matrix), dtype=torch.float64)

precision = n_data * block.matrix / block.total_weight + tau * eye
variance = torch.linalg.inv(precision).diagonal().reshape(wb.shape)
print(variance.shape)

# %% [markdown]
# ::: {.callout-note collapse="true" title="The math"}
# For a layer with input $x_{n,t}$ (a 1 appended for the bias) and output gradient $d_{n,t,e}$ at position $t$ of example $n$ along output factor $e$, with sign $s_{n,e}$, the gradient matrix is $g_{n,e} = \sum_t d_{n,t,e}\, x_{n,t}^\top$, and the block is
#
# $$
# B = \sum_n w_n \sum_e s_{n,e} \operatorname{vec}(g_{n,e}) \operatorname{vec}(g_{n,e})^\top = \sum_n w_n J_n^\top H_n J_n ,
# $$
#
# the GGN block of the weighted loss, summed over the data, with $\operatorname{vec}$ row by row.
# With $N$ data points and total weight $W$, the posterior precision is $N B / W + \tau I$.
# :::
#
# ## Memory
#
# A layer with $P$ parameters has a block of $P^2$ entries, which grows fast.
# `hk.plan` with `method="dense"` prints each layer's parameter count and the memory of the blocks before we compute any:

# %%
print(hk.plan(model, batches[0], likelihood, method="dense"))

# %% [markdown]
# Before it reads any data, `hk.dense` raises an error when the blocks have more than `hk.DENSE_MAX_ENTRIES` entries in all, $2^{27}$ (1 GiB in float64).
# With 2000 hidden units, the first layer alone has 14,000 parameters, and its block 196 million entries:

# %%
wide = nn.Sequential(nn.Linear(6, 2000), nn.ReLU(), nn.Linear(2000, 3))

try:
    hk.dense(wide, batches, likelihood)
except hk.ConfigurationError as error:
    print(error)

# %% [markdown]
# `layers=` picks the layers we can afford, the last one say, and the [Low-rank](low_rank.py) page keeps only the largest eigenvalues of each block.
# Like the diagonal, `hk.dense` takes the signed factors of a loss that isn't convex ([Any loss](any_loss.py)), and gives an indefinite block.
# For a grouped convolution, the block keeps the entries between the groups, which KFAC sets to zero.
