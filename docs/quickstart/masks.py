# %% [markdown]
# ---
# title: Masks and weights
# jupyter: python3
# ---
#
# Segmentation labels have void pixels (pixels whose label the loss ignores), and batches of sequences have padding. Neither should contribute to the GGN.
# A mask $m_{n,t}$ marks the positions $t$ of example $n$ that count, 1 to keep and 0 to drop.
# KFAC's $A$ then sums over the kept positions only and averages over their number $T_n$ (here with expand, see [KFAC](kfac.py)):
#
# $$
# A = \sum_n \frac{1}{T_n} \sum_t m_{n,t}\, x_{n,t} x_{n,t}^\top , \qquad
# T_n = \sum_t m_{n,t} .
# $$
#
# $G$ and the diagonal drop the masked positions too, with one exception for masks on the output, below.
# We start with a small segmentation model: a 3x3 convolution and a 1x1 head, mapping images `[N, 3, H, W]` to logits `[N, C, H, W]`, with the label 255 marking void pixels.

# %%
import torch
import torch.nn.functional as F
from torch import nn

import hessiankit as hk

torch.manual_seed(0)
seg = (
    nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 4, 1))
    .double()
    .eval()
)
x = torch.randn(6, 3, 8, 8, dtype=torch.float64)
y = torch.randint(0, 4, (6, 8, 8))
y[:, :2] = 255  # the top two rows are void
y[5] = 255  # and image 5 is void everywhere

keep = (y != 255).unsqueeze(1)  # [N, 1, H, W]: the class axis as a singleton


def factors(f):
    return hk.categorical(f, kind="exact", class_dim=1, grouping="columns")


result = hk.compute(
    seg, None, x, factors, layers=["0", "2"], kfac="expand", output_mask=keep
)
print(result.kron["2"].total_weight)

# %% [markdown]
# `output_mask` is a boolean mask over the output's positions, here the pixels.
# It has one axis per axis of the logits, with size 1 on the class axis: `[N, 1, H, W]` here, and `[N, T, 1]` for logits `[N, T, C]`.
# `hk.compute` raises for a mask without that size-1 axis, since the shapes alone can't tell it which axis holds the classes when two axes have the same size.
#
# The mask zeroes the output factors at void pixels, so nothing is backpropagated from them.
# Both layers here have one position per output pixel, so a void pixel is also left out of the count: it adds nothing to their $A$ or to its image's number of positions $T_n$.
# Image 5 has no pixel left, so it drops out, and `total_weight` is 5.
#
# The mask doesn't zero the output gradients of the layers, though.
# A void pixel has no loss, but if a later layer mixed neighbouring pixels (a second 3x3 convolution, say), a layer's output at a void pixel would still feed the labelled pixels next to it, and dropping its output gradient would drop real terms of the GGN.
# So $G$ and the diagonal are those of the loss over the labelled pixels.
#
# For the 1x1 head this is the same as running a linear layer on the kept pixels alone:

# %%
head = nn.Linear(8, 4).double()
head.weight.data = seg[2].weight.data.reshape(4, 8)
head.bias.data = seg[2].bias.data

with torch.no_grad():
    features = seg[1](seg[0](x)).flatten(2).transpose(1, 2)  # [N, H * W, 8]


def token_factors(f):
    return hk.categorical(f, kind="exact", grouping="columns")


alone = hk.Result()
for n in range(5):
    pixels = features[n, keep[n].flatten()][None]  # [1, kept pixels, 8]
    alone = alone + hk.compute(
        nn.Sequential(head).eval(),
        None,
        pixels,
        token_factors,
        layers=["0"],
        kfac="expand",
    )

print(torch.allclose(alone.kron["0"].a, result.kron["2"].a))
print(torch.allclose(alone.kron["0"].g, result.kron["2"].g))

# %% [markdown]
# ## Padded sequences
#
# A batch of sequences of different lengths is padded to the longest.
# The mask marks the real tokens, and it is again an `output_mask` with one position per token:

# %%
torch.manual_seed(0)
lm = (
    nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 5)).double().eval()
)
lengths = torch.tensor([12, 3, 7, 12, 1])
tokens = torch.randn(5, 12, 8, dtype=torch.float64)  # [N, T, D]
real = torch.arange(12) < lengths[:, None]  # [N, T]
tokens[~real] = 2 * torch.randn(8, dtype=torch.float64)  # one pad embedding
real = real[..., None]  # [N, T, 1], like logits [N, T, C]


def lm_factors(f):
    return hk.categorical(f, kind="exact", grouping="columns")


padded = hk.compute(
    lm,
    None,
    tokens,
    lm_factors,
    layers=["0", "2"],
    kfac="reduce",
    output_mask=real,
)

# %% [markdown]
# A masked position contributes nothing to $A$, to $G$, to the number of positions $T_n$ that expand divides by and reduce averages over, or to `total_weight`.
# So the padded batch gives the same $A$ and $G$ as the sequences run one by one without padding:

# %%
unpadded = hk.Result()
for n in range(5):
    seq = tokens[n : n + 1, : lengths[n]]
    unpadded = unpadded + hk.compute(
        lm, None, seq, lm_factors, layers=["0", "2"], kfac="reduce"
    )

for name in ["0", "2"]:
    p, u = padded.kron[name], unpadded.kron[name]
    print(name, torch.allclose(p.a, u.a), torch.allclose(p.g, u.g))

# %% [markdown]
# Without the mask, the 25 pad tokens count as tokens.
# They all carry the same pad embedding, so they add one large rank-one term to $A$.
# We compare the first layer's $A / W$ with and without the mask, with expand as in the equation at the top:

# %%
with_mask, without = (
    hk.compute(
        lm, None, tokens, lm_factors, layers=["0"], kfac="expand", **mask
    ).kron["0"]
    for mask in ({"output_mask": real}, {})
)
a_mask = with_mask.a / with_mask.total_weight
a_all = without.a / without.total_weight

change = torch.linalg.norm(a_all - a_mask) / torch.linalg.norm(a_mask)
print(f"relative change {change:.2f}")

# %%
#| code-fold: true
#| code-summary: "The plotting code"
#| fig-cap: "The mask keeps 35 of the 60 token positions; without it, the pad embedding adds one strong pattern across $A$."
import matplotlib.pyplot as plt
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
signed = LinearSegmentedColormap.from_list(
    "signed", ["#C2410C", "#F3F4F6", "#0F766E"]
)
teal = LinearSegmentedColormap.from_list(
    "teal", ["#F3F4F6", "#0F766E", "#134E4A"]
)

panels = {
    "A with mask": a_mask,
    f"without (change {change:.2f})": a_all,
    "without − with": a_all - a_mask,
}
vmax = max(m.abs().max().item() for m in panels.values())
fig, axes = plt.subplots(
    1, 5, figsize=(7, 2.5), width_ratios=[1.6, 1, 1, 1, 0.05]
)

axes[0].imshow(real[..., 0], cmap=teal, vmin=0, vmax=1.4)
axes[0].set_title("positions that count", fontsize=10)
axes[0].set_xlabel("token t")
axes[0].set_ylabel("sequence n")
axes[0].set_xticks([])
axes[0].set_yticks([])

for ax, (title, m) in zip(axes[1:], panels.items(), strict=False):
    image = ax.imshow(m, cmap=signed, vmin=-vmax, vmax=vmax)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])

fig.colorbar(image, cax=axes[-1])
fig.tight_layout()
plt.show()

# %% [markdown]
# This holds for the token model because its tokens don't interact.
# Where they do, as in attention, a token without a loss can still change the kept ones, and `output_mask` keeps its output gradients in $G$ and the diagonal, as for the void pixels above.
# Padding should be removed entirely, so we pass it in `masks`, which gives a layer its own mask. A position masked there adds nothing to the layer's $A$, $G$, diagonal or $T_n$, and its output gradients are zeroed too.
# `hk.kfac`'s `position_mask=` does this for every layer with as many positions as the attention mask.
#
# ## Weights
#
# `weights` is a nonnegative tensor `[N]`, one weight per example.
# A weight $k$ gives the same result as repeating the example $k$ times:

# %%
w = torch.tensor([2.0, 0.0, 1.0, 3.0, 1.0], dtype=torch.float64)
weighted = hk.compute(
    lm, None, tokens, lm_factors, layers=["2"], kfac="expand", weights=w
)

repeated = torch.repeat_interleave(
    torch.arange(5), w.long()
)  # [0, 0, 2, 3, 3, 3, 4]
copies = hk.compute(
    lm, None, tokens[repeated], lm_factors, layers=["2"], kfac="expand"
)

print(torch.allclose(weighted.kron["2"].g, copies.kron["2"].g))
print(weighted.kron["2"].total_weight, copies.kron["2"].total_weight)

# %% [markdown]
# `total_weight` is the sum of the weights of the examples included (those with at least one unmasked position), so dividing by it still gives the per-example average.
# Weights and masks can be combined, and both work with the diagonal (`diagonal=True`).
#
# ::: {.callout-note collapse="true" title="The math"}
# With mask $m_{n,t} \in \{0, 1\}$, weight $w_n$ and $T_n = \sum_t m_{n,t}$, expand is
#
# $$
# A = \sum_n \frac{w_n}{T_n} \sum_t m_{n,t}\, x_{n,t} x_{n,t}^\top , \qquad
# G = \sum_n w_n \sum_t m_{n,t} \sum_e d_{n,t,e}\, d_{n,t,e}^\top ,
# $$
#
# reduce averages $x_{n,t}$ over the unmasked positions into $\bar x_n$ and sums $m_{n,t} d_{n,t,e}$ over $t$ before the outer product, and the diagonal is $\sum_n w_n \sum_e s_{n,e} \big(\sum_t m_{n,t}\, d_{n,t,e} x_{n,t}^\top\big)^2$.
# An example with $T_n = 0$ gets $w_n = 0$, and $W = \sum_n w_n$.
# In $G$ and the diagonal, $m_{n,t}$ comes from `masks` only; where a layer's mask comes from `output_mask`, $m_{n,t}$ is 1 there.
# The [conventions](../conventions.qmd) page has all the formulas in one place.
# :::
#
# ## Layers with other positions
#
# A layer that downsamples has fewer positions than the output.
# The output mask can't say which of them to keep, so `hk.compute` raises:


# %%
class UNetish(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Conv2d(3, 8, 3, stride=2, padding=1)
        self.head = nn.Conv2d(8, 4, 1)

    def forward(self, x):
        h = F.interpolate(torch.relu(self.down(x)), scale_factor=2.0)

        return self.head(h)


unet = UNetish().double().eval()

try:
    hk.compute(
        unet,
        None,
        x,
        factors,
        layers=["down", "head"],
        kfac="expand",
        output_mask=keep,
    )
except hk.FactorError as error:
    print(error)

# %% [markdown]
# `masks` gives a layer its own mask, `[N, T]` at its positions, which takes precedence over the output mask for that layer.
# We decide which of the 4x4 positions of `down` to keep.
# Here we keep a position when any pixel of its 2x2 block is kept:

# %%
down_keep = F.max_pool2d(keep.double(), 2).flatten(1).bool()  # [N, 16]

result = hk.compute(
    unet,
    None,
    x,
    factors,
    layers=["down", "head"],
    kfac="expand",
    output_mask=keep,
    masks={"down": down_keep},
)
print(result.kron["down"].total_weight, result.kron["head"].total_weight)
