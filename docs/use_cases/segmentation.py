# %% [markdown]
# ---
# title: Segmentation
# jupyter: python3
# ---
#
# A Laplace approximation on the decode head of a segmentation model gives an uncertainty for every pixel.
# **hessiankit** gives it the Hessian approximation; [From factors to predictions](../quickstart/predictions.py#a-per-pixel-variance-map) turns that into a per-pixel variance map.
# We take a tiny random SegFormer, built from a config, with the encoder frozen and label 255 for void pixels, whose label the loss ignores.

# %%
import torch
import torch.nn.functional as F
import transformers
from transformers import SegformerConfig, SegformerForSemanticSegmentation

import hessiankit as hk

transformers.logging.set_verbosity_error()
torch.manual_seed(0)

config = SegformerConfig(
    num_encoder_blocks=2,
    depths=[1, 1],
    sr_ratios=[2, 1],
    hidden_sizes=[8, 16],
    num_attention_heads=[1, 2],
    patch_sizes=[7, 3],
    strides=[4, 2],
    decoder_hidden_size=16,
    num_labels=4,
)
model = SegformerForSemanticSegmentation(config).eval()

for name, p in model.named_parameters():
    p.requires_grad_(name.startswith("decode_head"))


def batch(n=4):
    """Images [N, 3, 32, 32] and labels [N, 32, 32]; the top quarter is void."""

    y = torch.randint(0, 4, (n, 32, 32))
    y[:, :8] = 255
    return torch.randn(n, 3, 32, 32), y


def upsampled(m, x):
    """SegFormer's logits are at 1/4 of the image; we upsample them."""

    logits = m(pixel_values=x).logits
    return F.interpolate(logits, size=x.shape[-2:], mode="bilinear")


batches = [batch() for _ in range(4)]
likelihood = hk.Categorical(class_dim=1, ignore_index=255)

print(hk.plan(model, batches[0], likelihood, forward=upsampled))

# %% [markdown]
# `class_dim=1` says the classes are on axis 1 of `[N, 4, 32, 32]`, so the output has 1024 positions per image.
# Exact factors would take one backward pass per pixel and class, 4096 per batch, so the Fisher is Monte Carlo: four sampled labels per pixel, four backward passes per batch.
# `ignore_index=255` masks the void pixels in the output: their output factors are zero, so they add nothing to any $G$ or to the diagonal.
#
# The head's layers work at $8 \times 8$ or coarser, not at the $32 \times 32$ of the output, so a void pixel doesn't map to one of their positions.
# `plan` shows their mask as `examples with a kept output`: all their positions, in every image with at least one labelled pixel.
# Void pixels still add nothing to $G$ or the diagonal, and KFAC's $A$ uses only the positions where a layer's output gradient is nonzero, which leaves out the positions that feed void pixels alone.
# The `BatchNorm2d` of the head is in too, with one $2 \times 2$ $A$ per channel.

# %%
result = hk.kfac(model, batches, likelihood, forward=upsampled)

print(result.kron["decode_head.classifier"].total_weight)

# %% [markdown]
# We check that an image whose pixels are all void drops out.
# We set every label of the first image in each batch to 255, and the total weight goes from 16 images to 12:

# %%
void = [
    (x, y.clone().index_fill_(0, torch.tensor([0]), 255)) for x, y in batches
]
result = hk.kfac(model, void, likelihood, forward=upsampled)

print(result.kron["decode_head.classifier"].total_weight)

# %% [markdown]
# ## When to override
#
# - To set each layer's mask yourself, use `hk.compute` with `masks=`; see the next section.
# - Labels at the logits' resolution ($8 \times 8$, nearest) instead: drop the upsampling from `forward`, and the layers at $8 \times 8$ get the void mask exactly (`output` in the plan). The likelihood is then over the coarse labels.
# - For a diagonal posterior, take `hk.diagonal`: KFAC's diagonal can be far from the exact one on conv nets with upsampling ([Conventions](../conventions.qmd#kfac-on-convolutional-nets)).
# - `hk.kfac` and `hk.diagonal` take one backward pass per pixel and class when exact, 4096 per batch here, so both pick Monte Carlo, with 4 and 32 samples per pixel. Pass `fisher="exact"` if you can afford it.
#
# ### A mask per layer
#
# `hk.compute` takes a mask per layer with `masks=`.
# A position of the $8 \times 8$ grid should be kept when it feeds a labelled pixel through the upsampling, and the transpose of the upsampling tells us which ones do.
# `compute` takes the model as a function of its parameters, so `call` goes through `torch.func.functional_call`.
# We compare with the exact KFAC of `hk.kfac(..., fisher="exact")`, whose factors are grouped `"full"`:

# %%
head = ["decode_head.linear_fuse", "decode_head.classifier"]
x, y = batches[0]
keep = (y != 255)[:, None].float()  # [N, 1, 32, 32]


def up(z):
    return F.interpolate(z, size=(32, 32), mode="bilinear")


_, transpose = torch.func.vjp(up, torch.zeros(len(x), 1, 8, 8))
coarse = (transpose(keep)[0] > 0).flatten(1)  # [N, 64]


def call(params, x):
    out = torch.func.functional_call(model, params, (), {"pixel_values": x})
    return F.interpolate(out.logits, size=x.shape[-2:], mode="bilinear")


def factors(f):
    return hk.categorical(f, kind="exact", class_dim=1, grouping="full")


by_hand = hk.compute(
    model,
    None,
    x,
    factors,
    layers=head,
    call=call,
    kfac="expand",
    masks={name: coarse for name in head},
    output_mask=keep.bool(),  # [N, 1, 32, 32]: a singleton for the classes
    dtype=torch.float64,  # as hk.kfac uses
)
exact = hk.kfac(
    model, [batches[0]], likelihood, forward=upsampled, fisher="exact"
)

for name in head:
    ours, theirs = by_hand.kron[name], exact.kron[name]
    print(torch.allclose(ours.g, theirs.g), torch.allclose(ours.a, theirs.a))

# %% [markdown]
# Both factors match those of `hk.kfac`: its $A$ already leaves out the positions with a zero output gradient, here the top row of the $8 \times 8$ grid, which feeds void pixels alone.
#
# With the factors grouped `"columns"`, `compute` gives Curvlinops' exact KFAC instead: one factor per class, summed over the pixels.
# With bilinear upsampling, neighbouring pixels share positions of the $8 \times 8$ grid, so that $G$ keeps cross terms between pixels and differs from that of `hk.kfac`, which is the expectation of its Monte Carlo estimate.
