# %% [markdown]
# ---
# title: Segmentation
# jupyter: python3
# ---
#
# **laplacekit** puts a Laplace approximation on the decode head of a segmentation model and reads off an uncertainty for every pixel.
# We take a tiny random SegFormer, built from a config, with the encoder frozen and label 255 for void pixels.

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
# `class_dim=1` says the classes are on axis 1 of `[N, 4, 32, 32]`, so the output has 1024 positions per image and KFAC takes its expand form.
# `ignore_index=255` masks the void pixels in the output: their output factors are zero, so they add nothing to any $G$ or to the diagonal.
#
# The head's layers work at $8 \times 8$, not at the $32 \times 32$ of the output, so a void pixel doesn't map to one of their positions.
# The mask they get is `examples with a kept output`: all their positions, in every image with at least one labelled pixel.
# That leaves $G$ and the diagonal exact; only KFAC's $A$ also counts positions that feed void pixels alone.
# The `BatchNorm2d` of the head has no rule and is listed as uncovered.

# %%
result = hk.kfac(model, batches, likelihood, forward=upsampled)

print(result.kron["decode_head.classifier"].total_weight)

# %% [markdown]
# A check: an image whose pixels are all void should drop out.
# We void the first image of every batch, and the total weight goes from 16 images to 12:

# %%
void = [
    (x, y.clone().index_fill_(0, torch.tensor([0]), 255)) for x, y in batches
]
result = hk.kfac(model, void, likelihood, forward=upsampled)

print(result.kron["decode_head.classifier"].total_weight)

# %% [markdown]
# ## When to override
#
# - To keep the positions that feed only void pixels out of $A$ too, call `hk.compute` and give each layer its own mask with `masks=`. A position of the $8 \times 8$ grid should count when it feeds a labelled pixel through the upsampling, and the transpose of the upsampling tells us which ones do. `compute` takes the model as a function of its parameters, so `call` goes through `torch.func.functional_call`:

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
    return hk.categorical(f, kind="exact", class_dim=1, grouping="columns")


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
    dtype=torch.float64,  # as the front door
)
default = hk.kfac(model, [batches[0]], likelihood, forward=upsampled)

for name in head:
    ours, theirs = by_hand.kron[name], default.kron[name]
    print(torch.allclose(ours.g, theirs.g), torch.allclose(ours.a, theirs.a))

# %% [markdown]
# $G$ is the same as the front door's; only $A$ changed, and only a little, since just the top row of the $8 \times 8$ grid feeds void pixels alone.
#
# - Labels at the logits' resolution ($8 \times 8$, nearest) instead: drop the upsampling from `forward`, and the layers at $8 \times 8$ get the void mask exactly (`output` in the plan). The likelihood is then over the coarse labels.
# - `hk.diagonal` takes one backward pass per position and class when exact, 4096 per batch here, so it picks Monte Carlo with 8 samples per pixel. Pass `fisher="exact"` if you can afford it.
