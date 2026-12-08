# %% [markdown]
# ---
# title: Encoders with LoRA
# jupyter: python3
# ---
#
# A Laplace approximation on the LoRA adapters of a fine-tuned encoder, a BERT sequence classifier say, leaves the frozen weights alone.
# **hessiankit** gives it KFAC on the adapters and the head.
# We build a tiny random BERT from a config, so nothing downloads.

# %%
import torch
import transformers
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import BertConfig, BertForSequenceClassification

import hessiankit as hk

transformers.logging.set_verbosity_error()
torch.manual_seed(0)

config = BertConfig(
    vocab_size=100,
    hidden_size=32,
    num_hidden_layers=2,
    num_attention_heads=2,
    intermediate_size=64,
    num_labels=3,
)
model = BertForSequenceClassification(config)
lora = LoraConfig(r=4, target_modules=["query", "value"], task_type="SEQ_CLS")
model = get_peft_model(model, lora).double().eval()

# peft starts lora_B at zero; a fine-tuned adapter isn't.
for name, p in model.named_parameters():
    if "lora_B" in name:
        nn.init.normal_(p, std=0.1)


def batch(n=8, t=12):
    """Right-padded token ids, the attention mask and labels."""

    lengths = torch.randint(4, t + 1, (n,))
    mask = (torch.arange(t) < lengths[:, None]).long()
    ids = torch.randint(1, 100, (n, t)) * mask
    return {"input_ids": ids, "attention_mask": mask}, torch.randint(0, 3, (n,))


batches = [batch() for _ in range(4)]
likelihood = hk.Categorical()
options = dict(
    forward=lambda m, x: m(**x).logits,
    position_mask=lambda x: x["attention_mask"],
)

print(hk.plan(model, batches[0], likelihood, **options))

# %% [markdown]
# A Hugging Face model takes a dict and returns an object, so `forward` picks the logits out.
# `position_mask` returns the attention mask, so padded tokens add nothing to any factor.
#
# The layers are the `nn.Linear` inside each adapter and the head that peft trains; the frozen BERT weights don't require grad, so `plan` doesn't list them, not even as uncovered.
# The adapters run on 12 tokens per sequence while the output has one position, so `hk.kfac` picks KFAC's form per adapter: expand treats each token as an example, reduce sums the tokens first.
# It picks from the coherence `r`, which measures how much the output gradients at the tokens add up.
# The value adapters get reduce: attention averages the values, so their tokens add up in the output.
# Their `r` of about 7 lies between 2 and 8, where the better form is unclear, so `plan` marks them with `*` and prints the `form` mapping that would give just those adapters expand.
# The query adapters get expand, since their tokens' gradients don't add up ($r \approx 1$). In the last layer only the `[CLS]` token's query reaches the head, so its $A$ uses that token alone.
# Three classes take three backward passes per batch, so the Fisher is exact.
#
# Then we compute KFAC:

# %%
result = hk.kfac(model, batches, likelihood, **options)

head = "base_model.model.classifier.modules_to_save.default"
print(len(result.kron), result.kron[head].total_weight, result.uncovered)

# %% [markdown]
# We check that the padding stays out: we change the token ids at every padded position and compute again.
# The attention mask hides them from the real tokens and `position_mask` hides them from the factors, so nothing changes:

# %%
noisy = []

for x, y in batches:
    ids = x["input_ids"].where(x["attention_mask"].bool(), 7)
    noisy.append(({**x, "input_ids": ids}, y))

again = hk.kfac(model, noisy, likelihood, **options)

same = [
    torch.allclose(again.kron[k].a, result.kron[k].a)
    and torch.allclose(again.kron[k].g, result.kron[k].g)
    for k in result.kron
]
print(all(same))

# %% [markdown]
# ## When to override
#
# - Without `position_mask`, the padded tokens go into every adapter's $A$ and its number of positions. Always pass the attention mask when there is padding.
# - `form="reduce"` sums each sequence's tokens on every layer, the form [Eschenhagen et al. (2023)](https://arxiv.org/abs/2311.00636) derive for one loss per sequence. It warns on a layer whose token gradients cancel: adapters on the keys would get a zero $G$, since a softmax doesn't change when every key moves by the same vector.
# - `nn.MultiheadAttention` and GPT-2's `Conv1D` have no rule; trainable parameters in them are listed under `uncovered`. Pass `rules=` with a [rule of your own](../quickstart/layers.py) to cover them; `Conv1D` takes `hk.LinearRule(transposed=True)`. A trainable `nn.Embedding` is covered by `hk.diagonal` only; `hk.kfac` lists it under `uncovered`.
