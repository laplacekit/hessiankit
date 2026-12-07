"""Small pure-torch stand-ins for laplacekit's use cases, with two batches each.

Each `UseCase` holds the model (float64, eval mode), two batches of `(inputs, targets)`,
the likelihood, and the `forward` and `position_mask` the front door needs. Nothing
downloads; the docs pages show the same cases on Hugging Face models.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor, nn

import hessiankit as hk

DT = torch.float64


@dataclass
class UseCase:
    model: nn.Module
    batches: list[tuple[Any, Tensor]]
    likelihood: Any
    forward: Callable[[nn.Module, Any], Tensor] | None = None
    position_mask: Callable[[Any], Tensor] | None = None
    options: dict = field(default_factory=dict)

    def kwargs(self) -> dict:
        """`forward` and `position_mask` as the front door takes them."""

        kw: dict = {"forward": self.forward, "position_mask": self.position_mask}

        return {k: v for k, v in kw.items() if v is not None}

    def run(self, x: Any) -> Tensor:
        """The model output for inputs `x`."""

        return self.model(x) if self.forward is None else self.forward(self.model, x)


def concat(batches: list[tuple[Any, Tensor]]) -> tuple[Any, Tensor]:
    """The batches as one batch: inputs (tensors or dicts of tensors) and targets."""

    xs = [b[0] for b in batches]
    ys = torch.cat([b[1] for b in batches])

    if isinstance(xs[0], dict):
        return {k: torch.cat([x[k] for x in xs]) for k in xs[0]}, ys

    return torch.cat(xs), ys


# Classifiers ---------------------------------------------------------------------------


def mlp() -> UseCase:
    """An MLP classifier on `[N, 6]`, 10 classes."""

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 10)).to(DT)
    batches = [(torch.randn(5, 6, dtype=DT), torch.randint(0, 10, (5,))) for _ in range(2)]

    return UseCase(model.eval(), batches, hk.Categorical())


def cnn() -> UseCase:
    """A CNN classifier on `[N, 2, 6, 6]` with a BatchNorm, 10 classes."""

    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(2, 4, 3, padding=1),
        nn.BatchNorm2d(4),
        nn.ReLU(),
        nn.Conv2d(4, 4, 3, stride=2),
        nn.Flatten(),
        nn.ReLU(),
        nn.Linear(16, 10),
    ).to(DT)
    batches = [(torch.randn(4, 2, 6, 6, dtype=DT), torch.randint(0, 10, (4,))) for _ in range(2)]

    return UseCase(model.eval(), batches, hk.Categorical())


def pooled_cnn() -> UseCase:
    """A CNN classifier on `[N, 3, 8, 8]` whose last convolution feeds a global average pool.

    The pooled convolution has 64 positions and the output one, the setting of KFAC's reduce
    form: its pixels enter the logits through their mean.
    """

    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(8, 8, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8, 10),
    ).to(DT)
    batches = [(torch.randn(4, 3, 8, 8, dtype=DT), torch.randint(0, 10, (4,))) for _ in range(2)]

    return UseCase(model.eval(), batches, hk.Categorical())


# LoRA ----------------------------------------------------------------------------------


class LoRALinear(nn.Module):
    """A frozen `nn.Linear` plus a trainable low-rank update `b(a(x))`."""

    def __init__(self, d: int, rank: int) -> None:
        super().__init__()
        self.base = nn.Linear(d, d)
        self.a = nn.Linear(d, rank, bias=False)
        self.b = nn.Linear(rank, d, bias=False)
        self.base.weight.requires_grad_(False)

    def forward(self, x: Tensor) -> Tensor:
        return self.base(x) + self.b(self.a(x))


class LoRANet(nn.Module):
    """A LoRA layer whose base keeps a trainable bias, then a trainable head, 4 classes."""

    def __init__(self) -> None:
        super().__init__()
        self.lora = LoRALinear(8, 2)
        self.head = nn.Linear(8, 4)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(torch.relu(self.lora(x)))


def lora() -> UseCase:
    torch.manual_seed(0)
    model = LoRANet().to(DT)
    batches = [(torch.randn(5, 8, dtype=DT), torch.randint(0, 4, (5,))) for _ in range(2)]

    return UseCase(model.eval(), batches, hk.Categorical())


# Encoder -------------------------------------------------------------------------------


class Encoder(nn.Module):
    """Embedding, a LayerNorm, one attention layer from `nn.Linear`, a head on token 0.

    Takes token ids `[N, T]` and an attention mask `[N, T]` (1 keeps); padded keys are
    masked out, so a padded token changes no other token. Returns logits `[N, 3]`.
    """

    def __init__(self, vocab: int = 20, d: int = 8, classes: int = 3) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.norm = nn.LayerNorm(d)
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.head = nn.Linear(d, classes)

    def forward(self, ids: Tensor, mask: Tensor) -> Tensor:
        h = self.norm(self.embed(ids))
        scores = self.q(h) @ self.k(h).transpose(1, 2) / h.shape[-1] ** 0.5
        scores = scores.masked_fill(~mask.bool()[:, None, :], float("-inf"))
        h = h + self.o(scores.softmax(-1) @ self.v(h))

        return self.head(torch.tanh(h[:, 0]))


def padded(n: int, t: int, lengths: list[int], vocab: int) -> dict[str, Tensor]:
    """Token ids `[n, t]` and the attention mask for sequences of `lengths`, right-padded."""

    ids = torch.randint(1, vocab, (n, t))
    mask = torch.arange(t)[None, :] < torch.tensor(lengths)[:, None]

    return {"ids": ids.where(mask, 0), "mask": mask}


def encoder() -> UseCase:
    torch.manual_seed(0)
    model = Encoder().to(DT)
    batches = [
        (padded(4, 5, [5, 3, 2, 4], 20), torch.randint(0, 3, (4,))),
        (padded(4, 5, [1, 5, 3, 5], 20), torch.randint(0, 3, (4,))),
    ]

    return UseCase(
        model.eval(),
        batches,
        hk.Categorical(),
        forward=lambda m, x: m(x["ids"], x["mask"]),
        position_mask=lambda x: x["mask"],
    )


# Causal LM -----------------------------------------------------------------------------


class CausalLM(nn.Module):
    """A one-block causal language model from `nn.Linear`: logits `[N, T, V]`.

    With `tied`, the output layer shares its weight with the embedding.
    """

    def __init__(self, vocab: int = 20, d: int = 8, tied: bool = False) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.norm = nn.LayerNorm(d)
        self.q, self.k, self.v, self.o = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.up = nn.Linear(d, 16)
        self.down = nn.Linear(16, d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

        if tied:
            self.lm_head.weight = self.embed.weight

    def forward(self, ids: Tensor, mask: Tensor) -> Tensor:
        h = self.embed(ids)
        a = self.norm(h)
        t = ids.shape[1]
        causal = torch.ones(t, t, dtype=torch.bool).tril()
        keep = causal[None] & mask.bool()[:, None, :]
        scores = self.q(a) @ self.k(a).transpose(1, 2) / a.shape[-1] ** 0.5
        h = h + self.o(scores.masked_fill(~keep, float("-inf")).softmax(-1) @ self.v(a))
        h = h + self.down(torch.relu(self.up(h)))

        return self.lm_head(h)


def lm(tied: bool = False, vocab: int = 20) -> UseCase:
    """A causal LM on 4 tokens of `vocab` classes: 4 x 20 = 80 exact passes, so MC."""

    torch.manual_seed(0)
    model = CausalLM(vocab, tied=tied).to(DT)
    batches = []

    for lengths in ([4, 2, 3], [1, 4, 4]):
        x = padded(3, 4, lengths, vocab)
        y = torch.randint(0, vocab, (3, 4)).where(x["mask"], -100)
        batches.append((x, y))

    return UseCase(
        model.eval(),
        batches,
        hk.Categorical(ignore_index=-100),
        forward=lambda m, x: m(x["ids"], x["mask"]),
        position_mask=lambda x: x["mask"],
    )


class PooledHead(nn.Module):
    """A sequence classifier whose head runs on every token: logits `[N, 3]`.

    The body is `CausalLM` without its output layer. The head `score` sees every token, and
    the logits are averaged over the kept tokens (`last=False`), or taken at the last kept
    token (`last=True`, as Hugging Face's `LlamaForSequenceClassification` does). The
    head's inputs share a common direction (`shift`), as an LLM's hidden states do.
    """

    def __init__(self, vocab: int = 50, d: int = 8, classes: int = 3, last: bool = False) -> None:
        super().__init__()
        self.last = last
        self.body = CausalLM(vocab, d)
        self.body.lm_head = nn.Identity()
        self.score = nn.Linear(d, classes)
        u = torch.randn(d, generator=torch.Generator().manual_seed(1))
        self.register_buffer("shift", 4 * u / u.norm())

    def forward(self, ids: Tensor, mask: Tensor) -> Tensor:
        logits = self.score(self.body(ids, mask) + self.shift)

        if self.last:
            return logits[torch.arange(ids.shape[0]), mask.long().sum(1) - 1]

        keep = mask.to(logits.dtype)[..., None]

        return (logits * keep).sum(1) / keep.sum(1)


def pooled_llm(last: bool = False) -> UseCase:
    torch.manual_seed(0)
    model = PooledHead(last=last).to(DT)
    batches = [
        (padded(4, 16, [16, 10, 12, 7], 50), torch.randint(0, 3, (4,))),
        (padded(4, 16, [9, 16, 4, 13], 50), torch.randint(0, 3, (4,))),
    ]

    return UseCase(
        model.eval(),
        batches,
        hk.Categorical(),
        forward=lambda m, x: m(x["ids"], x["mask"]),
        position_mask=lambda x: x["mask"],
    )


# Segmentation --------------------------------------------------------------------------


def segmentation() -> UseCase:
    """A down-and-up conv net: `[N, 3, 8, 8]` to logits `[N, 5, 8, 8]`, void label 255."""

    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(3, 6, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(6, 6, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Upsample(scale_factor=2),
        nn.Conv2d(6, 5, 1),
    ).to(DT)
    batches = []

    for _ in range(2):
        y = torch.randint(0, 5, (2, 8, 8))
        y[:, :2] = 255
        batches.append((torch.randn(2, 3, 8, 8, dtype=DT), y))

    return UseCase(model.eval(), batches, hk.Categorical(class_dim=1, ignore_index=255))


# Diffusion -----------------------------------------------------------------------------


class Denoiser(nn.Module):
    """Predicts the noise of `x_t` `[N, 3, 6, 6]` at time `t` `[N]`."""

    def __init__(self) -> None:
        super().__init__()
        self.inp = nn.Conv2d(3, 8, 3, padding=1)
        self.time = nn.Linear(1, 8)
        self.out = nn.Conv2d(8, 3, 3, padding=1)

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        h = self.inp(x) + self.time(t[:, None])[:, :, None, None]

        return self.out(torch.nn.functional.silu(h))


def diffusion() -> UseCase:
    torch.manual_seed(0)
    model = Denoiser().to(DT)
    batches = []

    for _ in range(2):
        x = {"x": torch.randn(3, 3, 6, 6, dtype=DT), "t": torch.rand(3, dtype=DT)}
        batches.append((x, torch.randn(3, 3, 6, 6, dtype=DT)))

    return UseCase(
        model.eval(),
        batches,
        hk.Gaussian(sigma=1.0, event_dim=1),
        forward=lambda m, x: m(x["x"], x["t"]),
    )


# Reward model --------------------------------------------------------------------------


def reward_difference(m: nn.Module, x: Tensor) -> Tensor:
    """`r(a) - r(b)` for pairs `x` `[N, 2, D]`: both answers in one call, as positions."""

    r = m(x)

    return r[:, 0] - r[:, 1]


def reward() -> UseCase:
    """A reward model on pairs: Bernoulli on `r(a) - r(b)`, `[N, 1]`."""

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 1)).to(DT)
    batches = [
        (torch.randn(5, 2, 6, dtype=DT), torch.randint(0, 2, (5, 1)).to(DT)) for _ in range(2)
    ]

    return UseCase(model.eval(), batches, hk.Bernoulli(), forward=reward_difference)


ALL = {
    "mlp": mlp,
    "cnn": cnn,
    "pooled_cnn": pooled_cnn,
    "lora": lora,
    "encoder": encoder,
    "lm": lm,
    "lm_tied": lambda: lm(tied=True),
    "pooled_llm": pooled_llm,
    "last_token_llm": lambda: pooled_llm(last=True),
    "segmentation": segmentation,
    "diffusion": diffusion,
    "reward": reward,
}
