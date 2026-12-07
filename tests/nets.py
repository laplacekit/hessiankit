"""Small models for the engine tests, with inputs and the layers to request, and the cases
the factorization tests share."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from use_cases import UseCase

import hessiankit as hk

DT = torch.float64


class SeqLinear(nn.Module):
    """Linear(4, 5), tanh, Linear(5, 3) on `[N, T, 4]`, returning `[N, T, 3]`."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(4, 5)
        self.fc2 = nn.Linear(5, 3)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(torch.tanh(self.fc1(x)))


@dataclass
class Net:
    model: nn.Module
    x: Tensor
    layers: list[str]


def make(name: str, n: int = 5, dtype: torch.dtype = torch.float64, seed: int = 0) -> Net:
    """A model, a batch of `n` inputs and its requestable layers."""

    torch.manual_seed(seed)

    if name == "mlp":
        model = nn.Sequential(
            nn.Linear(6, 5), nn.ReLU(), nn.Linear(5, 4), nn.ReLU(), nn.Linear(4, 3)
        )
        x = torch.randn(n, 6)
        layers = ["0", "2", "4"]

    elif name == "cnn":
        model = nn.Sequential(
            nn.Conv2d(2, 3, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(3, 4, 3, stride=2, groups=1),
            nn.Flatten(),
            nn.Linear(16, 3),
        )
        x = torch.randn(n, 2, 6, 6)
        layers = ["0", "2", "4"]

    elif name == "grouped_cnn":
        model = nn.Sequential(
            nn.Conv2d(2, 4, 3, padding=1, groups=2, padding_mode="reflect"),
            nn.ReLU(),
            nn.Conv2d(4, 4, 3, stride=2, groups=2),
            nn.Flatten(),
            nn.Linear(16, 3),
        )
        x = torch.randn(n, 2, 6, 6)
        layers = ["0", "2", "4"]

    elif name == "seq":
        model = SeqLinear()
        x = torch.randn(n, 3, 4)
        layers = ["fc1", "fc2"]

    elif name == "inplace":
        model = nn.Sequential(nn.Linear(6, 5), nn.ReLU(inplace=True), nn.Linear(5, 3))
        x = torch.randn(n, 6)
        layers = ["0", "2"]

    else:
        raise ValueError(name)

    return Net(model.to(dtype).eval(), x.to(dtype), layers)


def mlp_case(train: bool = False) -> tuple[nn.Module, tuple[Tensor, Tensor]]:
    """Linear(4, 8), ReLU, Linear(8, 3) and a batch of 6 examples with labels."""

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)).to(DT)
    model.train(train)
    batch = (torch.randn(6, 4, dtype=DT), torch.randint(0, 3, (6,)))

    return model, batch


def categorical(f: Tensor) -> hk.OutputFactors:
    """The exact categorical output factors, as `compute` takes them."""

    return hk.categorical(f, kind="exact")


def batchnorm(c: int, cls: type[nn.Module] = nn.BatchNorm2d, affine: bool = False) -> nn.Module:
    """A BatchNorm in eval mode with random running statistics, and with `affine` a random
    weight and bias."""

    module = cls(c)
    module.running_mean.copy_(torch.randn(c))
    module.running_var.copy_(torch.rand(c) + 0.5)

    if affine:
        nn.init.normal_(module.weight)
        nn.init.normal_(module.bias)

    return module.eval()


class Tied(nn.Module):
    """Two `Linear(d, d)` layers with one weight."""

    def __init__(self, d: int = 4) -> None:
        super().__init__()
        self.a = nn.Linear(d, d)
        self.b = nn.Linear(d, d)
        self.b.weight = self.a.weight

    def forward(self, x: Tensor) -> Tensor:
        return self.b(torch.tanh(self.a(x)))


class ClassFirst(nn.Module):
    """Moves the class axis of a `[N, T, C]` model to dim 1, as `nn.CrossEntropyLoss` wants."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, x: Tensor) -> Tensor:
        return self.inner(x).transpose(1, 2)


class PixelNet(nn.Module):
    """Linear(2, 3), tanh, Linear(3, 1) per pixel: `[N, H, W, 2]` to logits `[N, H, W]`."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(2, 3)
        self.fc2 = nn.Linear(3, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(torch.tanh(self.fc1(x))).squeeze(-1)


def layer_of(model, name: str, groups: int = 1) -> hk.Layer:
    """The `hk.Layer` of the submodule `name`, enough for `matrix_order`."""

    module = model.get_submodule(name)

    return hk.Layer(
        name=name,
        module=module,
        weight_shape=tuple(module.weight.shape),
        d_in=module.weight[0].numel(),
        d_out=module.weight.shape[0],
        groups=groups,
        has_bias=module.bias is not None,
        dtype=DT,
        device=torch.device("cpu"),
    )


# The factorization tests' cases: three batches each -------------------------------------


def mlp() -> UseCase:
    """An MLP with example weights, two of them 0."""

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(6, 5), nn.Tanh(), nn.Linear(5, 4), nn.Tanh(), nn.Linear(4, 3))
    batches = []

    for _ in range(3):
        w = torch.rand(8, dtype=DT) * 2
        w[:2] = 0
        batches.append((torch.randn(8, 6, dtype=DT), torch.randint(0, 3, (8,)), w))

    return UseCase(model.to(DT).eval(), batches, hk.Categorical())


def conv(norms: bool = False) -> UseCase:
    """A conv net with a grouped convolution (2 groups), average-pooled into a head.

    With `norms`, a GroupNorm follows the first convolution and a BatchNorm the second.
    """

    torch.manual_seed(1)
    layers = [
        nn.Conv2d(2, 4, 3, padding=1),
        *([nn.GroupNorm(2, 4)] if norms else []),
        nn.ReLU(),
        nn.Conv2d(4, 6, 3, padding=1, groups=2),
        *([batchnorm(6, affine=True)] if norms else []),
        nn.Tanh(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(6, 3),
    ]
    batches = [(torch.randn(6, 2, 5, 5, dtype=DT), torch.randint(0, 3, (6,))) for _ in range(3)]

    return UseCase(nn.Sequential(*layers).to(DT).eval(), batches, hk.Categorical())


def tokens() -> UseCase:
    """A token-wise MLP over 5 positions with padding, void labels and example weights.

    One example is fully padded. Positions don't interact, so deleting a padded position
    and making its label void give the same GGN.
    """

    torch.manual_seed(2)
    model = nn.Sequential(nn.Linear(4, 6), nn.Tanh(), nn.Linear(6, 3))
    batches = []

    for _ in range(3):
        n, t = 6, 5
        lengths = torch.tensor([5, 3, 1, 4, 0, 2])
        mask = torch.arange(t)[None] < lengths[:, None]
        y = torch.randint(0, 3, (n, t))
        y[~mask] = -100
        y[0, 1] = y[3, 0] = -100  # void labels at kept positions
        w = torch.rand(n, dtype=DT) + 0.5
        batches.append(({"x": torch.randn(n, t, 4, dtype=DT), "mask": mask}, y, w))

    return UseCase(
        model.to(DT).eval(),
        batches,
        hk.Categorical(ignore_index=-100),
        forward=lambda m, b: m(b["x"]),
        position_mask=lambda b: b["mask"],
    )


CASES = {"mlp": mlp, "conv": conv, "tokens": tokens}
