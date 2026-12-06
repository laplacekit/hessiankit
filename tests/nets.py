"""Small models for the engine tests, with inputs and the layers to request."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn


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
