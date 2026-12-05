"""Results: per-batch sums that add.

Every result holds sums over the examples of a batch together with the total weight `W`
of the examples that counted. The per-example average is the sum divided by `W`; the
library never divides. Results of several batches add with `+`.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TypeVar

from torch import Tensor

from hessiankit.errors import FactorError


@dataclass(frozen=True)
class LayerDiagonal:
    """The exact GGN diagonal of one layer, summed over a batch.

    Attributes:
        weight: `sum_n w_n sum_e s_ne (J_n^T v_ne)^2` for the weight, shaped like it.
        bias: The same for the bias, shaped like it, or `None` when the layer has none.
        total_weight: `W`, the summed weight of the examples that counted. The diagonal of
            the per-example average GGN is `weight / W`.
    """

    weight: Tensor
    bias: Tensor | None
    total_weight: Tensor

    def __add__(self, other: "LayerDiagonal") -> "LayerDiagonal":
        _same("weight", self.weight, other.weight)

        if (self.bias is None) != (other.bias is None):
            raise FactorError("bias: one side has a bias and the other has none")

        bias = None

        if self.bias is not None and other.bias is not None:
            _same("bias", self.bias, other.bias)
            bias = self.bias + other.bias

        return LayerDiagonal(
            self.weight + other.weight, bias, self.total_weight + other.total_weight
        )


@dataclass(frozen=True)
class LayerKron:
    """The KFAC factors of one layer, summed over a batch.

    The per-example average is approximated by `(g / W) ⊗ (a / W)` with `W` the
    `total_weight`.

    Attributes:
        a: Input factor `[D_in + 1, D_in + 1]`, the bias column last, when the layer has a
            bias, else `[D_in, D_in]`. For a grouped Conv2d, `D_in` is per group.
        g: Output-gradient factor `[D_out, D_out]`.
        total_weight: `W`, the summed weight of the examples that counted.
    """

    a: Tensor
    g: Tensor
    total_weight: Tensor

    def __add__(self, other: "LayerKron") -> "LayerKron":
        _same("a", self.a, other.a)
        _same("g", self.g, other.g)

        return LayerKron(self.a + other.a, self.g + other.g, self.total_weight + other.total_weight)


@dataclass(frozen=True)
class Result:
    """What `compute` returns: per layer, the diagonal and the KFAC factors it asked for.

    `+` adds two results layer by layer. A layer in only one of them is kept as is, so
    `Result()` is the identity.

    Attributes:
        diagonal: `LayerDiagonal` by layer path.
        kron: `LayerKron` by layer path.
    """

    diagonal: Mapping[str, LayerDiagonal] = field(default_factory=dict)
    kron: Mapping[str, LayerKron] = field(default_factory=dict)

    def __add__(self, other: "Result") -> "Result":
        return Result(_merge(self.diagonal, other.diagonal), _merge(self.kron, other.kron))


T = TypeVar("T", LayerDiagonal, LayerKron)


def _merge(left: Mapping[str, T], right: Mapping[str, T]) -> dict[str, T]:
    """Keys of either side; values added where both have them."""

    out = dict(left)

    for name, value in right.items():
        if name not in out:
            out[name] = value
            continue

        try:
            out[name] = out[name] + value
        except FactorError as error:
            raise FactorError(f"{name}: {error}") from None

    return out


def _same(what: str, a: Tensor, b: Tensor) -> None:
    if a.shape != b.shape or a.dtype != b.dtype:
        raise FactorError(
            f"{what} of shape {tuple(a.shape)} ({a.dtype}) can't be added to "
            f"{tuple(b.shape)} ({b.dtype})"
        )
