"""Layer rules: a layer's input and output gradient in a canonical form.

A rule turns the input `x` of a layer and the gradient `g` at its output into

- `inputs`: `[N, T, G, D_in]`, without a bias column,
- `grads`: `[N, T, D_out]`,

with `N` examples, `T` positions per example and `G` groups of output channels. Output
channels of group `g` are the block `g * D_out / G` to `(g + 1) * D_out / G - 1`. With `d` the
grads reshaped to `[N, T, G, D_out / G]`, the weight gradient flattened to `[D_out, D_in]` is
`einsum("ntgo,ntgi->goi", d, inputs)` reshaped to `[D_out, D_in]`.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol, runtime_checkable

import torch.nn.functional as F
from torch import Tensor, nn

from hessiankit.errors import UnsupportedLayerError


@runtime_checkable
class LayerRule(Protocol):
    """Turns a layer's input and output gradient into the canonical form.

    `inputs` gives `[N, T, G, D_in]` and `grads` gives `[N, T, D_out]`: `N` examples, `T`
    positions per example, `G` groups of output channels. Group `g` holds output channels
    `g * D_out / G` to `(g + 1) * D_out / G - 1`. With `d` the grads reshaped to
    `[N, T, G, D_out / G]`, the weight gradient flattened to `[D_out, D_in]` is
    `einsum("ntgo,ntgi->goi", d, inputs)` reshaped to `[D_out, D_in]`.
    """

    def check(self, module: nn.Module, x: Tensor, name: str, /) -> None:
        """Raise `UnsupportedLayerError` naming `name` if the rule can't handle `module` on `x`."""
        ...

    def inputs(self, module: nn.Module, x: Tensor, /) -> Tensor:
        """The layer input as `[N, T, G, D_in]`, without a bias column."""
        ...

    def grads(self, module: nn.Module, g: Tensor, /) -> Tensor:
        """The gradient at the layer output as `[N, T, D_out]`."""
        ...


@dataclass(frozen=True)
class LinearRule:
    """Rule for `nn.Linear` on inputs `[N, D]` or `[N, *positions, D]`.

    `T` is the product of the position sizes (1 for `[N, D]`) and `G` is 1.
    """

    def check(self, module: nn.Module, x: Tensor, name: str, /) -> None:
        """Refuse a module that isn't `nn.Linear` and inputs with fewer than 2 dimensions."""

        if not isinstance(module, nn.Linear):
            raise UnsupportedLayerError(
                f"{name}: LinearRule needs an nn.Linear, got {type(module).__name__}"
            )

        if x.ndim < 2:
            raise UnsupportedLayerError(
                f"{name}: Linear input must be [N, D] or [N, *positions, D]; "
                f"got shape {tuple(x.shape)}"
            )

    def inputs(self, module: nn.Module, x: Tensor, /) -> Tensor:
        """The input as `[N, T, 1, D_in]`."""

        return x.reshape(x.shape[0], -1, 1, x.shape[-1])

    def grads(self, module: nn.Module, g: Tensor, /) -> Tensor:
        """The output gradient as `[N, T, D_out]`."""

        return g.reshape(g.shape[0], -1, g.shape[-1])


@dataclass(frozen=True)
class Conv2dRule:
    """Rule for `nn.Conv2d` on inputs `[N, C, H, W]`.

    Takes any stride, dilation, groups, padding (int, tuple, `"valid"`, `"same"`) and padding
    mode.
    `T = H_out * W_out` in row-major order, `G` is `groups` and `D_in = C / G * kh * kw`.
    """

    def check(self, module: nn.Module, x: Tensor, name: str, /) -> None:
        """Refuse a module that isn't `nn.Conv2d` and inputs that aren't `[N, C, H, W]`."""

        if not isinstance(module, nn.Conv2d):
            raise UnsupportedLayerError(
                f"{name}: Conv2dRule needs an nn.Conv2d, got {type(module).__name__}"
            )

        if x.ndim != 4:
            raise UnsupportedLayerError(
                f"{name}: Conv2d input must be [N, C, H, W]; got shape {tuple(x.shape)}"
            )

    def inputs(self, module: nn.Module, x: Tensor, /) -> Tensor:
        """The input patches as `[N, H_out * W_out, G, C / G * kh * kw]`."""

        assert isinstance(module, nn.Conv2d)

        mode = "constant" if module.padding_mode == "zeros" else module.padding_mode
        padded = F.pad(x, _pad_amounts(module), mode=mode)

        # [N, C * kh * kw, T], channel-major, so the channels of group g are contiguous.
        patches = F.unfold(
            padded, module.kernel_size, dilation=module.dilation, stride=module.stride
        )

        n, _, t = patches.shape
        groups = module.groups

        return patches.reshape(n, groups, -1, t).permute(0, 3, 1, 2)

    def grads(self, module: nn.Module, g: Tensor, /) -> Tensor:
        """The output gradient `[N, D_out, H_out, W_out]` as `[N, H_out * W_out, D_out]`."""

        return g.flatten(2).transpose(1, 2)


def _pad_amounts(module: nn.Conv2d) -> tuple[int, int, int, int]:
    """`(left, right, top, bottom)` padding for `F.pad`, from the module's public settings."""

    kh, kw = module.kernel_size
    dh, dw = module.dilation
    padding = module.padding

    if padding == "valid":
        return (0, 0, 0, 0)

    if padding == "same":
        # torch's rule: the total `dilation * (kernel - 1)`, the smaller half on the left.
        total_h, total_w = dh * (kh - 1), dw * (kw - 1)

        return (total_w // 2, total_w - total_w // 2, total_h // 2, total_h - total_h // 2)

    assert not isinstance(padding, str)
    ph, pw = padding

    return (pw, pw, ph, ph)


DEFAULT_RULES: Mapping[type[nn.Module], LayerRule] = MappingProxyType(
    {nn.Linear: LinearRule(), nn.Conv2d: Conv2dRule()}
)
"""The built-in rules by layer type. Read-only: to add a rule, pass a new mapping.

A module takes the rule of the first class in `type(module).__mro__` that the mapping
lists, so a subclass of `nn.Linear` takes `LinearRule` unless the mapping lists the
subclass itself.
"""


def _rule_owner(
    module: nn.Module, rules: Mapping[type[nn.Module], LayerRule]
) -> type[nn.Module] | None:
    """The first class in the module's MRO that `rules` lists, or `None`."""

    for cls in type(module).__mro__:
        if cls in rules and issubclass(cls, nn.Module):
            return cls

    return None


def _rule_for(module: nn.Module, rules: Mapping[type[nn.Module], LayerRule]) -> LayerRule | None:
    """The rule of the first class in the module's MRO that `rules` lists, or `None`."""

    owner = _rule_owner(module, rules)

    return None if owner is None else rules[owner]
