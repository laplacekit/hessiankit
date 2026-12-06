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
class Conv1dRule:
    """Rule for `nn.Conv1d` on inputs `[N, C, L]`.

    Takes any stride, dilation, groups, padding (int, tuple, `"valid"`, `"same"`) and padding
    mode.
    `T = L_out`, `G` is `groups` and `D_in = C / G * k`.
    """

    def check(self, module: nn.Module, x: Tensor, name: str, /) -> None:
        """Refuse a module that isn't `nn.Conv1d` and inputs that aren't `[N, C, L]`."""

        if not isinstance(module, nn.Conv1d):
            raise UnsupportedLayerError(
                f"{name}: Conv1dRule needs an nn.Conv1d, got {type(module).__name__}"
            )

        if x.ndim != 3:
            raise UnsupportedLayerError(
                f"{name}: Conv1d input must be [N, C, L]; got shape {tuple(x.shape)}"
            )

    def inputs(self, module: nn.Module, x: Tensor, /) -> Tensor:
        """The input patches as `[N, L_out, G, C / G * k]`."""

        assert isinstance(module, nn.Conv1d)

        # The padded [N, C, L] as an image of height 1, unfolded with a 1 x k kernel.
        padded = _pad(module, x).unsqueeze(2)

        return _patches(
            padded,
            (1, *module.kernel_size),
            (1, *module.dilation),
            (1, *module.stride),
            module.groups,
        )

    def grads(self, module: nn.Module, g: Tensor, /) -> Tensor:
        """The output gradient `[N, D_out, L_out]` as `[N, L_out, D_out]`."""

        return g.transpose(1, 2)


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

        return _patches(
            _pad(module, x), module.kernel_size, module.dilation, module.stride, module.groups
        )

    def grads(self, module: nn.Module, g: Tensor, /) -> Tensor:
        """The output gradient `[N, D_out, H_out, W_out]` as `[N, H_out * W_out, D_out]`."""

        return g.flatten(2).transpose(1, 2)


def _pad(module: nn.Conv1d | nn.Conv2d, x: Tensor) -> Tensor:
    """`x` padded as the module pads it, from its public settings."""

    mode = "constant" if module.padding_mode == "zeros" else module.padding_mode
    amounts: list[int] = []

    dims = zip(module.kernel_size, module.dilation, _padding(module), strict=True)

    # F.pad takes (left, right) per dimension, the last dimension first.
    for k, d, p in reversed(list(dims)):
        if isinstance(p, int):
            amounts += [p, p]
        else:
            # "same", by torch's rule: `dilation * (kernel - 1)` in all, the smaller half on
            # the left.
            total = d * (k - 1)
            amounts += [total // 2, total - total // 2]

    return F.pad(x, amounts, mode=mode)


def _padding(module: nn.Conv1d | nn.Conv2d) -> tuple[int | str, ...]:
    """The padding per spatial dimension: an int, or `"same"`."""

    n = len(module.kernel_size)

    if module.padding == "valid":
        return (0,) * n

    if module.padding == "same":
        return ("same",) * n

    assert not isinstance(module.padding, str)

    return tuple(module.padding)


def _patches(
    padded: Tensor,
    kernel: tuple[int, ...],
    dilation: tuple[int, ...],
    stride: tuple[int, ...],
    groups: int,
) -> Tensor:
    """The patches of a padded `[N, C, H, W]` as `[N, H_out * W_out, G, C / G * kh * kw]`.

    Conv1d passes its `[N, C, L]` as an image of height 1, with a `1 x k` kernel.
    """

    # [N, C * kh * kw, T], channel-major, so the channels of group g are contiguous.
    patches = F.unfold(padded, kernel, dilation=dilation, stride=stride)
    n, _, t = patches.shape

    return patches.reshape(n, groups, -1, t).permute(0, 3, 1, 2)


DEFAULT_RULES: Mapping[type[nn.Module], LayerRule] = MappingProxyType(
    {nn.Linear: LinearRule(), nn.Conv1d: Conv1dRule(), nn.Conv2d: Conv2dRule()}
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
