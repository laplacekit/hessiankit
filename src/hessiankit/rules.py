"""Layer rules: a layer's input and output gradient in a canonical form.

A rule turns the input `x` of a layer and the gradient `g` at its output into

- `inputs`: `[N, T, G, D_in]`, without a bias column,
- `grads`: `[N, T, D_out]`,

with `N` examples, `T` positions per example and `G` groups of output channels. Output
channels of group `g` are the block `g * D_out / G` to `(g + 1) * D_out / G - 1`. With `d` the
grads reshaped to `[N, T, G, D_out / G]`, the weight gradient flattened to `[D_out, D_in]` is
`einsum("ntgo,ntgi->goi", d, inputs)` reshaped to `[D_out, D_in]`.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import ClassVar, Protocol, runtime_checkable

import torch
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

    The layer's weight flattens row-major to that `[D_out, D_in]`. A rule for a weight
    stored `[D_in, D_out]` (GPT-2's `Conv1D`; `G` must be 1) sets an attribute
    `transposed = True`; a rule without the attribute is taken as not transposed.

    A rule for a layer on one-hot inputs of size `D_in` (`nn.Embedding`) may set
    `one_hot = True`. Its `inputs` then gives token ids `[N, T]` (int64), the index of the 1
    at each position, `-1` for an all-zero input, in place of `[N, T, G, D_in]`; `G` is 1 and
    the layer has no bias. Only reductions whose `requires.one_hot` is `True` take such a
    layer (`hk.Diagonal`); `compute` refuses the others before any backward pass.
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

    With `transposed=True` it takes a layer of another class that computes
    `x @ weight + bias` with its weight stored `[in, out]`, as GPT-2's `Conv1D`; pass it for
    that class through `rules=`. KFAC, EKFAC, the dense blocks and low-rank vectors stay in
    the gradient-matrix order `[D_out, D_in]`, the transpose of that weight; the diagonal
    comes in the weight's own shape.

    Attributes:
        transposed: Whether the weight is stored `[in, out]` instead of `nn.Linear`'s
            `[out, in]`.

    Examples:
        >>> import hessiankit as hk
        >>> from transformers.pytorch_utils import Conv1D  # doctest: +SKIP
        >>> rules = {**hk.DEFAULT_RULES, Conv1D: hk.LinearRule(transposed=True)}  # doctest: +SKIP
    """

    transposed: bool = False

    def check(self, module: nn.Module, x: Tensor, name: str, /) -> None:
        """Refuse inputs with fewer than 2 dimensions, and a module that isn't `nn.Linear`.

        With `transposed`, refuse a module whose weight isn't `[in, out]` with `in` the
        input's last size, instead of one that isn't `nn.Linear`.
        """

        if self.transposed:
            _check_transposed(module, x, name)

        elif not isinstance(module, nn.Linear):
            raise UnsupportedLayerError(
                f"{name}: LinearRule needs an nn.Linear, got {type(module).__name__}; for a "
                f"layer computing x @ weight + bias with its weight stored [in, out] (GPT-2's "
                f"Conv1D), pass LinearRule(transposed=True)"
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


@dataclass(frozen=True)
class LayerNormRule:
    """Rule for the weight and bias of `nn.LayerNorm` on inputs `[N, *positions, *shape]`.

    `shape` is the module's `normalized_shape`, `C` its number of entries and `T` the
    product of the position sizes (1 without positions). Each entry is a group of its own:
    `G = C`, `D_in = 1` and `D_out = C`. The input is the normalized input without the
    affine map.
    """

    def check(self, module: nn.Module, x: Tensor, name: str, /) -> None:
        """Refuse a module that isn't `nn.LayerNorm` and inputs without a batch axis."""

        if not isinstance(module, nn.LayerNorm):
            raise UnsupportedLayerError(
                f"{name}: LayerNormRule needs an nn.LayerNorm, got {type(module).__name__}"
            )

        _check_trailing(module.normalized_shape, x, name)

    def inputs(self, module: nn.Module, x: Tensor, /) -> Tensor:
        """The normalized input as `[N, T, C, 1]`."""

        assert isinstance(module, nn.LayerNorm)

        x_hat = F.layer_norm(x, module.normalized_shape, eps=module.eps)

        return _trailing(x_hat, module.normalized_shape)[..., None]

    def grads(self, module: nn.Module, g: Tensor, /) -> Tensor:
        """The output gradient as `[N, T, C]`."""

        assert isinstance(module, nn.LayerNorm)

        return _trailing(g, module.normalized_shape)


@dataclass(frozen=True)
class RMSNormRule:
    """Rule for the weight of `nn.RMSNorm` on inputs `[N, *positions, *shape]`.

    As `LayerNormRule`, with the input divided by its root mean square.

    With `eps` given it also takes an RMSNorm of another class, as Llama's `LlamaRMSNorm`:
    one that scales `x / sqrt(mean(x^2) + eps)` over the trailing axes of its weight's shape
    by the weight (or by `1 + weight`, as Gemma's), with no bias. Pass it for that class
    through `rules=`.

    Attributes:
        eps: The epsilon under the root. `None` reads `nn.RMSNorm`'s `eps`; a given one
            is used for every class, `nn.RMSNorm` too.

    Examples:
        >>> import hessiankit as hk
        >>> from transformers.models.llama.modeling_llama import LlamaRMSNorm  # doctest: +SKIP
        >>> rules = {**hk.DEFAULT_RULES, LlamaRMSNorm: hk.RMSNormRule(eps=1e-6)}  # doctest: +SKIP
    """

    eps: float | None = None

    def check(self, module: nn.Module, x: Tensor, name: str, /) -> None:
        """Refuse another class than `nn.RMSNorm` without `eps`, and a mismatched input.

        The input's trailing axes must be the weight's shape.
        """

        if not isinstance(module, nn.RMSNorm) and self.eps is None:
            raise UnsupportedLayerError(
                f"{name}: RMSNormRule() reads the epsilon of an nn.RMSNorm, and "
                f"{type(module).__name__} isn't one; pass RMSNormRule(eps=...) with its "
                f"epsilon"
            )

        weight = getattr(module, "weight", None)

        if not isinstance(weight, Tensor):
            raise UnsupportedLayerError(f"{name}: RMSNormRule needs a weight; it has none")

        _check_trailing(self._shape(module), x, name)

    def inputs(self, module: nn.Module, x: Tensor, /) -> Tensor:
        """The normalized input as `[N, T, C, 1]`."""

        shape = self._shape(module)
        eps = self.eps if self.eps is not None else getattr(module, "eps", None)
        x_hat = F.rms_norm(x, shape, eps=eps)

        return _trailing(x_hat, shape)[..., None]

    def grads(self, module: nn.Module, g: Tensor, /) -> Tensor:
        """The output gradient as `[N, T, C]`."""

        return _trailing(g, self._shape(module))

    @staticmethod
    def _shape(module: nn.Module) -> tuple[int, ...]:
        """The normalized shape: `nn.RMSNorm`'s own, else the weight's."""

        if isinstance(module, nn.RMSNorm):
            return tuple(module.normalized_shape)

        return tuple(module.get_parameter("weight").shape)


@dataclass(frozen=True)
class GroupNormRule:
    """Rule for the weight and bias of `nn.GroupNorm` on inputs `[N, C, *spatial]`.

    `T` is the product of the spatial sizes (1 for `[N, C]`). Each channel is a group of its
    own: `G = C`, `D_in = 1` and `D_out = C`. The input is the normalized input without the
    affine map.
    """

    def check(self, module: nn.Module, x: Tensor, name: str, /) -> None:
        """Refuse a module that isn't `nn.GroupNorm` and inputs that aren't `[N, C, ...]`."""

        if not isinstance(module, nn.GroupNorm):
            raise UnsupportedLayerError(
                f"{name}: GroupNormRule needs an nn.GroupNorm, got {type(module).__name__}"
            )

        _check_channels(module.num_channels, x, name)

    def inputs(self, module: nn.Module, x: Tensor, /) -> Tensor:
        """The normalized input as `[N, T, C, 1]`."""

        assert isinstance(module, nn.GroupNorm)

        x_hat = F.group_norm(x, module.num_groups, eps=module.eps)

        return _channels_last(x_hat)[..., None]

    def grads(self, module: nn.Module, g: Tensor, /) -> Tensor:
        """The output gradient `[N, C, *spatial]` as `[N, T, C]`."""

        return _channels_last(g)


@dataclass(frozen=True)
class BatchNormRule:
    """Rule for the weight and bias of `nn.BatchNorm1d`, `2d` and `3d` in eval mode.

    Takes inputs `[N, C]` or `[N, C, *spatial]`; `T` is the product of the spatial sizes.
    Each channel is a group of its own: `G = C`, `D_in = 1` and `D_out = C`. The input is
    normalized with the running statistics. In training mode, or without running
    statistics, the module normalizes with the statistics of the batch, which couple the
    examples, and `check` refuses it.
    """

    def check(self, module: nn.Module, x: Tensor, name: str, /) -> None:
        """Refuse a module in training mode or without running statistics."""

        if not isinstance(module, nn.BatchNorm1d | nn.BatchNorm2d | nn.BatchNorm3d):
            raise UnsupportedLayerError(
                f"{name}: BatchNormRule needs an nn.BatchNorm1d, 2d or 3d, got "
                f"{type(module).__name__}"
            )

        if module.training:
            raise UnsupportedLayerError(
                f"{name}: {type(module).__name__} is in training mode, where batch statistics "
                f"couple the examples; call model.eval() first"
            )

        if module.running_mean is None or module.running_var is None:
            raise UnsupportedLayerError(
                f"{name}: {type(module).__name__} has no running statistics "
                f"(track_running_stats=False), so it normalizes with batch statistics, which "
                f"couple the examples; leave it out of layers="
            )

        _check_channels(module.num_features, x, name)

    def inputs(self, module: nn.Module, x: Tensor, /) -> Tensor:
        """The input normalized with the running statistics, as `[N, T, C, 1]`."""

        assert isinstance(module, nn.BatchNorm1d | nn.BatchNorm2d | nn.BatchNorm3d)
        assert module.running_mean is not None and module.running_var is not None

        shape = (1, -1) + (1,) * (x.ndim - 2)
        mean = module.running_mean.reshape(shape)
        var = module.running_var.reshape(shape)
        x_hat = (x - mean) / (var + module.eps).sqrt()

        return _channels_last(x_hat)[..., None]

    def grads(self, module: nn.Module, g: Tensor, /) -> Tensor:
        """The output gradient `[N, C, *spatial]` as `[N, T, C]`."""

        return _channels_last(g)


def _check_trailing(shape: tuple[int, ...], x: Tensor, name: str) -> None:
    """Refuse an input that isn't `[N, *positions, *shape]`."""

    if x.ndim <= len(shape) or tuple(x.shape[x.ndim - len(shape) :]) != tuple(shape):
        shown = ", ".join(map(str, shape))
        raise UnsupportedLayerError(
            f"{name}: input must be [N, *positions, {shown}]; got shape {tuple(x.shape)}"
        )


def _check_channels(channels: int, x: Tensor, name: str) -> None:
    """Refuse an input that isn't `[N, C]` or `[N, C, *spatial]`."""

    if x.ndim < 2 or x.shape[1] != channels:
        raise UnsupportedLayerError(
            f"{name}: input must be [N, {channels}] or [N, {channels}, *spatial]; "
            f"got shape {tuple(x.shape)}"
        )


def _trailing(t: Tensor, shape: tuple[int, ...]) -> Tensor:
    """`[N, *positions, *shape]` as `[N, T, C]`, the entries of `shape` row-major."""

    return t.reshape(t.shape[0], -1, math.prod(shape))


def _channels_last(t: Tensor) -> Tensor:
    """`[N, C, *spatial]` as `[N, T, C]`, the positions row-major."""

    return t.reshape(t.shape[0], t.shape[1], -1).transpose(1, 2)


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


@dataclass(frozen=True)
class EmbeddingRule:
    """Rule for `nn.Embedding` on integer ids `[N]` or `[N, *positions]`: token ids per position.

    An embedding is a linear layer on one-hot inputs of size `V`, with its weight stored
    `[V, E]` (`transposed`). The rule hands over the ids instead of the one-hot inputs
    (`one_hot`): `inputs` gives `[N, T]` int64, `-1` at a position of `padding_idx`, which
    autograd gives no gradient. Only a reduction with `Requirements(one_hot=True)` takes the
    layer, as `hk.Diagonal` does; the diagonal comes in the weight's shape `[V, E]`.

    `T` is the product of the position sizes (1 for `[N]`).
    """

    one_hot: ClassVar[bool] = True
    transposed: ClassVar[bool] = True

    def check(self, module: nn.Module, x: Tensor, name: str, /) -> None:
        """Refuse what the gradient of `F.embedding`'s weight isn't the one-hot layer's for.

        That is: a module that isn't `nn.Embedding`, ids that aren't integers or have no
        batch axis, `max_norm` (the forward rewrites the weight), `scale_grad_by_freq` (it
        scales the gradient), and 1-D ids `0, 1, ..., T - 1`: a position embedding called on
        `torch.arange(T)`, whose output is shared by the batch and has no gradient per
        example.
        """

        if not isinstance(module, nn.Embedding):
            raise UnsupportedLayerError(
                f"{name}: EmbeddingRule needs an nn.Embedding, got {type(module).__name__}"
            )

        if x.is_floating_point() or x.is_complex() or x.dtype == torch.bool:
            raise UnsupportedLayerError(f"{name}: an embedding takes integer ids; got {x.dtype}")

        if x.ndim == 0:
            raise UnsupportedLayerError(
                f"{name}: the ids need a batch axis, [N] or [N, *positions]; got one id"
            )

        if module.max_norm is not None:
            raise UnsupportedLayerError(
                f"{name}: max_norm={module.max_norm} renormalizes the weight's rows in the "
                f"forward, so the layer isn't linear in its weight; build it with max_norm=None"
            )

        if module.scale_grad_by_freq:
            raise UnsupportedLayerError(
                f"{name}: scale_grad_by_freq=True scales the weight's gradient by the ids' "
                f"counts in the batch, which isn't the gradient of the loss; build it with "
                f"scale_grad_by_freq=False"
            )

        t = x.numel()
        positions = torch.arange(t, device=x.device, dtype=x.dtype)

        if x.ndim == 1 and t > 1 and torch.equal(x, positions):
            raise UnsupportedLayerError(
                f"{name}: its ids are 0, 1, ..., {t - 1} with no batch axis, as a position "
                f"embedding called on torch.arange({t}): its output is shared by the batch, so "
                f"it has no gradient per example. Leave {name} out of layers="
            )

    def inputs(self, module: nn.Module, x: Tensor, /) -> Tensor:
        """The ids as `[N, T]` int64, `-1` where the id is `padding_idx`."""

        ids = x.reshape(x.shape[0], -1).long()
        pad = getattr(module, "padding_idx", None)

        if pad is None:
            return ids

        return ids.masked_fill(ids == pad, -1)

    def grads(self, module: nn.Module, g: Tensor, /) -> Tensor:
        """The output gradient as `[N, T, E]`."""

        return g.reshape(g.shape[0], -1, g.shape[-1])


def one_hot(rule: LayerRule) -> bool:
    """Whether `rule` hands over token ids instead of inputs (see `LayerRule`)."""

    return getattr(rule, "one_hot", False) is True


def transposed(rule: LayerRule) -> bool:
    """Whether `rule` declares its layer's weight stored `[D_in, D_out]` (see `LayerRule`)."""

    return getattr(rule, "transposed", False) is True


def _check_transposed(module: nn.Module, x: Tensor, name: str) -> None:
    """Refuse a module whose weight isn't `[in, out]` with `in` the input's last size."""

    weight = getattr(module, "weight", None)
    shape = tuple(weight.shape) if isinstance(weight, Tensor) else None

    if shape is None or len(shape) != 2 or x.ndim < 1 or x.shape[-1] != shape[0]:
        shown = "no weight" if shape is None else f"[in, out] = {list(shape)}"
        raise UnsupportedLayerError(
            f"{name}: LinearRule(transposed=True) needs a weight [in, out] whose in is the "
            f"input's last size; got {shown} and an input of shape {tuple(x.shape)}"
        )


DEFAULT_RULES: Mapping[type[nn.Module], LayerRule] = MappingProxyType(
    {
        nn.Linear: LinearRule(),
        nn.Conv1d: Conv1dRule(),
        nn.Conv2d: Conv2dRule(),
        nn.LayerNorm: LayerNormRule(),
        nn.RMSNorm: RMSNormRule(),
        nn.GroupNorm: GroupNormRule(),
        nn.BatchNorm1d: BatchNormRule(),
        nn.BatchNorm2d: BatchNormRule(),
        nn.BatchNorm3d: BatchNormRule(),
        nn.Embedding: EmbeddingRule(),
    }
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
