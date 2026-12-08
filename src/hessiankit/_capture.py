"""The capture engine: one forward with hooks on the requested layers, then backward passes."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from hessiankit.errors import (
    ArgumentTypeError,
    CaptureError,
    ConfigurationError,
    FunctionalReuseError,
    UnsupportedLayerError,
)
from hessiankit.rules import LayerNormRule, LayerRule, _rule_owner, one_hot, transposed


@dataclass(frozen=True)
class Resolved:
    """A requested layer: its path, module, rule and full parameter names.

    `rule_of` is the class whose entry in `rules` gave the rule: `type(module)` itself, or a
    parent class.
    """

    name: str
    module: nn.Module
    rule: LayerRule
    weight: str
    bias: str | None
    rule_of: type[nn.Module]


@dataclass(frozen=True)
class Forward:
    """What the forward pass left: the output, each layer's input, and a slot for gradients.

    The tensor hooks on the layers' outputs write into `grads` during each backward pass.
    `zeros` holds the zero added to each layer's output (see `forward`).
    """

    output: Tensor
    inputs: Mapping[str, Tensor]
    grads: dict[str, Tensor]
    zeros: list[Tensor]


def resolve(
    module: nn.Module, layers: Sequence[str], rules: Mapping[type[nn.Module], LayerRule]
) -> list[Resolved]:
    """Look up the requested layers and their rules; refuse what can't be captured."""

    modules = dict(module.named_modules(remove_duplicate=False))
    found: list[Resolved] = []
    owner: dict[int, str] = {}

    for name in layers:
        if any(layer.name == name for layer in found):
            raise ConfigurationError(f"layers lists {name!r} twice")

        if name not in modules:
            raise UnsupportedLayerError(f"{name}: no such module in {type(module).__name__}")

        sub = modules[name]
        rule_of = _rule_owner(sub, rules)

        if rule_of is None:
            raise UnsupportedLayerError(
                f"{name}: no rule for {type(sub).__name__}; pass one through "
                f"rules={{**hk.DEFAULT_RULES, {type(sub).__name__}: ...}}"
            )

        own = dict(sub.named_parameters(recurse=False))
        extra = sorted(set(own) - {"weight", "bias"})

        if not own:
            raise UnsupportedLayerError(
                f"{name}: {type(sub).__name__} has no parameters of its own (no weight), so "
                f"there is nothing to compute for it; leave it out of layers="
            )

        if "weight" not in own or extra:
            raise UnsupportedLayerError(
                f"{name}: a layer needs a weight and at most a bias as its own parameters; "
                f"got {sorted(own)}"
            )

        for pname, p in own.items():
            full = _full(name, pname)

            if id(p) in owner:
                raise CaptureError(f"{full} is tied to {owner[id(p)]}; request only one of them")

            owner[id(p)] = full

        bias = _full(name, "bias") if "bias" in own else None
        found.append(Resolved(name, sub, rules[rule_of], _full(name, "weight"), bias, rule_of))

    return found


Stacked = Mapping[str, int]
"""Layers that see each example `k` times, by path: `{path: k}`. The layer's input has
`k N` rows, stacked as `torch.cat` of `k` blocks of `N` (row `j N + n` is copy `j` of
example `n`)."""


def check_stacked(stacked: Stacked | None, layers: Sequence[str]) -> dict[str, int]:
    """`stacked` as a dict, after checking it names requested layers with counts `k >= 1`.

    Raises:
        ArgumentTypeError: `stacked` is not a mapping.
        ConfigurationError: A path is not among `layers`, or a count is not an int `>= 1`.
    """

    if stacked is None:
        return {}

    if not isinstance(stacked, Mapping):
        raise ArgumentTypeError(
            f"stacked must be a mapping from layer path to copies per example, as "
            f"{{'encoder.0': 2}}; got {type(stacked).__name__}"
        )

    unknown = sorted(set(stacked) - set(layers))

    if unknown:
        raise ConfigurationError(
            f"stacked names layers not computed: {unknown}; it applies to the computed "
            f"layers {sorted(layers)}"
        )

    for name, k in stacked.items():
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ConfigurationError(
                f"stacked[{name!r}] must be an int, the copies of each example the layer "
                f"sees, at least 1; got {k!r}"
            )

    return dict(stacked)


def unstack(name: str, t: Tensor, n: int, k: int) -> Tensor:
    """A layer's `[k N, T, ...]` input or output gradient as `[N, k T, ...]`.

    Row `j N + n` (copy `j` of example `n`, as `torch.cat` stacks them) becomes position
    `j T + t` of example `n`.

    Raises:
        CaptureError: `t` doesn't have `k N` rows.
    """

    rows = t.shape[0]

    if rows == k * n:
        return t if k == 1 else t.reshape(k, n, *t.shape[1:]).movedim(0, 1).flatten(1, 2)

    hint = "the layer must see the batch on dim 0"

    if k != 1:
        hint = f"stacked[{name!r}] = {k} needs {k * n}"

    elif rows % n == 0:
        hint = (
            f"for a layer that sees each example {rows // n} times, stacked as torch.cat "
            f"of {rows // n} blocks of {n} on dim 0, pass stacked={{{name!r}: {rows // n}}}"
        )

    raise CaptureError(f"{name}: its input has {rows} rows but the output has {n}; {hint}")


def parameters(
    module: nn.Module,
    params: Mapping[str, Tensor] | None,
    layers: Sequence[Resolved],
    keep_graph: bool = False,
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """Every parameter and buffer for the call, and the requested parameters as copies.

    Names that share one parameter in the module (tied weights) get one tensor: the first
    override among them, else the module's own. Buffers are detached clones, shared the same
    way, so a forward that updates them (BatchNorm in train mode) leaves the module alone.

    The parameters are detached, and the requested ones made to require grad. With
    `keep_graph`, a parameter that requires grad is used as it is, so what the call computes
    stays differentiable in it.
    """

    live = dict(module.named_parameters(remove_duplicate=False))
    params = dict(params or {})
    unknown = sorted(set(params) - set(live))

    if unknown:
        raise ConfigurationError(f"params has names the module doesn't have: {unknown}")

    wanted = {layer.weight for layer in layers} | {layer.bias for layer in layers if layer.bias}
    call: dict[str, Tensor] = {}
    copies: dict[str, Tensor] = {}

    for names in _aliases(live).values():
        given = [params[n] for n in names if n in params]
        value = given[0] if given else live[names[0]]

        if not (keep_graph and value.requires_grad):
            value = value.detach()

            if wanted & set(names):
                value = value.requires_grad_(True)

        for n in names:
            call[n] = value

            if n in wanted:
                copies[n] = value

    buffers = dict(module.named_buffers(remove_duplicate=False))

    for names in _aliases(buffers).values():
        clone = buffers[names[0]].detach().clone()
        call.update(dict.fromkeys(names, clone))

    return call, copies


def _aliases(tensors: Mapping[str, Tensor]) -> dict[int, list[str]]:
    """Names grouped by the tensor they refer to."""

    groups: dict[int, list[str]] = {}

    for name, t in tensors.items():
        groups.setdefault(id(t), []).append(name)

    return groups


def forward(
    module: nn.Module,
    call: Callable[[Mapping[str, Tensor], Any], Any],
    params: Mapping[str, Tensor],
    inputs: Any,
    layers: Sequence[Resolved],
    keep_graph: bool = False,
) -> Forward:
    """Run `call` once with forward hooks on the requested layers.

    Each hook saves the layer's input, adds a zero that requires grad to its output, and
    registers a tensor hook on the sum, which records the gradient there in every later
    backward pass. A tensor hook gives the gradient of the output as the layer returned it,
    also when a later op changes it in place. Through the zeros, `backward` reaches every
    layer without computing the gradients of parameters it doesn't need. The forward hooks
    are removed before this returns or raises. Inputs and gradients are saved detached,
    unless `keep_graph`.
    """

    def keep(t: Tensor) -> Tensor:
        return t if keep_graph else t.detach()

    calls = {layer.name: 0 for layer in layers}
    saved: dict[str, Tensor] = {}
    grads: dict[str, Tensor] = {}
    zeros: list[Tensor] = []
    handles: list[RemovableHandle] = []

    def hook_for(name: str) -> Callable[[nn.Module, tuple[Any, ...], Any], Tensor | None]:
        def hook(_: nn.Module, args: tuple[Any, ...], out: Any) -> Tensor | None:
            calls[name] += 1

            if calls[name] > 1:
                return None

            if not args or not isinstance(args[0], Tensor):
                raise CaptureError(f"{name}: needs its input as the first positional tensor")

            if not isinstance(out, Tensor):
                raise CaptureError(f"{name}: returned {type(out).__name__}, not a Tensor")

            saved[name] = keep(args[0])

            if not out.requires_grad:
                return None

            zero = torch.zeros((), dtype=out.dtype, device=out.device, requires_grad=True)
            zeros.append(zero)
            out = out + zero
            out.register_hook(lambda g: grads.__setitem__(name, keep(g)))

            return out

        return hook

    try:
        for layer in layers:
            handles.append(layer.module.register_forward_hook(hook_for(layer.name)))

        output = call(params, inputs)
    finally:
        for handle in handles:
            handle.remove()

    if not isinstance(output, Tensor):
        raise CaptureError(
            f"the model returned {type(output).__name__}; it must return one Tensor with the "
            f"batch on dim 0 (pass `call` to pick it out)"
        )

    for name, count in calls.items():
        if count != 1:
            raise CaptureError(f"{name} ran {count} times in the forward pass; it must run once")

    return Forward(output, saved, grads, zeros)


def backward(
    run: Forward,
    vector: Tensor,
    params: Mapping[str, Tensor],
    layers: Sequence[Resolved],
    last: bool,
    create_graph: bool = False,
) -> dict[str, Tensor | None]:
    """Backpropagate one output factor; return autograd's gradient of each of `params`.

    The tensor hooks fill `run.grads` with each layer's output gradient. A layer whose hook
    did not fire is not reached by the output. With `create_graph`, the backward pass is
    recorded, so the gradients are differentiable, and the graph is kept for the next pass.
    """

    unreached = [layer.name for layer in layers]

    if run.output.requires_grad and run.zeros:
        run.grads.clear()
        names = list(params)
        grads = torch.autograd.grad(
            run.output,
            run.zeros + [params[n] for n in names],
            grad_outputs=vector,
            retain_graph=create_graph or not last,
            create_graph=create_graph,
            allow_unused=True,
        )
        unreached = [layer.name for layer in layers if layer.name not in run.grads]

        if not unreached:
            return dict(zip(names, grads[len(run.zeros) :], strict=True))

    raise CaptureError(f"the outputs don't depend on {', '.join(unreached)}")


def _reuse_tolerance(dtype: torch.dtype) -> float:
    """The relative tolerance of `check_reuse` for tensors captured in `dtype`.

    The rebuilt gradient and autograd's sum the same products in another order, so they
    differ by rounding in the model's dtype: 2e-3 to 6e-3 relative in bfloat16 and 3e-4 to
    6e-4 in float16 for the linear and convolution rules and the other norm rules, flat in
    the batch size (LayerNorm's isn't, see `_skips_reuse_check`). Twice the
    dtype's epsilon, at least 1e-3, is above that: 0.0156 in bfloat16, 0.00195 in float16.
    A reuse that changes a weight's gradient by less passes, and the GGN block of that
    layer is then off by up to about twice the tolerance.
    """

    if dtype == torch.float64:
        return 1e-8

    return max(1e-3, 2 * torch.finfo(dtype).eps)


def _skips_reuse_check(layer: Resolved, dtype: torch.dtype) -> bool:
    """Whether `check_reuse` can't run on the layer in `dtype`: LayerNorm or token ids, in half.

    That is a LayerNorm, or a layer on token ids (`nn.Embedding`), in bfloat16 or float16.

    torch's backward of `nn.LayerNorm` sums the weight's and bias's gradients over the rows
    in the model's dtype, and `nn.Embedding`'s sums the gradients of each token's row over
    its positions in the batch. In bfloat16 and float16 that sum stagnates once the running
    total outgrows its terms, so autograd's own gradient, the check's reference, can be off
    by more than half: at 65,536 rows for LayerNorm, by 31% for a token repeated 1,000
    times with gradients of one sign (a pooled classifier). The other rules' gradients stay
    accurate.
    """

    coarse = isinstance(layer.rule, LayerNormRule) or one_hot(layer.rule)

    return coarse and dtype in (torch.bfloat16, torch.float16)


def check_reuse(
    layer: Resolved, d: Tensor, x: Tensor, grads: Mapping[str, Tensor | None], tol: float
) -> bool:
    """Refuse a layer whose autograd gradient differs from the one rebuilt from the capture.

    The two differ when the layer's parameters are also used outside its call, which hooks
    can't see (`F.linear(h, fc.weight.t())`, or a weight tied to an unrequested module), or
    when the layer's rule is wrong.

    Returns:
        Whether the check was conclusive. When both gradients are zero (an output factor
        that doesn't reach the layer), or so small that they are mostly subnormal numbers of
        the model's dtype, it is inconclusive, and the caller tries the next factor.
    """

    d, x = d.detach(), x.detach()

    if one_hot(layer.rule):
        parts = [(layer.weight, _one_hot_gradient(layer, d, x))]

    else:
        n, t, groups, d_in = x.shape
        d_out = d.shape[-1]
        rebuilt = torch.einsum("ntgo,ntgi->goi", d.reshape(n, t, groups, -1), x)
        parts = [(layer.weight, rebuilt.reshape(d_out, d_in))]

        if layer.bias is not None:
            parts.append((layer.bias, d.sum((0, 1))))

    pairs = []
    tiny = 0.0

    for full, mine in parts:
        theirs = grads[full]

        if theirs is None:
            raise FunctionalReuseError(f"{full} has no gradient though {layer.name} ran")

        tiny = max(tiny, torch.finfo(theirs.dtype).tiny)
        theirs = theirs.detach()

        # A sparse embedding's (nn.Embedding(sparse=True)) gradient.
        if theirs.is_sparse:
            theirs = theirs.to_dense()

        if full == layer.weight and transposed(layer.rule):
            theirs = theirs.T

        pairs.append((full, mine, theirs.reshape(mine.shape).to(mine.dtype)))

    # One scale for the whole layer: a bias whose gradient is zero up to rounding (the key
    # bias of attention, which softmax ignores) is compared against the weight's too.
    norms = [torch.maximum(mine.norm(), theirs.norm()) for _, mine, theirs in pairs]
    scale = torch.stack(norms).max()

    # Autograd's gradient is stored in the model's dtype. Below its smallest normal number
    # the spacing is fixed at `tiny * eps`, so a gradient whose norm is under
    # `tiny * sqrt(numel)` is mostly rounding: a float16 output factor scaled by the square
    # root of a zero eigenvalue, say. Such a factor is inconclusive, like a zero one.
    size = sum(mine.numel() for _, mine, _ in pairs)
    seen = bool(scale > tiny * size**0.5)

    for full, mine, theirs in pairs:
        if seen and (mine - theirs).norm() > tol * scale:
            raise FunctionalReuseError(
                f"{full}: autograd's gradient differs from the one built from the layer's "
                f"input and output gradient; is it used outside {layer.name}'s call "
                f"(functional reuse or a tied weight), or does the layer's rule arrange its "
                f"inputs or grads in another order than the weight?{_parent_hint(layer)} "
                f"Leave {layer.name} out of layers= (with layers=None, pass hk.plan(...)'s "
                f"layers without it)"
            )

    return seen


def _one_hot_gradient(layer: Resolved, d: Tensor, ids: Tensor) -> Tensor:
    """The weight gradient of a layer on one-hot inputs, `[D_out, D_in]`: `d` added into rows."""

    if tuple(ids.shape) != tuple(d.shape[:2]):
        raise FunctionalReuseError(
            f"{layer.name}: its ids are {list(ids.shape)} but its output gradient is "
            f"{list(d.shape[:2])} by position; its forward doesn't look up its input "
            f"(a position embedding that looks up torch.arange){_parent_hint(layer)}"
        )

    shape = layer.module.get_parameter("weight").shape
    rows = shape[0] if transposed(layer.rule) else shape[1]
    valid = ids >= 0
    rebuilt = d.new_zeros(rows, d.shape[-1]).index_add(0, ids[valid], d[valid])

    return rebuilt.T


def _parent_hint(layer: Resolved) -> str:
    """What to add to the reuse error when the layer's rule came from a parent class."""

    cls = type(layer.module)

    if layer.rule_of is cls:
        return ""

    return (
        f" The rule is the one for {shown(layer.rule_of)}, a parent class of {cls.__name__}, "
        f"and {cls.__name__}'s forward may compute something else. Drop {layer.name} from "
        f"layers= (without layers=, pass hk.plan(...)'s layers without {layer.name}), or "
        f"pass a rule for {cls.__name__} in rules={{**hk.DEFAULT_RULES, {cls.__name__}: ...}}"
    )


def shown(cls: type) -> str:
    """A class's name as the messages show it: `nn.` before torch's own layers."""

    return "nn." + cls.__name__ if cls.__module__.startswith("torch.nn") else cls.__name__


def _full(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name
