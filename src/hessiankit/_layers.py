"""The default layers of the one-call functions: a probe forward, and why a module is left out."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from hessiankit._capture import (
    Resolved,
    _aliases,
    _full,
    _reuse_tolerance,
    _skips_reuse_check,
    check_reuse,
    parameters,
    shown,
)
from hessiankit.errors import FunctionalReuseError, UnsupportedLayerError
from hessiankit.rules import LayerRule, _rule_for, _rule_owner, one_hot

Call = Callable[[Mapping[str, Tensor], Any], Any]


@dataclass(frozen=True)
class Probe:
    """What the probe forward left.

    `foreign` maps each module whose rule came from a parent class, and whose output on the
    probe isn't that parent's, to the parent class. `unchecked` maps each such module that
    `check_reuse` can't run on (a LayerNorm subclass in half precision) to its dtype.
    """

    output: Any
    counts: Mapping[int, int]
    inputs: Mapping[int, Tensor]
    reached: frozenset[int]
    foreign: Mapping[int, type[nn.Module]] = field(default_factory=dict)
    unchecked: Mapping[int, torch.dtype] = field(default_factory=dict)


def probe(
    model: nn.Module, call: Call, inputs: Any, rules: Mapping[type[nn.Module], LayerRule]
) -> Probe:
    """Run the model once, counting each module's calls and finding the layers the output uses.

    The parameters are detached and the buffers cloned, as in `compute`, so a forward that
    updates buffers leaves the model alone. The output of each module with a rule gets a
    zero added that requires grad; one backward pass of the output against a fixed random
    vector then tells which of those modules the output depends on. Hooks are removed
    before this returns.

    The same pass runs `check_reuse` on each layer whose rule came from a parent class
    (`inherited`), so a subclass whose forward computes something else (a norm with a fused
    activation) is found before any batch is computed.
    """

    counts: dict[int, int] = {}
    saved: dict[int, Tensor] = {}
    zeros: dict[int, Tensor] = {}
    grads: dict[int, Tensor] = {}
    handles: list[RemovableHandle] = []
    candidates = inherited(model, rules)

    def hook(module: nn.Module, args: tuple[Any, ...], out: Any) -> Any:
        key = id(module)
        counts[key] = counts.get(key, 0) + 1

        if key not in saved and args and isinstance(args[0], Tensor):
            saved[key] = args[0].detach()

        if _rule_for(module, rules) is None or not isinstance(out, Tensor):
            return None

        if not out.is_floating_point() or key in zeros:
            return None

        zero = torch.zeros((), dtype=out.dtype, device=out.device, requires_grad=True)
        zeros[key] = zero
        out = out + zero

        if key in candidates:
            out.register_hook(lambda g: grads.__setitem__(key, g.detach()))

        return out

    call_params, copies = parameters(model, None, list(candidates.values()))

    try:
        for module in model.modules():
            handles.append(module.register_forward_hook(hook))

        with torch.enable_grad():
            output = call(call_params, inputs)
    finally:
        for handle in handles:
            handle.remove()

    reached: set[int] = set()
    foreign: dict[int, type[nn.Module]] = {}
    unchecked: dict[int, torch.dtype] = {}

    if isinstance(output, Tensor) and output.requires_grad and zeros:
        keys = list(zeros)
        names = list(copies)
        # Any vector finds the layers the output depends on; a random one, unlike ones,
        # doesn't vanish on an output that sums to a constant (a softmax).
        gen = torch.Generator(device=output.device).manual_seed(0)
        vector = torch.randn(output.shape, generator=gen, dtype=output.dtype, device=output.device)
        found = torch.autograd.grad(
            output, [zeros[k] for k in keys] + [copies[n] for n in names], vector, allow_unused=True
        )
        reached = {k for k, g in zip(keys, found, strict=False) if g is not None}
        by_name = dict(zip(names, found[len(keys) :], strict=True))

        for key, layer in candidates.items():
            if key in reached and key in grads and counts.get(key) == 1 and key in saved:
                if _skips_reuse_check(layer, grads[key].dtype):
                    unchecked[key] = grads[key].dtype
                elif not _reuse_holds(layer, saved[key], grads[key], by_name):
                    foreign[key] = layer.rule_of

    if isinstance(output, Tensor):
        output = output.detach()

    return Probe(output, counts, saved, frozenset(reached), foreign, unchecked)


def inherited(model: nn.Module, rules: Mapping[type[nn.Module], LayerRule]) -> dict[int, Resolved]:
    """The modules, by id, whose rule came from a parent class and that can be layers."""

    found: dict[int, Resolved] = {}

    for name, sub in model.named_modules():
        owner = _rule_owner(sub, rules)
        own = dict(sub.named_parameters(recurse=False))

        if owner is None or owner is type(sub) or "weight" not in own:
            continue

        if set(own) - {"weight", "bias"} or not all(p.requires_grad for p in own.values()):
            continue

        bias = _full(name, "bias") if "bias" in own else None
        found[id(sub)] = Resolved(name, sub, rules[owner], _full(name, "weight"), bias, owner)

    return found


def _reuse_holds(layer: Resolved, x: Tensor, g: Tensor, grads: Mapping[str, Tensor | None]) -> bool:
    """Whether `check_reuse` passes, or is inconclusive, on the probe's backward pass.

    A layer its rule refuses is left to `why_not`, which reports the refusal.
    """

    try:
        layer.rule.check(layer.module, x, layer.name)
    except UnsupportedLayerError:
        return True

    tol = _reuse_tolerance(g.dtype)

    try:
        d = layer.rule.grads(layer.module, g)
        check_reuse(layer, d, layer.rule.inputs(layer.module, x), grads, tol)
    except FunctionalReuseError:
        return False
    except RuntimeError:
        # The rule can't reshape this output (its shape differs from the parent's), so the
        # parent's rule doesn't apply either.
        return False

    return True


def check_names(
    model: nn.Module,
    modules: Mapping[str, nn.Module],
    layers: Sequence[str],
    rules: Mapping[type[nn.Module], LayerRule],
) -> None:
    """Refuse a layer path that names no module, listing the paths that have a rule."""

    for name in layers:
        if name not in modules:
            known = [n for n, m in modules.items() if _has_rule_and_weight(m, rules)]
            shown = ", ".join(repr(n) for n in known[:8]) + (", ..." if len(known) > 8 else "")
            raise UnsupportedLayerError(
                f"{name!r}: no such module in {type(model).__name__}; pass paths from "
                f"model.named_modules() with a rule: {shown or 'none'}. Leave layers=None "
                f"for the default, which hk.plan lists"
            )


def choose(
    model: nn.Module,
    modules: Mapping[str, nn.Module],
    run: Probe,
    layers: Sequence[str] | None,
    rules: Mapping[type[nn.Module], LayerRule],
    *,
    without_ids: str | None,
    copies: Mapping[str, int],
) -> tuple[list[str], dict[str, str]]:
    """The layers to compute for, and every trainable parameter they leave, with the reason.

    `without_ids` names a requested reduction that doesn't take token ids, as the reasons
    show it, or is `None` when all do. `copies` is `stacked`: the copies of each example a
    layer sees.
    """

    named = dict(model.named_parameters(remove_duplicate=False))
    names_of = _aliases(named)
    why: dict[str, str | None] = {}

    for path, sub in modules.items():
        why[path] = why_not(path, sub, run, rules, names_of, without_ids=without_ids, copies=copies)

    chosen = list(layers) if layers is not None else [n for n, w in why.items() if w is None]
    covered = {_full(n, p) for n in chosen for p, _ in modules[n].named_parameters(recurse=False)}
    uncovered: dict[str, str] = {}

    for pname, param in named.items():
        if not param.requires_grad or pname in covered:
            continue

        owner = pname.rpartition(".")[0]
        reason = why[owner]

        if reason is None:
            reason = "not in layers"

        elif reason.startswith("frozen"):
            own = pname.rpartition(".")[2]
            frozen = [n for n, q in modules[owner].named_parameters(recurse=False)]
            frozen = [n for n in frozen if not modules[owner].get_parameter(n).requires_grad]
            reason = (
                f"frozen layer, trainable {own}"
                if "weight" in frozen
                else f"frozen {', '.join(frozen)}, trainable {own}"
            )

        elif reason.startswith("tied"):
            others = [n for n in names_of[id(param)] if n != pname]
            reason = f"tied to {others[0]}" if others else reason

        uncovered[pname] = reason

    return chosen, uncovered


def why_not(
    path: str,
    sub: nn.Module,
    run: Probe,
    rules: Mapping[type[nn.Module], LayerRule],
    names_of: Mapping[int, list[str]],
    *,
    without_ids: str | None = None,
    copies: Mapping[str, int] | None = None,
) -> str | None:
    """Why the default leaves module `path` out, or `None` when it takes it.

    A layer whose input doesn't have one row per example (`k N` for `k` copies, see
    `stacked`) is left out: its output gradient is summed over the examples it is shared
    by. So is a layer whose rule gives token ids when `without_ids` names a reduction that
    doesn't take them.
    """

    reason = static_reason(path, sub, rules, names_of)

    if reason is not None:
        return reason

    rule = _rule_for(sub, rules)
    assert rule is not None  # static_reason() refused a module without one
    count = run.counts.get(id(sub), 0)

    if count != 1:
        return f"ran {count} times"

    if id(sub) not in run.inputs:
        return "its input is not the first positional tensor"

    if id(sub) not in run.reached:
        return "the output doesn't depend on it"

    try:
        rule.check(sub, run.inputs[id(sub)], path)
    except UnsupportedLayerError as error:
        return f"its rule refuses its input: {error}"

    rows = _rows_reason(path, rule.inputs(sub, run.inputs[id(sub)]), run, copies or {})

    if rows is not None:
        return rows

    if one_hot(rule) and without_ids is not None:
        return f"takes token ids, which {without_ids} doesn't; hk.diagonal covers it"

    dtype = run.unchecked.get(id(sub))

    if dtype is not None:
        owner = _rule_owner(sub, rules)
        assert owner is not None  # only modules with an inherited rule are unchecked
        return (
            f"its class {type(sub).__name__} subclasses {shown(owner)}, whose rule can't be "
            f"checked in {dtype}; run the model in float32 to cover it"
        )

    parent = run.foreign.get(id(sub))

    if parent is not None:
        return (
            f"its class {type(sub).__name__} subclasses {shown(parent)}, but its output isn't "
            f"{shown(parent)}'s, so {shown(parent)}'s rule doesn't apply"
        )

    return None


def _rows_reason(path: str, x: Tensor, run: Probe, copies: Mapping[str, int]) -> str | None:
    """Why a layer's input `x` (as its rule gives it) isn't one row per example, or `None`."""

    if not isinstance(run.output, Tensor) or run.output.ndim == 0:
        return None

    n, k = run.output.shape[0], copies.get(path, 1)
    rows = x.shape[0]

    if rows == k * n:
        return None

    if rows % n == 0:
        return (
            f"its input has {rows} rows for {n} examples. If it sees each example "
            f"{rows // n} times, stacked as torch.cat of {rows // n} blocks of the batch on "
            f"dim 0, pass stacked={{{path!r}: {rows // n}}}; a layer on the batch flattened "
            f"with its positions (x.reshape(-1, D)) isn't covered"
        )

    return (
        f"its input has {rows} row{'s' if rows != 1 else ''}, not one per example ({n}): "
        f"shared by the batch, as a position embedding"
    )


def static_reason(
    path: str,
    sub: nn.Module,
    rules: Mapping[type[nn.Module], LayerRule],
    names_of: Mapping[int, list[str]],
) -> str | None:
    """Why the default leaves module `path` out, from the model alone, or `None`.

    These reasons need no forward pass: no rule, other parameters than a weight and a bias,
    a frozen parameter, a tied one.
    """

    own = dict(sub.named_parameters(recurse=False))

    if _rule_for(sub, rules) is None:
        return f"no rule for {type(sub).__name__}"

    if "weight" not in own or set(own) - {"weight", "bias"}:
        return f"a layer needs a weight and at most a bias; {path or 'the model'} has {sorted(own)}"

    if not all(p.requires_grad for p in own.values()):
        return "frozen"

    for p in own.values():
        others = [n for n in names_of[id(p)] if n.rpartition(".")[0] != path]

        if others:
            return f"tied: {sorted(names_of[id(p)])}"

    return None


def candidates(
    model: nn.Module, rules: Mapping[type[nn.Module], LayerRule], *, ids: bool
) -> dict[str, nn.Module]:
    """The modules the default can take, by path, judged without a forward pass.

    A superset of the default's layers: the probe can still leave one out (it ran other
    than once, the output doesn't depend on it, its rule refuses its input). With
    `ids=False` (a reduction that doesn't take token ids), modules whose rule gives token
    ids are left out.
    """

    names_of = _aliases(dict(model.named_parameters(remove_duplicate=False)))
    found: dict[str, nn.Module] = {}

    for path, sub in model.named_modules(remove_duplicate=False):
        rule = _rule_for(sub, rules)

        if static_reason(path, sub, rules, names_of) is not None or rule is None:
            continue

        if ids or not one_hot(rule):
            found[path] = sub

    return found


def _has_rule_and_weight(module: nn.Module, rules: Mapping[type[nn.Module], LayerRule]) -> bool:
    """Whether the module has a rule and a weight of its own, so it can be a layer."""

    own = dict(module.named_parameters(recurse=False))

    return _rule_for(module, rules) is not None and "weight" in own
