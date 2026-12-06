"""The default rule of the front door, and `Plan`, which states every choice and why.

The rule looks at the likelihood, the output's shape and, for KFAC's form, the output
gradients on the first batch, never at what the model is for:

- Fisher: exact factors when they take at most `EXACT_MAX_PASSES` backward passes per
  batch, else Monte Carlo with `MC_SAMPLES[method]` samples. Exact factors are grouped
  `"full"`, one pass per output position and entry of an event, for KFAC and the diagonal
  alike: that is the matrix MC estimates, so the result doesn't change its target at the
  threshold. `"empirical"` only when asked.
- KFAC form: `"expand"` on every layer when the output has several positions per example
  (tokens, pixels). With one, per layer, from the coherence `r` of its output gradients on
  the first batch, `sum_n w_n sum_e ||sum_t d_nte||^2` over
  `sum_n w_n sum_e sum_t ||d_nte||^2` (the trace of reduce's `G` over expand's):
  `"reduce"` when `r > REDUCE_COHERENCE`, as when positions are pooled into the output (a
  pooled CNN, a head averaged over tokens), where expand would shrink `G` by up to `T`.
  Else `"expand"`: only one position reaches the output (a last-token head), or the
  positions cancel (a pair `r(a) - r(b)`, attention keys, whose gradients sum to zero over
  the positions). `A` counts only the positions where a
  layer's output gradient is nonzero, so a last-token head gets its last token's `A`.
  A given form applies to every layer; a given `"reduce"` warns for a layer whose `r` is
  below `REDUCE_CANCEL_RATIO`.
- Layers: every module whose type has a rule, whose own parameters all require grad, which
  ran exactly once in a forward on the first batch, which the output depends on, and none
  of whose parameters is shared with another module. Every other trainable parameter is
  reported with the reason.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Literal, get_args

import torch
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from hessiankit._capture import parameters, resolve
from hessiankit.compute import Masks, _run
from hessiankit.errors import CaptureError, FactorError, UnsupportedLayerError
from hessiankit.factors import Fisher, OutputFactors
from hessiankit.likelihoods import Likelihood
from hessiankit.rules import LayerRule

Method = Literal["kfac", "diagonal"]
"""What the front door computes: KFAC factors or the exact GGN diagonal."""

EXACT_MAX_PASSES = 64
"""Exact factors when they take at most this many backward passes per batch, else MC."""

MC_SAMPLES: Mapping[str, int] = MappingProxyType({"kfac": 4, "diagonal": 32})
"""Monte Carlo samples per example by method, unless `mc_samples` is given.

Measured against the exact factors on small stand-ins (a conv denoiser, a segmentation
net), over 5 seeds: KFAC's diagonal correlates 0.99 with the exact one at 4 samples, and
0.93 to 0.95 at 1 (0.85 on a bad seed). The diagonal correlates at least 0.95 at 32
samples on these and a small causal LM (without its output layer), against 0.79 to 0.95
at 8.
"""

REDUCE_COHERENCE = 2.0
"""With one output position per example, `form="auto"` takes reduce for a layer whose
coherence `r` on the first batch is above this, else expand. `r` is the trace of reduce's
`G` over expand's: `T` when the output gradients agree at all `T` positions, 1 when one
position has them, near 0 when they cancel.

Measured against the trace of the exact GGN block (dense `torch.func`), KFAC's trace over
the exact one: a convolution before a global average pool, expand 0.06, reduce 0.96 to
1.00; a head averaged over 16 tokens, expand 0.17, reduce 1.00; attention keys, expand 0.54
to 0.93, reduce 0 (their gradients sum to zero over the positions). With several output
positions the form is expand regardless: a SegFormer head's projection upsampled to the
labels has `r` 2.4, and reduce 0.20 against expand's 0.93.
"""

REDUCE_CANCEL_RATIO = 0.1
"""With `form="reduce"` given, `kfac` warns for a layer whose coherence `r` is below this on
the first batch: its output gradients cancel over the positions, and reduce's `G` with them.
"""

FisherOption = Literal["auto", "exact", "mc", "empirical"]
"""The front door's `fisher`: `"auto"` picks exact or MC by the passes it takes."""

FormOption = Literal["auto", "expand", "reduce"]
"""The front door's `form`: `"auto"` picks expand or reduce per layer by its coherence."""

Call = Callable[[Mapping[str, Tensor], Any], Any]


def _one_of(name: str, value: object, options: Any) -> None:
    """Raise `ValueError` unless `value` is one of the `Literal` `options`."""

    allowed = get_args(options)

    if isinstance(value, bool) or value not in allowed:
        raise ValueError(f"{name} must be one of {', '.join(map(repr, allowed))}; got {value!r}")


@dataclass(frozen=True)
class LayerInfo:
    """One layer the front door computes for.

    Attributes:
        type: The module's type name, `"Linear"` say.
        positions: `T`, the positions per example of its input on the first batch (tokens,
            pixels of a convolution's output; 1 for `[N, D]`).
        parameters: The number of entries of its weight and bias.
        a: The size of KFAC's input factor `A`, the bias column included.
        g: The size of KFAC's output-gradient factor `G`.
        mask: Which mask applies to its positions: `"position_mask"` (deletes them,
            output gradients included), `"output"` (the likelihood's output mask, which
            leaves void positions out of `A` and `T_n` but keeps their output gradients),
            `"position_mask and output"` (both), `"examples with a kept output"` (all its
            positions, of the examples with an unmasked output), or `"none"`.
        coherence: KFAC's `r`, estimated from one backward pass of a random combination of
            the first batch's output factors; `None` for the diagonal, for an output with
            several positions per example, or when the factors have negative signs (KFAC
            refuses those).
        form: The KFAC form `r` implies under `form="auto"`, or the given form; `None` for
            the diagonal. `kfac` decides on the first batch's exact `r`, which can differ
            from this estimate near `REDUCE_COHERENCE`.
    """

    type: str
    positions: int
    parameters: int
    a: int
    g: int
    mask: str
    coherence: float | None = None
    form: Literal["expand", "reduce"] | None = None


@dataclass(frozen=True)
class Plan:
    """What `hk.kfac` or `hk.diagonal` would compute on a batch, and why, without computing.

    `str(plan)` gives a short table.

    Attributes:
        method: `"kfac"` or `"diagonal"`.
        layers: The layers, by path, in the model's order.
        uncovered: Trainable parameters no layer covers, by name, each with the reason.
        output_shape: The output's shape on the batch.
        event_axes: The likelihood's event axes of the output.
        output_positions: `P`, the output's positions per example: the product of the sizes
            of its axes that are neither the batch nor an event axis.
        fisher: `"exact"`, `"mc"` or `"empirical"`.
        fisher_reason: Why: `"given"`, or the count against `EXACT_MAX_PASSES`.
        mc_samples: The samples per example for `"mc"`, else `None`.
        form: KFAC's `"auto"` (per layer, see `LayerInfo.form`), `"expand"` or `"reduce"`;
            `None` for the diagonal.
        form_reason: The rule, or `"given"`; `None` for the diagonal.
        backward_passes: Backward passes of the batch, one per output factor.
        memory: Bytes of the result in `dtype`.
        dtype: The dtype the sums accumulate in.
        training: Whether some module of the model is in training mode. The front door
            runs the model as it is; `str(plan)` then adds a note to call `model.eval()`.

    Examples:
        >>> import torch, hessiankit as hk
        >>> from torch import nn
        >>> model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)).eval()
        >>> batch = (torch.randn(16, 4), torch.randint(0, 3, (16,)))
        >>> p = hk.plan(model, batch, hk.Categorical())
        >>> list(p.layers), p.fisher, p.form, p.backward_passes
        (['0', '2'], 'exact', 'auto', 3)
    """

    method: Method
    layers: Mapping[str, LayerInfo]
    uncovered: Mapping[str, str]
    output_shape: tuple[int, ...]
    event_axes: tuple[int, ...]
    output_positions: int
    fisher: Fisher
    fisher_reason: str
    mc_samples: int | None
    form: Literal["auto", "expand", "reduce"] | None
    form_reason: str | None
    backward_passes: int
    memory: int
    dtype: torch.dtype
    training: bool = False

    def __str__(self) -> str:
        p = self.output_positions
        lines = [
            f"hk.plan: {self.method} on output {list(self.output_shape)}, event axes "
            f"{self.event_axes}, {p} position{'s' if p != 1 else ''} per example"
        ]

        kfac = self.method == "kfac"
        header = ["layer", "type", "T", "params"]
        header += ["A", "G", "r", "form"] if kfac else []
        rows = [header + ["mask"]]

        for name, info in self.layers.items():
            row = [name, info.type, str(info.positions), str(info.parameters)]

            if kfac:
                r = "-" if info.coherence is None else f"{info.coherence:.2f}"
                row += [str(info.a), str(info.g), r, info.form or "-"]

            rows.append(row + [info.mask])

        widths = [max(len(r[i]) for r in rows) for i in range(len(header))]
        lines += [
            "  ".join(c.ljust(w) for c, w in zip(r, widths, strict=False)) + "  " + r[-1]
            for r in rows
        ]

        if not self.layers:
            lines.append("(no layer)")

        if self.uncovered:
            lines.append("uncovered (trainable, not computed):")
            width = max(map(len, self.uncovered))
            lines += [f"  {n.ljust(width)}  {why}" for n, why in self.uncovered.items()]

        samples = ""

        if self.mc_samples is not None:
            samples = f", {self.mc_samples} sample{'s' if self.mc_samples != 1 else ''}"

        lines.append(f"fisher: {self.fisher}{samples} ({self.fisher_reason})")

        if self.form is not None:
            lines.append(f"form: {self.form} ({self.form_reason})")

        if self.form == "auto" and self.output_positions == 1:
            lines.append(
                "r: estimated from one backward pass (T when positions pool, 0 when they cancel)"
            )

        lines.append(f"backward passes per batch: {self.backward_passes}")
        lines.append(f"memory: {_bytes(self.memory)} in {str(self.dtype).removeprefix('torch.')}")

        if self.training:
            lines.append(
                "note: the model is in training mode, so batch statistics couple the examples "
                "and dropout is random; call model.eval() first"
            )

        return "\n".join(lines)


def _bytes(n: int) -> str:
    """`n` bytes in B, KiB, MiB or GiB."""

    if n < 1024:
        return f"{n} B"

    size = n / 1024

    for unit in ("KiB", "MiB"):
        if size < 1024:
            return f"{size:.1f} {unit}"

        size /= 1024

    return f"{size:.1f} GiB"


@dataclass(frozen=True)
class _Probe:
    output: Any
    counts: Mapping[int, int]
    inputs: Mapping[int, Tensor]
    reached: frozenset[int]


def _probe(
    model: nn.Module, call: Call, inputs: Any, rules: Mapping[type[nn.Module], LayerRule]
) -> _Probe:
    """Run the model once, counting each module's calls and finding the layers the output uses.

    The parameters are detached and the buffers cloned, as in `compute`, so a forward that
    updates buffers leaves the model alone. The output of each module with a rule gets a
    zero added that requires grad; one backward pass of the output's sum then tells which of
    those modules the output depends on. Hooks are removed before this returns.
    """

    counts: dict[int, int] = {}
    saved: dict[int, Tensor] = {}
    zeros: dict[int, Tensor] = {}
    handles: list[RemovableHandle] = []

    def hook(module: nn.Module, args: tuple[Any, ...], out: Any) -> Any:
        key = id(module)
        counts[key] = counts.get(key, 0) + 1

        if key not in saved and args and isinstance(args[0], Tensor):
            saved[key] = args[0].detach()

        if type(module) not in rules or not isinstance(out, Tensor):
            return None

        if not out.is_floating_point() or key in zeros:
            return None

        zero = torch.zeros((), dtype=out.dtype, device=out.device, requires_grad=True)
        zeros[key] = zero

        return out + zero

    call_params, _ = parameters(model, None, [])

    try:
        for module in model.modules():
            handles.append(module.register_forward_hook(hook))

        with torch.enable_grad():
            output = call(call_params, inputs)
    finally:
        for handle in handles:
            handle.remove()

    reached: set[int] = set()

    if isinstance(output, Tensor) and output.requires_grad and zeros:
        keys = list(zeros)
        grads = torch.autograd.grad(output.sum(), [zeros[k] for k in keys], allow_unused=True)
        reached = {k for k, g in zip(keys, grads, strict=True) if g is not None}

    if isinstance(output, Tensor):
        output = output.detach()

    return _Probe(output, counts, saved, frozenset(reached))


def output_layout(f: Tensor, likelihood: Likelihood) -> tuple[tuple[int, ...], list[int], int]:
    """The event axes, the shape an output mask has, and the positions `P`."""

    axes = likelihood.event_axes(f)
    shape = [1 if a in axes else s for a, s in enumerate(f.shape)]

    return axes, shape, math.prod(shape[1:])


def build_masks(
    f: Tensor,
    positions: Mapping[str, int],
    likelihood: Likelihood,
    targets: Tensor | None,
    position_mask: Tensor | None,
) -> tuple[dict[str, Tensor], Tensor | None, tuple[int, ...], dict[str, Tensor]]:
    """`masks`, `output_mask` and `event_axes` for `compute`, and the masks that only count.

    The position mask `[N, T]` deletes the masked positions of every layer with `T`
    positions (padding is as if never there); when the output has `T` positions too, it
    masks the output as well, together with the likelihood's output mask. Void labels only
    count: a layer with the output's positions leaves its void positions out of KFAC's `A`
    and `T_n`, and every layer leaves out the examples without an unmasked output; output
    gradients stay, since a void position can feed the kept outputs. A layer with neither
    the output's positions, nor one, counts all its positions of the examples with an
    unmasked output.
    """

    axes, shape, p = output_layout(f, likelihood)
    om = likelihood.output_mask(f, targets)
    n = f.shape[0]
    pm = None

    if position_mask is not None:
        pm = check_position_mask(position_mask, n)

        if pm.shape[1] == p:
            pmo = pm.reshape(shape)
            om = pmo if om is None else om & pmo

    kept = None if om is None else om.reshape(n, -1).any(1, keepdim=True)
    masks: dict[str, Tensor] = {}
    counts: dict[str, Tensor] = {}

    for name, t in positions.items():
        if pm is not None and t == pm.shape[1]:
            masks[name] = pm

            if om is not None and t == p:
                counts[name] = om.reshape(n, t)

            elif kept is not None:
                counts[name] = pm & kept

        elif kept is not None and t not in (p, 1):
            counts[name] = kept.expand(n, t)

    return masks, om, axes, counts


def check_position_mask(mask: Any, n: int) -> Tensor:
    """`position_mask(inputs)` as a bool `[N, T]`."""

    if not isinstance(mask, Tensor) or mask.ndim != 2 or mask.shape[0] != n:
        got = tuple(mask.shape) if isinstance(mask, Tensor) else type(mask).__name__
        raise FactorError(
            f"position_mask(inputs) must return a mask [N, T] = [{n}, T], 1 or True at the "
            f"positions to keep (an attention mask); got {got}"
        )

    return mask.detach() != 0


def _mask_kind(t: int, p: int, pm_t: int | None, has_output_mask: bool) -> str:
    if pm_t is not None and t == pm_t:
        return "position_mask and output" if t == p else "position_mask"

    if has_output_mask or pm_t == p:
        return "output" if t == p else "examples with a kept output"

    return "none"


def make_plan(
    model: nn.Module,
    call: Call,
    inputs: Any,
    targets: Tensor | None,
    likelihood: Likelihood,
    *,
    method: Method,
    layers: Sequence[str] | None,
    fisher: FisherOption,
    mc_samples: int | None,
    form: FormOption,
    position_mask: Callable[[Any], Tensor] | None,
    dtype: torch.dtype,
    rules: Mapping[type[nn.Module], LayerRule],
) -> Plan:
    """The plan for `model` on one batch; see the module docstring for the rule."""

    _one_of("method", method, Method)
    _one_of("fisher", fisher, FisherOption)
    _one_of("form", form, FormOption)

    if method == "diagonal" and form != "auto":
        raise ValueError(f'form applies to method="kfac" only; got form={form!r}')

    if mc_samples is not None and mc_samples < 1:
        raise ValueError(f"mc_samples must be at least 1; got {mc_samples}")

    modules = dict(model.named_modules(remove_duplicate=False))

    if layers is not None:
        _check_names(model, modules, layers, rules)
        resolve(model, layers, rules)

    run = _probe(model, call, inputs, rules)
    f = run.output

    if not isinstance(f, Tensor):
        raise CaptureError(
            f"the model returned {type(f).__name__}; it must return one Tensor with the batch "
            f"on dim 0: pass forward= to pick it out (forward=lambda m, x: m(**x).logits for "
            f"a Hugging Face model)"
        )

    axes, _, p = output_layout(f, likelihood)
    k = math.prod(f.shape[a] for a in axes)

    chosen, uncovered = _layers(model, modules, run, layers, rules)

    pm_t = None

    if position_mask is not None:
        pm_t = check_position_mask(position_mask(inputs), f.shape[0]).shape[1]

    has_om = likelihood.output_mask(f, targets) is not None
    infos: dict[str, LayerInfo] = {}

    for name in chosen:
        sub = modules[name]
        rule = rules[type(sub)]
        ran = run.counts.get(id(sub), 0)

        if ran != 1:
            raise CaptureError(f"{name} ran {ran} times in the forward pass; it must run once")

        if id(sub) not in run.inputs:
            raise CaptureError(f"{name}: needs its input as the first positional tensor")

        if id(sub) not in run.reached:
            raise CaptureError(
                f"the output doesn't depend on {name}; leave it out of layers= (layers=None "
                f"leaves it out and lists it under uncovered)"
            )

        rule.check(sub, run.inputs[id(sub)], name)
        x = rule.inputs(sub, run.inputs[id(sub)])
        weight = sub.get_parameter("weight")
        bias = dict(sub.named_parameters(recurse=False)).get("bias")
        d_in = x.shape[-1]
        count = weight.numel() + (0 if bias is None else bias.numel())
        a = d_in + (bias is not None)
        t = x.shape[1]
        kind = _mask_kind(t, p, pm_t, has_om)
        infos[name] = LayerInfo(type(sub).__name__, t, count, a, weight.numel() // d_in, kind)

    kind, reason, samples, passes = _fisher(method, fisher, mc_samples, k, p, likelihood)

    if kind == "empirical" and targets is None:
        raise FactorError(
            'fisher="empirical" needs targets, and the batch has none: pass batches of '
            '(inputs, targets), or fisher="exact" or "mc"'
        )

    chosen_form: Literal["auto", "expand", "reduce"] | None = None
    form_reason = None

    if method == "kfac":
        chosen_form, form_reason = form, "given"
        r: dict[str, float] = {}

        if form == "auto":
            form_reason = _AUTO if p == 1 else _SEVERAL.format(p=p)

        if p == 1:
            r = _coherence(
                model,
                call,
                inputs,
                targets,
                likelihood,
                list(infos),
                kind,
                position_mask,
                dtype,
                rules,
            )

        for name, info in infos.items():
            implied = form if form != "auto" else form_for(r.get(name), p)
            infos[name] = replace(info, coherence=r.get(name), form=implied)

    if method == "kfac":
        entries = sum(i.a**2 + i.g**2 for i in infos.values())
    else:
        entries = sum(i.parameters for i in infos.values())

    return Plan(
        method=method,
        layers=infos,
        uncovered=uncovered,
        output_shape=tuple(f.shape),
        event_axes=axes,
        output_positions=p,
        fisher=kind,
        fisher_reason=reason,
        mc_samples=samples,
        form=chosen_form,
        form_reason=form_reason,
        backward_passes=passes,
        memory=entries * dtype.itemsize,
        dtype=dtype,
        training=any(m.training for m in model.modules()),
    )


def _fisher(
    method: Method,
    fisher: FisherOption,
    mc_samples: int | None,
    k: int,
    p: int,
    likelihood: Likelihood,
) -> tuple[Fisher, str, int | None, int]:
    """The Fisher, why, its MC samples, and the backward passes per batch."""

    exact = p * k
    kinds = likelihood.fishers()
    name = type(likelihood).__name__
    passes = f"{exact} backward pass{'es' if exact != 1 else ''} per batch"

    if fisher == "auto":
        kind: Fisher = "exact" if exact <= EXACT_MAX_PASSES else "mc"
        reason = f"{passes}, at most EXACT_MAX_PASSES = {EXACT_MAX_PASSES}"

        if kind == "mc":
            reason = f"exact would take {passes}, more than EXACT_MAX_PASSES = {EXACT_MAX_PASSES}"

        if kind not in kinds:
            raise FactorError(
                f"{name} gives fisher {_kinds(kinds)} only, and the default picked "
                f'fisher="{kind}": {reason}. Pass {_pass(kinds)}'
                + (f" to take them all ({passes})" if "exact" in kinds else "")
            )
    else:
        kind, reason = fisher, "given"

        if kind not in kinds:
            raise FactorError(
                f"{name} gives fisher {_kinds(kinds)} only; got fisher={kind!r}. "
                f"Pass {_pass(kinds)}"
            )

    if kind == "exact":
        return kind, reason, None, exact

    if kind == "mc":
        samples = mc_samples or MC_SAMPLES[method]

        return kind, reason, samples, samples

    return kind, reason, None, 1


_AUTO = f"one output position: reduce where r > REDUCE_COHERENCE = {REDUCE_COHERENCE}, else expand"
_SEVERAL = "expand: several output positions per example ({p})"


def form_for(r: float | None, p: int) -> Literal["expand", "reduce"] | None:
    """The form `form="auto"` takes for coherence `r` with `p` output positions per example.

    Reduce only for an output with one position and `r > REDUCE_COHERENCE`. With several
    output positions, upsampling makes neighbouring positions coherent (`r` 2 to 3 in a
    SegFormer head) while each still has its own output, and reduce, which sums over all of
    an example's positions, can make `G` 5 times too small.
    """

    if p != 1:
        return "expand"

    if r is None:
        return None

    return "reduce" if r > REDUCE_COHERENCE else "expand"


def _coherence(
    model: nn.Module,
    call: Call,
    inputs: Any,
    targets: Tensor | None,
    likelihood: Likelihood,
    layers: list[str],
    fisher: Fisher,
    position_mask: Callable[[Any], Tensor] | None,
    dtype: torch.dtype,
    rules: Mapping[type[nn.Module], LayerRule],
) -> dict[str, float]:
    """Each layer's coherence `r`, estimated from one backward pass.

    The pass backpropagates `sum_e xi_ne v_ne` with random signs `xi_ne`: in expectation its
    `||sum_t d||^2` and `sum_t ||d_t||^2` are those summed over the factors, so the ratio
    estimates `r`. Empty when there is no layer or the factors have negative signs.
    """

    if not layers:
        return {}

    negative = False

    def factors(f: Tensor) -> OutputFactors:
        nonlocal negative

        # On the batch's device, as the front door's own generator.
        gen = torch.Generator(device=f.device).manual_seed(0)
        fac = likelihood.factors(f, targets, fisher=fisher, generator=gen, grouping="full")
        shape = fac.vectors.shape[:2]
        xi = torch.randint(0, 2, shape, generator=gen, device=f.device).to(f.dtype) * 2 - 1

        if fac.signs is not None:
            negative = bool((fac.signs < 0).any())
            xi = xi * fac.signs.clamp_min(0).to(f.dtype).sqrt()

        v = torch.einsum("en,en...->n...", xi, fac.vectors.to(f.dtype))

        return OutputFactors(v.unsqueeze(0))

    pm = None if position_mask is None else position_mask(inputs)

    def masks_for(f: Tensor, positions: Mapping[str, int]) -> Masks:
        return build_masks(f, positions, likelihood, targets, pm)

    stats: dict[str, tuple[Tensor, Tensor]] = {}
    _run(
        model,
        None,
        inputs,
        factors,
        layers=layers,
        call=call,
        diagonal=False,
        kfac="expand",
        weights=None,
        masks_for=masks_for,
        dtype=dtype,
        rules=rules,
        check_reuse=False,
        create_graph=False,
        chunk_bytes=2**28,
        coherence=stats,
    )

    if negative:
        return {}

    return {name: ratio(summed, squares) for name, (summed, squares) in stats.items()}


def ratio(summed: Tensor, squares: Tensor) -> float:
    """`summed / squares` as a float; 1 when `squares` is 0 (no gradient reached the layer)."""

    return (summed / squares).item() if squares > 0 else 1.0


def _kinds(kinds: frozenset[Fisher]) -> str:
    return ", ".join(f'"{k}"' for k in sorted(kinds))


def _pass(kinds: frozenset[Fisher]) -> str:
    return " or ".join(f'fisher="{k}"' for k in sorted(kinds))


def _check_names(
    model: nn.Module,
    modules: Mapping[str, nn.Module],
    layers: Sequence[str],
    rules: Mapping[type[nn.Module], LayerRule],
) -> None:
    """Refuse a layer path that names no module, listing the paths that have a rule."""

    for name in layers:
        if name not in modules:
            known = [n for n, m in modules.items() if type(m) in rules]
            shown = ", ".join(repr(n) for n in known[:8]) + (", ..." if len(known) > 8 else "")
            raise UnsupportedLayerError(
                f"{name!r}: no such module in {type(model).__name__}; pass paths from "
                f"model.named_modules() with a rule: {shown or 'none'}. Leave layers=None "
                f"for the default, which hk.plan lists"
            )


def _layers(
    model: nn.Module,
    modules: Mapping[str, nn.Module],
    run: _Probe,
    layers: Sequence[str] | None,
    rules: Mapping[type[nn.Module], LayerRule],
) -> tuple[list[str], dict[str, str]]:
    """The layers to compute for, and every trainable parameter they leave, with the reason."""

    named = dict(model.named_parameters(remove_duplicate=False))
    names_of: dict[int, list[str]] = {}

    for pname, param in named.items():
        names_of.setdefault(id(param), []).append(pname)

    why: dict[str, str | None] = {}

    for path, sub in modules.items():
        why[path] = _why_not(path, sub, run, rules, names_of)

    chosen = list(layers) if layers is not None else [n for n, w in why.items() if w is None]
    covered = {_join(n, p) for n in chosen for p, _ in modules[n].named_parameters(recurse=False)}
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


def _why_not(
    path: str,
    sub: nn.Module,
    run: _Probe,
    rules: Mapping[type[nn.Module], LayerRule],
    names_of: Mapping[int, list[str]],
) -> str | None:
    """Why the default leaves module `path` out, or `None` when it takes it."""

    own = dict(sub.named_parameters(recurse=False))
    rule = rules.get(type(sub))

    if rule is None:
        return f"no rule for {type(sub).__name__}"

    if "weight" not in own or set(own) - {"weight", "bias"}:
        return f"a layer needs a weight and at most a bias; {path or 'the model'} has {sorted(own)}"

    if not all(p.requires_grad for p in own.values()):
        return "frozen"

    for p in own.values():
        others = [n for n in names_of[id(p)] if n.rpartition(".")[0] != path]

        if others:
            return f"tied: {sorted(names_of[id(p)])}"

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

    return None


def _join(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name
