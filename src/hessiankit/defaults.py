"""The defaults of the one-call functions, and `Plan`, which records every choice and why.

The defaults apply to `kfac`, `ekfac`, `diagonal`, `dense` and `estimate`. They depend on
the likelihood, the output's shape and, for KFAC's form, the output gradients on the first
batch, never on what the model is for:

- Fisher: exact factors when they take at most `EXACT_MAX_PASSES` backward passes per
  batch, else Monte Carlo with `MC_SAMPLES[method]` samples. Exact factors are grouped
  `"full"`, one pass per output position and entry of an event, for KFAC and the diagonal
  alike: that is the matrix MC estimates, so the result doesn't change its target at the
  threshold. `"empirical"` is used only when given.
- KFAC form: `"expand"` on every layer when the output has several positions per example
  (tokens, pixels). With one, per layer, from the coherence `r` of its output gradients on
  the first batch, which measures how much they agree across the layer's positions:
  `sum_n w_n sum_e ||sum_t d_nte||^2` over
  `sum_n w_n sum_e sum_t ||d_nte||^2` (the trace of reduce's `G` over expand's):
  `"reduce"` when `r > REDUCE_COHERENCE`, as when positions are pooled into the output (a
  pooled CNN, a head averaged over tokens), where expand would shrink `G` by up to `T`.
  Else `"expand"`: only one position reaches the output (a last-token head), or the
  positions cancel (a pair `r(a) - r(b)`, attention keys, whose gradients sum to zero over
  the positions). `A` includes only the positions where a layer's output gradient is
  nonzero, so a last-token head gets its last token's `A`.
  A given `"expand"` or `"reduce"` applies to every layer, and a mapping by layer path to
  the layers it lists; a given `"reduce"` warns for a layer whose `r` is below
  `REDUCE_CANCEL_RATIO`.
- Layers: every module whose class, or a parent class, has a rule, whose own parameters all
  require grad, which ran exactly once in a forward on the first batch, which the output
  depends on, and none of whose parameters is shared with another module. For a module
  whose rule came from a parent class, autograd's weight gradient on that forward must
  match the one the rule builds from the layer's input and output gradient; a subclass
  whose output isn't its parent's (a norm with a fused activation) fails this and is left
  out. Every other trainable parameter is reported with the reason.
"""

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from types import MappingProxyType
from typing import Any, Literal, get_args

import torch
from torch import Tensor, nn

from hessiankit._capture import Stacked, check_stacked, resolve, unstack
from hessiankit._form import (
    AUTO_REASON,
    CLOSE_CALL,
    SEVERAL_REASON,
    Coherence,
    Form,
    close_call,
    form_for,
    given_forms,
    ratio,
)
from hessiankit._layers import Call, candidates, check_names, choose, probe
from hessiankit.compute import Masks, _check_one_hot, _check_reductions, _run, layer_view
from hessiankit.errors import CaptureError, ConfigurationError, FactorError
from hessiankit.factors import Fisher, Grouping, OutputFactors
from hessiankit.likelihoods import Likelihood
from hessiankit.reductions import KFAC, Dense, Diagonal, KFACType, Layer, Reduction
from hessiankit.rules import LayerRule, _rule_for, one_hot, transposed

Method = Literal["kfac", "ekfac", "diagonal", "dense", "estimate"]
"""What to compute: KFAC factors, EKFAC (two passes), the exact GGN diagonal,
a dense GGN block per layer, or the reductions given to `hk.estimate`."""

KFAC_METHODS = ("kfac", "ekfac")
"""The methods that compute KFAC factors, with its form rule: EKFAC's first pass is KFAC."""

EXACT_MAX_PASSES = 64
"""Exact factors when they take at most this many backward passes per batch, else MC."""

MC_SAMPLES: Mapping[str, int] = MappingProxyType(
    {"kfac": 4, "ekfac": 32, "diagonal": 32, "dense": 32, "estimate": 32}
)
"""Monte Carlo samples per example by method, unless `mc_samples` is given.

`hk.estimate` takes the diagonal's count: it can't know what a reduction needs, and a
per-parameter quantity needs the most. `hk.ekfac` takes it too, for both passes: its scale
is a per-parameter quantity, the diagonal in another basis. `hk.dense` takes it as well,
so its diagonal is `hk.diagonal`'s with the same draws.

Measured against the exact factors on small test models (a conv denoiser, a segmentation
net), over 5 seeds: KFAC's diagonal correlates 0.99 with the exact one at 4 samples, and
0.93 to 0.95 at 1 (0.85 on a bad seed). The diagonal correlates at least 0.95 at 32
samples on these and a small causal LM (without its output layer), against 0.79 to 0.95
at 8.
"""

DENSE_MAX_ENTRIES = 2**27
"""`hk.dense` refuses blocks of more than this many entries in all: 1 GiB in float64.

A layer's block holds `P^2` entries, `P` its parameter count. `hk.estimate` with
`hk.Dense()` has no such limit.
"""

FisherOption = Literal["auto", "exact", "mc", "empirical"]
"""The `fisher` argument of `kfac` and the other one-call functions.

`"auto"` picks exact or MC by the number of backward passes exact factors take."""

FormOption = Literal["auto", "expand", "reduce"]
"""One KFAC form for every layer: `"auto"` picks expand or reduce per layer by its coherence."""


def _close_call_line(close: Mapping[str, "LayerInfo"]) -> str:
    """The plan's note on the layers where the better form is unclear.

    It gives the `form` mapping that flips each of them to the other form, one entry per
    line when one line would be long.
    """

    low, high = (f"{v:g}" for v in CLOSE_CALL)
    flip = {n: "reduce" if i.form == "expand" else "expand" for n, i in close.items()}
    entries = [f'"{n}": "{f}"' for n, f in flip.items()]
    head = f"* the better form is unclear where {low} <= r <= {high} (marked *); to flip them:"
    line = f"{head} form={{{', '.join(entries)}}}"

    if len(line) <= 100:
        return line

    body = "".join(f"\n      {e}," for e in entries)

    return f"{head}\n  form={{{body}\n  }}"


def _one_of(name: str, value: object, options: Any) -> None:
    """Raise `ConfigurationError` unless `value` is one of the `Literal` `options`."""

    allowed = get_args(options)

    if isinstance(value, bool) or value not in allowed:
        raise ConfigurationError(
            f"{name} must be one of {', '.join(map(repr, allowed))}; got {value!r}"
        )


@dataclass(frozen=True)
class LayerInfo:
    """One layer that `kfac`, `diagonal` or another one-call function computes for.

    Attributes:
        type: The module's type name, `"Linear"` say.
        positions: `T`, the positions per example of its input on the first batch (tokens,
            pixels of a convolution's output; 1 for `[N, D]`).
        num_parameters: The number of entries of its weight and bias.
        a: The size of KFAC's input factor `A`, the bias column included; per group for a
            grouped convolution.
        g: The size of KFAC's output-gradient factor `G`; per group (`D_out / G`) when
            `groups > 1`.
        mask: Which mask applies to its positions: `"position_mask"` (removes them, output
            gradients included), `"output"` (the likelihood's output mask, which leaves
            positions with void labels out of `A` and `T_n` but keeps their output
            gradients), `"position_mask and output"` (both), `"examples with a kept output"`
            (all its positions, of the examples with an unmasked output), or `"none"`.
        coherence: KFAC's `r`, estimated from one backward pass of a random combination of
            the first batch's output factors; `None` for the diagonal, for an output with
            several positions per example, or when the factors have negative signs (KFAC
            doesn't take those).
        form: The KFAC form `r` implies under `form="auto"`, or the given form; `None` for
            the diagonal. `kfac` decides on the first batch's exact `r`, which can differ
            from this estimate near `REDUCE_COHERENCE`.
        groups: `G`, KFAC's pairs of factors: a grouped convolution's `groups`, else 1.
        close_call: Whether `"auto"` picked this layer's form with one output position and
            `r` in `[2, 8]`, where the better form is unclear. `str(plan)` marks the layer
            with `*` and prints the `form` mapping that gives each marked layer the other.
    """

    type: str
    positions: int
    num_parameters: int
    a: int
    g: int
    mask: str
    coherence: float | None = None
    form: Literal["expand", "reduce"] | None = None
    groups: int = 1
    close_call: bool = False


@dataclass(frozen=True)
class Plan:
    """What a one-call function would compute on a batch, and why.

    The one-call functions are `hk.kfac`, `hk.ekfac`, `hk.diagonal`, `hk.dense` and
    `hk.estimate`.
    `str(plan)` gives a short table.

    Attributes:
        method: `"kfac"`, `"ekfac"` (KFAC's choices, for two passes), `"diagonal"`,
            `"dense"`, or `"estimate"` for the reductions of `hk.estimate`
            (`plan(reductions=...)`).
        layers: The layers, by path, in the model's order.
        uncovered: Trainable parameters no layer covers, by name, each with the reason.
        output_shape: The output's shape on the batch.
        event_axes: The likelihood's event axes of the output.
        output_positions: `P`, the output's positions per example: the product of the sizes
            of its axes that are neither the batch nor an event axis.
        fisher: `"exact"`, `"mc"` or `"empirical"`.
        fisher_reason: Why: `"given"`, or the count against `EXACT_MAX_PASSES`.
        mc_samples: The samples per example for `"mc"`, else `None`.
        form: KFAC's `"auto"` (per layer, see `LayerInfo.form`; also with a form by layer
            path, which the other layers take by the rule), `"expand"` or `"reduce"`;
            `None` for the diagonal.
        form_reason: The rule, or `"given"`, with the count of layers given by path; `None`
            for the diagonal.
        backward_passes: Backward passes of the batch, one per output factor.
        memory: Bytes of the result in `dtype`. For `"estimate"`, the bytes of the tensors
            in the states `init` returns (on the meta device, so nothing is allocated);
            `None` when an `init` doesn't run there; `memory_note` says why.
        memory_note: Why `memory` is `None`: an `init` that needs data, which a meta
            tensor doesn't have, or the exception an `init` raised, with the reduction's
            name. `None` when `memory` is known.
        dtype: The dtype the results are summed in.
        training: Whether some module of the model is in training mode. The one-call
            functions run the model as it is; `str(plan)` then
            adds a note to call `model.eval()`.
        reductions: The names of the reductions, for `"estimate"`; else empty.
        grouping: How exact factors of several positions are grouped: `"full"`, or
            `"columns"` when the reductions ask for it (`Requirements.grouping`).
        signed: Whether the exact factors on the batch have negative signs (the Hessian of
            a loss that isn't convex), which `hk.kfac` and `hk.ekfac` refuse; `str(plan)`
            then adds a note. Checked by `hk.plan` for `"kfac"` and `"ekfac"` only.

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
    memory: int | None
    dtype: torch.dtype
    memory_note: str | None = None
    training: bool = False
    reductions: tuple[str, ...] = ()
    grouping: Grouping = "full"
    signed: bool = False

    def __str__(self) -> str:
        p = self.output_positions
        method = self.method

        if self.reductions:
            method += f" ({', '.join(self.reductions)})"

        lines = [
            f"hk.plan: {method} on output {list(self.output_shape)}, event axes "
            f"{self.event_axes}, {p} position{'s' if p != 1 else ''} per example"
        ]

        kfac = self.method in KFAC_METHODS
        header = ["layer", "type", "T", "params"]
        header += ["A", "G", "r", "form"] if kfac else []
        rows = [header + ["mask"]]

        for name, info in self.layers.items():
            row = [name, info.type, str(info.positions), str(info.num_parameters)]

            if kfac:
                r = "-" if info.coherence is None else f"{info.coherence:.2f}"
                times = f" x{info.groups}" if info.groups > 1 else ""
                mark = "*" if info.close_call else ""
                row += [f"{info.a}{times}", f"{info.g}{times}", r, f"{info.form or '-'}{mark}"]

            rows.append(row + [info.mask])

        widths = [max(len(r[i]) for r in rows) for i in range(len(header))]
        lines += [
            "  ".join(c.ljust(w) for c, w in zip(r, widths, strict=False)) + "  " + r[-1]
            for r in rows
        ]

        if not self.layers:
            lines.append("(no layer)")

        close = {n: i for n, i in self.layers.items() if i.close_call}

        if close:
            lines.append(_close_call_line(close))

        if self.uncovered:
            lines.append("uncovered (trainable, not computed):")
            width = max(map(len, self.uncovered))
            lines += [f"  {n.ljust(width)}  {why}" for n, why in self.uncovered.items()]

        samples = ""

        if self.mc_samples is not None:
            samples = f", {self.mc_samples} sample{'s' if self.mc_samples != 1 else ''}"

        grouping = f", grouped {self.grouping}" if self.grouping != "full" else ""
        lines.append(f"fisher: {self.fisher}{samples}{grouping} ({self.fisher_reason})")

        if self.form is not None:
            lines.append(f"form: {self.form} ({self.form_reason})")

        if self.form == "auto" and self.output_positions == 1:
            lines.append(
                "r: estimated from one backward pass (T when positions pool, 0 when they cancel)"
            )

        lines.append(f"backward passes per batch: {self.backward_passes}")

        if self.method == "ekfac":
            lines.append(
                "two passes over the batches: KFAC, then the scale in its eigenbases, with "
                "the same Fisher, samples and draws"
            )

        entries = sum(i.num_parameters**2 for i in self.layers.values())

        if self.method == "dense":
            lines.append(
                f"dense: {entries:,} entries in all, at most DENSE_MAX_ENTRIES = "
                f"{DENSE_MAX_ENTRIES:,}"
            )

        dtype = str(self.dtype).removeprefix("torch.")
        size = f"unknown ({self.memory_note or META_REASON})"

        if self.memory is not None:
            size = _bytes(self.memory)

        lines.append(f"memory: {size} in {dtype}")

        if self.training:
            lines.append(
                "note: the model is in training mode, so batch statistics couple the examples "
                "and dropout is random; call model.eval() first"
            )

        if self.method == "dense" and entries > DENSE_MAX_ENTRIES:
            lines.append(
                "note: the blocks have more than DENSE_MAX_ENTRIES entries, which hk.dense "
                "refuses; pass layers= with fewer layers, or hk.estimate with hk.Dense()"
            )

        if self.signed:
            lines.append(
                f"note: the exact factors have negative signs, which hk.{self.method} refuses; "
                f'pass fisher="empirical", or a Fisher through hk.FromHessian'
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
    """`masks`, `output_mask` and `event_axes` for `compute`, and masks for counting only.

    The position mask `[N, T]` removes the masked positions of every layer with `T`
    positions (padding is as if never there); when the output has `T` positions too, it
    masks the output as well, together with the likelihood's output mask. Void labels only
    change what is counted: a layer with the output's positions leaves the positions with
    void labels out of KFAC's `A` and `T_n`, and every layer leaves out the examples without
    an unmasked output. Output gradients stay, since a position with a void label can feed
    the kept outputs. A layer with neither the output's positions, nor one, counts all its
    positions of the examples with an unmasked output.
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
    form: Form,
    position_mask: Callable[[Any], Tensor] | None,
    dtype: torch.dtype,
    rules: Mapping[type[nn.Module], LayerRule],
    reductions: Mapping[str, Reduction] | None = None,
    coherence: bool = True,
    stacked: Stacked | None = None,
) -> Plan:
    """The plan for `model` on one batch; see the module docstring for the rule.

    `reductions` are those of `hk.estimate`, with `method="estimate"`. `coherence=False`
    skips the backward pass that estimates KFAC's `r`: `kfac` measures it on the first batch
    anyway.
    """

    _one_of("method", method, Method)
    _one_of("fisher", fisher, FisherOption)
    if isinstance(form, Mapping):
        for name, value in form.items():
            _one_of(f"form[{name!r}]", value, KFACType)
    else:
        _one_of("form", form, FormOption)

    if method not in KFAC_METHODS and (isinstance(form, Mapping) or form != "auto"):
        raise ConfigurationError(
            f'form applies to method="kfac" or "ekfac" only; got form={form!r}'
        )

    if (method == "estimate") != (reductions is not None):
        raise ConfigurationError(
            'method="estimate" goes with reductions=, and reductions= with no other method; '
            f"got method={method!r} and reductions={reductions!r}"
        )

    grouping: Grouping = "full"

    if reductions is not None:
        _check_reductions(reductions)
        grouping = _grouping(reductions)

    if mc_samples is not None and (not isinstance(mc_samples, int) or isinstance(mc_samples, bool)):
        raise ConfigurationError(f"mc_samples must be an int; got {mc_samples!r}")

    if mc_samples is not None and mc_samples < 1:
        raise ConfigurationError(f"mc_samples must be at least 1; got {mc_samples}")

    if mc_samples is not None and fisher in ("exact", "empirical"):
        raise ConfigurationError(
            f'mc_samples applies to fisher="mc" only; got fisher={fisher!r} and '
            f'mc_samples={mc_samples}. Drop mc_samples, or pass fisher="mc"'
        )

    modules = dict(model.named_modules(remove_duplicate=False))
    without_ids = _without_ids(method, reductions)

    if layers is not None:
        check_names(model, modules, layers, rules)
        _check_one_hot(resolve(model, layers, rules), _shown_reductions(method, reductions))

    run = probe(model, call, inputs, rules)
    f = run.output

    if not isinstance(f, Tensor):
        raise CaptureError(
            f"the model returned {type(f).__name__}; it must return one Tensor with the batch "
            f"on dim 0: pass forward= to pick it out (forward=lambda m, x: m(**x).logits for "
            f"a Hugging Face model)"
        )

    axes, _, p = output_layout(f, likelihood)
    k = math.prod(f.shape[a] for a in axes)

    chosen, uncovered = choose(
        model,
        modules,
        run,
        layers,
        rules,
        without_ids=without_ids,
        copies=stacked if isinstance(stacked, Mapping) else {},
    )
    copies_of = check_stacked(stacked, chosen)

    pm_t = None

    if position_mask is not None:
        pm_t = check_position_mask(position_mask(inputs), f.shape[0]).shape[1]

    has_om = likelihood.output_mask(f, targets) is not None
    infos: dict[str, LayerInfo] = {}
    specs: dict[str, Layer] = {}

    for name in chosen:
        sub = modules[name]
        rule = _rule_for(sub, rules)
        assert rule is not None  # resolve() refused a given layer without one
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
        x = unstack(name, rule.inputs(sub, run.inputs[id(sub)]), f.shape[0], copies_of.get(name, 1))
        has_bias = dict(sub.named_parameters(recurse=False)).get("bias") is not None
        spec = layer_view(
            name,
            sub,
            sub.get_parameter("weight"),
            has_bias,
            x,
            dtype,
            torch.device("meta"),
            transposed(rule),
            one_hot(rule),
        )
        specs[name] = spec
        infos[name] = LayerInfo(
            type(sub).__name__,
            x.shape[1],
            spec.num_parameters,
            spec.d_in + spec.has_bias,
            spec.d_out // spec.groups,
            _mask_kind(x.shape[1], p, pm_t, has_om),
            groups=spec.groups,
        )

    kind, reason, samples, passes = _fisher(
        method, fisher, mc_samples, k, p if grouping == "full" else 1, likelihood
    )

    if kind == "empirical" and targets is None:
        raise FactorError(
            'fisher="empirical" needs targets, and the batch has none: pass batches of '
            '(inputs, targets), or fisher="exact" or "mc"'
        )

    chosen_form: FormOption | None = None
    form_reason = None
    signed = False

    if method in KFAC_METHODS:
        given = given_forms(form, infos)
        unknown = [n for n in given if n not in infos]

        if unknown:
            raise ConfigurationError(
                f"form names {', '.join(map(repr, unknown))}, which "
                f"{'is not a layer' if len(unknown) == 1 else 'are not layers'} computed "
                f"for; the layers are {list(infos)}"
            )

        chosen_form, form_reason = ("auto", None) if isinstance(form, Mapping) else (form, "given")
        r: dict[str, float] = {}

        if chosen_form == "auto":
            form_reason = AUTO_REASON if p == 1 else SEVERAL_REASON.format(p=p)

        if isinstance(form, Mapping) and form:
            form_reason = f"{form_reason}; given for {len(form)} by layer"

        if p == 1 and coherence:
            r, signed = _coherence(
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
                stacked,
            )

        # Only hk.plan looks: kfac and ekfac raise on negative signs on the first batch.
        if p != 1 and coherence and kind == "exact":
            fac = likelihood.factors(f, targets, fisher="exact", grouping=grouping)
            signed = fac.signs is not None and bool((fac.signs < 0).any())

        for name, info in infos.items():
            implied = given.get(name) or form_for(r.get(name), p)
            close = name not in given and close_call(r.get(name), p)
            infos[name] = replace(info, coherence=r.get(name), form=implied, close_call=close)

    memory: int | None = None
    memory_note: str | None = None

    if method == "kfac":
        memory = sum(i.groups * (i.a**2 + i.g**2) for i in infos.values()) * dtype.itemsize
    elif method == "ekfac":
        # The factors, their bases of the same sizes, and the scale.
        sizes = (i.groups * (2 * i.a**2 + 2 * i.g**2 + i.a * i.g) for i in infos.values())
        memory = sum(sizes) * dtype.itemsize
    elif method == "diagonal":
        memory = sum(i.num_parameters for i in infos.values()) * dtype.itemsize
    elif method == "dense":
        memory = sum(i.num_parameters**2 for i in infos.values()) * dtype.itemsize
    elif reductions is not None:
        memory, memory_note = _memory(reductions, specs.values())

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
        memory=memory,
        memory_note=memory_note,
        dtype=dtype,
        training=any(m.training for m in model.modules()),
        reductions=tuple(reductions or ()),
        grouping=grouping,
        signed=signed,
    )


def _without_ids(method: Method, reductions: Mapping[str, Reduction] | None) -> str | None:
    """A requested reduction that doesn't take token ids, as the reasons name it, or `None`."""

    if reductions is not None:
        lacking = [type(r).__name__ for r in reductions.values() if not r.requires.one_hot]

        return lacking[0] if lacking else None

    return {"kfac": "KFAC", "ekfac": "EKFAC", "dense": "Dense"}.get(method)


def _shown_reductions(
    method: Method, reductions: Mapping[str, Reduction] | None
) -> Mapping[str, Reduction]:
    """The reductions `method` runs, for `_check_one_hot`'s message before any pass."""

    if reductions is not None:
        return reductions

    shown: dict[Method, tuple[str, Reduction]] = {
        "kfac": ("kron", KFAC("expand")),
        "ekfac": ("kron", KFAC("expand")),
        "dense": ("dense", Dense()),
        "diagonal": ("diagonal", Diagonal()),
    }
    name, reduction = shown[method]

    return {name: reduction}


def check_dense_size(
    model: nn.Module,
    layers: Sequence[str] | None,
    rules: Mapping[type[nn.Module], LayerRule],
    dtype: torch.dtype,
) -> None:
    """Refuse dense blocks of more than `DENSE_MAX_ENTRIES` entries, before any forward pass.

    The sizes come from the parameters alone. With `layers=None` they are those of every
    module the default can take without a forward pass (`candidates`), a superset of the
    default's layers. A given path that names no module is left to the later checks, which
    raise.

    Raises:
        ConfigurationError: The blocks need more than `DENSE_MAX_ENTRIES` entries in all.
    """

    modules = dict(model.named_modules(remove_duplicate=False))
    chosen = candidates(model, rules, ids=False) if layers is None else {}

    if layers is not None:
        chosen = {name: modules[name] for name in layers if name in modules}

    sizes: dict[str, int] = {}

    for name, module in chosen.items():
        own = dict(module.named_parameters(recurse=False))
        sizes[name] = sum(own[p].numel() for p in ("weight", "bias") if p in own)

    entries = sum(p**2 for p in sizes.values())

    if entries <= DENSE_MAX_ENTRIES:
        return

    shown = 3
    largest = sorted(sizes.items(), key=lambda item: -item[1])
    listed = ", ".join(f"{name!r}: {p}" for name, p in largest[:shown])
    more = f", and {len(largest) - shown} more" if len(largest) > shown else ""

    if layers is None:
        which = "the modules the default may take (judged without a forward pass)"
    else:
        which = "the given layers"

    raise ConfigurationError(
        f"hk.dense would hold {entries:,} entries ({_bytes(entries * dtype.itemsize)} in "
        f"{str(dtype).removeprefix('torch.')}), more than DENSE_MAX_ENTRIES = "
        f"{DENSE_MAX_ENTRIES:,}. Each layer's block is P x P; the largest P of "
        f"{which}: {listed}{more}. Pass layers= with fewer or smaller layers (the last "
        f'layer, say), or call hk.estimate with {{"dense": hk.Dense()}} to go past the limit'
    )


def _grouping(reductions: Mapping[str, Reduction]) -> Grouping:
    """The grouping the reductions ask for; `"full"` when none does.

    Raises:
        ConfigurationError: Two reductions ask for different groupings.
    """

    asked = {name: r.requires.grouping for name, r in reductions.items()}
    kinds = {g for g in asked.values() if g is not None}

    if len(kinds) > 1:
        raise ConfigurationError(
            f"the reductions ask for different groupings of the exact factors: "
            f"{ {n: g for n, g in asked.items() if g is not None} }; run them in separate calls"
        )

    return kinds.pop() if kinds else "full"


def _memory(
    reductions: Mapping[str, Reduction], layers: Iterable[Layer]
) -> tuple[int | None, str | None]:
    """The bytes of the tensors in the states `init` gives, run on the meta device.

    Returns:
        The bytes, or `None` with the reason: an `init` that needs data, which a meta
        tensor doesn't have, or the exception another `init` raised.
    """

    total = 0

    for layer in layers:
        for name, r in reductions.items():
            try:
                state = r.init(layer)
            except Exception as error:  # noqa: BLE001 (shown in the plan; compute raises it)
                # torch's errors for data a meta tensor lacks name the device (`.item()`,
                # copies, NumPy); any other error is the reduction's, and is shown.
                meta = isinstance(error, RuntimeError | NotImplementedError | TypeError)

                if meta and "meta" in str(error).lower():
                    return None, META_REASON

                return None, _raised(name, error)

            total += _nbytes(state)

    return total, None


META_REASON = "an init doesn't run on the meta device"


def _raised(name: str, error: Exception) -> str:
    return f"reductions[{name!r}].init raised {type(error).__name__}: {error}"


def _nbytes(state: Any) -> int:
    """The bytes of the tensors in a state: a tensor, a dataclass, a mapping or a sequence."""

    if isinstance(state, Tensor):
        return state.numel() * state.element_size()

    if is_dataclass(state) and not isinstance(state, type):
        return sum(_nbytes(getattr(state, f.name)) for f in fields(state))

    if isinstance(state, Mapping):
        return sum(_nbytes(v) for v in state.values())

    if isinstance(state, list | tuple):
        return sum(_nbytes(v) for v in state)

    return 0


def _fisher(
    method: Method,
    fisher: FisherOption,
    mc_samples: int | None,
    k: int,
    p: int,
    likelihood: Likelihood,
) -> tuple[Fisher, str, int | None, int]:
    """The Fisher, why, its MC samples, and the backward passes per batch."""

    exact = p * k  # grouped "full"; the caller passes p = 1 for "columns"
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
    stacked: Stacked | None,
) -> tuple[dict[str, float], bool]:
    """Each layer's coherence `r` from one backward pass, and whether the factors are signed.

    The pass backpropagates `sum_e xi_ne v_ne` with random signs `xi_ne`: in expectation its
    `||sum_t d||^2` and `sum_t ||d_t||^2` are those summed over the factors, so the ratio
    estimates `r`. Empty when there is no layer or the factors have negative signs.
    """

    if not layers:
        return {}, False

    negative = False

    def factors(f: Tensor) -> OutputFactors:
        nonlocal negative

        # On the batch's device, as the generator kfac makes.
        gen = torch.Generator(device=f.device).manual_seed(0)
        fac = likelihood.factors(f, targets, fisher=fisher, generator=gen, grouping="full")
        shape = fac.shape[:2]
        # The sum over the factors in at least float32, rounded once at the end.
        work = torch.promote_types(f.dtype, torch.float32)
        xi = torch.randint(0, 2, shape, generator=gen, device=f.device).to(work) * 2 - 1

        if fac.signs is not None:
            negative = bool((fac.signs < 0).any())
            xi = xi * fac.signs.clamp_min(0).to(work).sqrt()

        v = fac._cast(work).combine(xi)

        return OutputFactors(v.unsqueeze(0).to(f.dtype))

    pm = None if position_mask is None else position_mask(inputs)

    def masks_for(f: Tensor, positions: Mapping[str, int]) -> Masks:
        return build_masks(f, positions, likelihood, targets, pm)

    result = _run(
        model,
        None,
        inputs,
        factors,
        layers=layers,
        call=call,
        reductions={"coherence": Coherence()},
        weights=None,
        masks_for=masks_for,
        dtype=dtype,
        rules=rules,
        check_reuse=False,
        create_graph=False,
        stacked=stacked,
    )

    if negative:
        return {}, True

    return {name: ratio(*sums) for name, sums in result.extra["coherence"].items()}, False


def _kinds(kinds: frozenset[Fisher]) -> str:
    return ", ".join(f'"{k}"' for k in sorted(kinds))


def _pass(kinds: frozenset[Fisher]) -> str:
    return " or ".join(f'fisher="{k}"' for k in sorted(kinds))
