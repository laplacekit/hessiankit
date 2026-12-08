"""`compute`: one forward, one backward pass per output factor, and the reductions."""

import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any, get_args

import torch
from torch import Tensor, nn
from torch.func import functional_call

from hessiankit._capture import (
    Resolved,
    Stacked,
    _reuse_tolerance,
    _skips_reuse_check,
    backward,
    check_stacked,
    forward,
    parameters,
    resolve,
    unstack,
)
from hessiankit._capture import check_reuse as reuse_check
from hessiankit._form import REDUCE_CANCEL_RATIO, Coherence, ratio, warn_cancel
from hessiankit._reduce import check_output_mask, check_weights, counted, layer_masks
from hessiankit.errors import (
    ArgumentTypeError,
    ConfigurationError,
    FactorError,
    HessiankitWarning,
    UnsupportedLayerError,
)
from hessiankit.factors import OutputFactors
from hessiankit.reductions import (
    EKFAC,
    KFAC,
    APositions,
    Capture,
    ConvGroups,
    Dense,
    Diagonal,
    KFACType,
    Layer,
    Reduction,
)
from hessiankit.results import Result
from hessiankit.rules import DEFAULT_RULES, LayerRule, one_hot, transposed


def compute(
    module: nn.Module,
    params: Mapping[str, Tensor] | None,
    inputs: Any,
    factors: Callable[[Tensor], OutputFactors],
    *,
    layers: Sequence[str],
    call: Callable[[Mapping[str, Tensor], Any], Tensor] | None = None,
    diagonal: bool = False,
    kfac: KFACType | None = None,
    weights: Tensor | None = None,
    masks: Mapping[str, Tensor] | None = None,
    output_mask: Tensor | None = None,
    event_axes: tuple[int, ...] | None = None,
    dtype: torch.dtype | None = None,
    rules: Mapping[type[nn.Module], LayerRule] = DEFAULT_RULES,
    check_reuse: bool = True,
    create_graph: bool = False,
    chunk_bytes: int = 2**28,
    a_positions: APositions | None = None,
    conv_groups: ConvGroups | None = None,
    reductions: Mapping[str, Reduction] | None = None,
    stacked: Stacked | None = None,
) -> Result:
    """The exact GGN diagonal, the KFAC factors, or any reduction, of a batch, by layer.

    The model runs once, with forward hooks on the requested layers. Each output factor is
    then backpropagated, and each layer's rule turns its input and output gradient into the
    canonical form the reductions use: inputs `x_nt` and output gradients `d_nte` at
    positions `t`. Each reduction folds them into its per-batch sum, layer by layer (see
    `Reduction` and `Capture`); `diagonal=True` and `kfac=` are short for the built-in ones,
    `reductions={"diagonal": hk.Diagonal(chunk_bytes)}` and
    `reductions={"kron": hk.KFAC(kfac, a_positions, conv_groups)}`.

    With output factors `v_ne` and signs `s_ne`, the diagonal of a layer's parameter is
    `sum_n w_n sum_e s_ne (J_n^T v_ne)^2`, `J_n` the Jacobian of example `n`'s output in that
    parameter. The KFAC factors are, with `m_nt` the count mask (`Capture.count_mask`),
    `T_n` the counted positions of example `n`, `xbar_n` the mean of its counted inputs, and
    `d_nte` zero at the positions `masks` removes,

    - expand: `A = sum_n w_n / T_n sum_t m_nt x_nt x_nt^T`,
      `G = sum_n w_n sum_t sum_e d_nte d_nte^T`;
    - reduce: `A = sum_n w_n xbar_n xbar_n^T`,
      `G = sum_n w_n sum_e (sum_t d_nte)(sum_t d_nte)^T`.

    Results are sums; divide by `total_weight` for the per-example average. Masks and
    weights follow two rules: a weight `k` is the example repeated `k` times, and a masked
    position contributes nothing to the results, to `T_n` or to `total_weight` (an example
    with no unmasked position is left out). A mask derived from `output_mask` is weaker: it
    leaves output gradients alone (see `output_mask`). It works under `torch.no_grad()`,
    with `create_graph` too. The model runs in the mode it is in: call `module.eval()`
    first, or batch statistics couple the examples and dropout makes the result random (a
    module in training mode gets a `HessiankitWarning`).

    Each requested layer must see the examples in the output's order: row `n` of its input
    and of its output gradient belongs to example `n`, row `n` of the output. Only the
    count of rows is checked. A model that reorders the batch, as `lin(x.flip(0)).flip(0)`
    does, passes, and its weights, masks and `output_mask` then go to the wrong rows; the
    sums without them don't depend on the order. Likewise, `output_mask` takes a layer's
    positions to be the output's when their counts match (see `output_mask`).

    Args:
        module: The model. It is never changed, buffers included, and needs no
            `requires_grad`.
        params: Parameters by full dotted name (as `named_parameters(remove_duplicate=False)`
            gives them), overriding the module's own. `None` uses the module's.
        inputs: What the model takes.
        factors: Called with the outputs `[N, *output_shape]`, detached unless
            `create_graph`; returns their output factors `[E, N, *output_shape]`.
        layers: Module paths of the layers to compute for, as `named_modules` gives them.
        call: Runs the model as `call(params, inputs)`, `params` holding every parameter
            and buffer name of the module. The buffers are clones, so the module's own never
            change, as long as `call` runs the model with the dict it gets: a `call` that
            uses the module's own buffers can update them (a BatchNorm in train mode). It
            must return one Tensor with the batch on dim 0. The default is
            `torch.func.functional_call(module, params, (inputs,))`.
        diagonal: Compute the exact GGN diagonal (`hk.Diagonal`).
        kfac: Compute the KFAC factors (`hk.KFAC`), `"expand"` or `"reduce"`. Takes positive
            signs only. A layer in the reduce form, here or in a `KFAC` in `reductions`,
            whose output gradients cancel over its positions in the batch (coherence
            `r < REDUCE_CANCEL_RATIO`, see `LayerKron.coherence`) gets a
            `HessiankitWarning`: its `G` is close to zero.
        weights: Example weights `[N]`, not negative. `None` weighs every example 1.
        masks: Position masks by layer path, `[N, T]` of bool or 0 and 1 at the layer's
            positions (1 keeps). A masked position is removed, as padding should be: it adds
            nothing to the layer's results and its output gradients are zeroed. A layer without
            an entry is unmasked, unless `output_mask` is given.
        output_mask: Boolean mask over the output's positions, with one axis per output
            axis: the output's size on the batch and position axes and 1 on every event
            axis (`[N, 1, H, W]` for logits `[N, C, H, W]`, `[N, T, 1]` for `[N, T, C]`,
            `[N, 1]` for `[N, C]`). Its positions, `P` of them, are the axes after `N` in
            row-major order. It zeroes the output factors at masked positions. For a layer
            with no entry in `masks` it also leaves the masked positions out of `A` and
            `T_n` when the layer has as many positions as the output (`T = P`), its
            positions taken to be the output's in the same row-major order, and it drops
            the examples with no unmasked position when the layer has one. It never zeroes
            a layer's output gradients: a position without a loss can still feed the kept
            outputs (attention, a 3x3 convolution), so the diagonal is exact for the masked
            loss and `G` is its KFAC. With a position axis of size 1, shapes can't tell it
            from an event axis, so the mask must be 1 on every event axis.
        event_axes: The output's event axes, non-negative, as a likelihood's `event_axes`
            gives them. When given, `output_mask` must be size 1 exactly on these axes and of the
            output's size on the others, which are its positions; `()` makes every entry a
            position (`hk.Bernoulli`). `None` takes any mask of the form above.
        dtype: The dtype the results are summed in. Defaults to the output's, promoted to at
            least float32: float32 for a bfloat16 or float16 output.
        rules: Layer rules by module type. A module takes the rule of the first class in
            its MRO that `rules` lists.
        check_reuse: Run the gradient check: for each layer, on the first output factor
            that gives it a usable gradient, check that its autograd gradient equals the one
            rebuilt from its input and output gradient. A factor whose gradients are zero, or
            below the normal range of the model's dtype, is skipped; a float16 layer whose
            factors are all like that goes unchecked.
            This catches a parameter used outside its layer's call, a rule that arranges
            a layer's input or output gradient in another order than its weight, and a
            subclass whose output isn't that of the parent class whose rule it takes.
            `False` turns off all three checks.
        create_graph: Make the results differentiable in every tensor the call uses that
            requires grad: the parameters in `params`, the module's own parameters not in
            `params`, and tensors `call` closes over. The requested layers' parameters need
            not require grad: the results are differentiable in the other tensors through the
            layers' inputs and output gradients. `factors` then gets the outputs with their
            graph, so the output Hessian's dependence on the parameters is differentiated too
            when the factors keep that graph (the built-in helpers do). `weights`, `masks`
            and `output_mask` are constants. Without it, the results carry no graph.
        chunk_bytes: Upper bound on the bytes of per-example gradients held at once, for
            the diagonal of layers with several positions per example (`diagonal=True`).
        a_positions: `"all"` includes every unmasked position in `A` and `T_n`, as
            Curvlinops does. `"support"` includes, per example, only the unmasked positions
            where the layer's output gradient is nonzero for at least one output factor: a
            head that runs on every token, of which only one reaches the output, gets that
            token's `A`. An example with no such position keeps all its unmasked positions,
            as with `"all"`. Neither changes `G`, the diagonal or `total_weight`. `hk.kfac`
            passes `"support"`. It applies to `kfac=` only; without `kfac=` it raises
            `ConfigurationError` (a KFAC in `reductions=` takes it as
            `hk.KFAC(a_positions=...)`). `None` takes `"all"`.
        conv_groups: `"separate"` gives a grouped convolution one `A` and one `G` per
            group, stacked on a leading axis (`LayerKron`); `"average"` averages its inputs
            over the groups and keeps one full `G`, as Curvlinops 3.0.1 does. Layers with
            one group are the same either way. For `kfac=` only, as `a_positions`. `None`
            takes `"separate"`.
        reductions: Reductions by name, each run on every layer in the same pass. The name
            `"diagonal"` takes an `hk.Diagonal`, `"kron"` an `hk.KFAC`, `"ekfac"` an
            `hk.EKFAC` and `"dense"` an `hk.Dense`, whose states go to `Result.diagonal`,
            `Result.kron`, `Result.ekfac` and `Result.dense`; any other name's states go to
            `Result.extra[name]`.
        stacked: Layers that see each example `k` times, by path: `{path: k}`, as the
            shared encoder of a siamese model run on `torch.cat([a, b])`. The layer's input
            has `k N` rows, `torch.cat` of `k` blocks of `N`: row `j N + n` is copy `j` of
            example `n`. The copies become positions: example `n` has `k T` of them, copy
            `j`'s at `j T` to `j T + T - 1`, so the layer's `masks` entry is `[N, k T]`,
            `T_n` counts every copy, expand's `A` averages over them and the diagonal sums
            the gradients of all copies. Weights stay per example. Copies in another order
            (`repeat_interleave`) must be reordered first; the order is not checked. A layer
            not listed must see `N` rows.

    Returns:
        A `Result` with a `LayerDiagonal` (if `diagonal`), a `LayerKron` (if `kfac`), a
        `LayerEKFAC` (for an `hk.EKFAC` named `"ekfac"`) and a `LayerDense` (for an
        `hk.Dense` named `"dense"`) for each requested layer, and the states of the other
        reductions in `extra`.

    Raises:
        UnsupportedLayerError: A path names no module, a layer has no rule, or its rule
            refuses its input.
        CaptureError: A layer runs other than once, shares a parameter with another
            requested layer, or is not reached by the output; a layer's input has another
            number of rows than the output's batch size (times its `stacked` count); or the
            model returns something other than a Tensor.
        FunctionalReuseError: A layer's parameter is also used outside its call.
        FactorError: The batch is empty; the factors don't fit the output; KFAC, or a
            reduction whose `requires.signs_allowed` is `False`, got a negative sign; the
            weights are not `[N]` or are negative; a mask has the wrong shape or values, or
            names a layer not requested; or `output_mask` is given and
            a layer with neither `T = P` nor `T = 1` has no entry in `masks`. All are raised
            before any backward pass.
        ConfigurationError: Nothing is requested; `kfac` is not `None`, `"expand"` or
            `"reduce"`; a layer is listed twice; `params` has a name the module doesn't
            have; `chunk_bytes` is below 1; `a_positions` or `conv_groups` is given without
            `kfac=` or is not one of its values; a shorthand is also in `reductions`; or
            `"diagonal"`, `"kron"`, `"ekfac"` or `"dense"` names a reduction of another
            type; or `stacked` names a layer not requested, or a count that is not an int of
            at least 1.
        ArgumentTypeError: `reductions` or `stacked` is not a mapping, or a value of
            `reductions` is not a `Reduction`.
    """

    if kfac is not None and (isinstance(kfac, bool) or kfac not in get_args(KFACType)):
        raise ConfigurationError(f"kfac must be None, 'expand' or 'reduce'; got {kfac!r}")

    for option, value in (("a_positions", a_positions), ("conv_groups", conv_groups)):
        if value is not None and kfac is None:
            raise ConfigurationError(
                f"{option}={value!r} applies to kfac= only, and kfac= is not given. For a KFAC "
                f"in reductions=, put it on hk.KFAC(..., {option}={value!r}) there"
            )

    # The reductions check their own options, the diagonal's also when it isn't asked for.
    shorthands: dict[str, tuple[str, Reduction]] = {}
    diagonal_reduction = Diagonal(chunk_bytes)

    if diagonal:
        shorthands["diagonal"] = ("diagonal=True", diagonal_reduction)

    if kfac is not None:
        kron = KFAC(kfac, a_positions or "all", conv_groups or "separate")
        shorthands["kron"] = ("kfac=", kron)

    given_reductions = {} if reductions is None else reductions
    _check_mapping(given_reductions)
    todo: dict[str, Reduction] = dict(given_reductions)

    for name, (flag, reduction) in shorthands.items():
        if name in todo:
            raise ConfigurationError(
                f"{flag} is short for reductions[{name!r}], which is given too; pass one of them"
            )

        todo[name] = reduction

    def given(f: Tensor, positions: Mapping[str, int]) -> Masks:
        return masks, output_mask, event_axes, None

    _warn_if_training(module, stacklevel=3)

    # A reduce form's G is close to zero for a layer whose output gradients cancel: measure
    # their coherence alongside, under a name no reduction has.
    reduced = _reduce_layers(todo, layers)
    measure = "coherence"

    while measure in todo:
        measure = f"_{measure}"

    if reduced:
        todo[measure] = Coherence()

    result = _run(
        module,
        params,
        inputs,
        factors,
        layers=layers,
        call=call,
        reductions=todo,
        weights=weights,
        masks_for=given,
        dtype=dtype,
        rules=rules,
        check_reuse=check_reuse,
        create_graph=create_graph,
        stacked=stacked,
    )

    if not reduced:
        return result

    sums = result.extra[measure]

    for name in layers:
        r = ratio(*sums[name])

        if name in reduced and r < REDUCE_CANCEL_RATIO:
            warn_cancel(
                name,
                r,
                "its positions in this batch",
                'Pass kfac="expand", or hk.KFAC with form "expand" for this layer',
                stacklevel=2,
            )

    return replace(
        result,
        extra={k: v for k, v in result.extra.items() if k != measure},
        reductions={k: v for k, v in result.reductions.items() if k != measure},
    )


def _reduce_layers(reductions: Mapping[str, Reduction], layers: Sequence[str]) -> set[str]:
    """The layers some `KFAC` among `reductions` computes in the reduce form."""

    out: set[str] = set()

    for red in reductions.values():
        if not isinstance(red, KFAC):
            continue

        form = red.form

        if isinstance(form, Mapping):
            out |= {name for name in layers if form.get(name) == "reduce"}

        elif form == "reduce":
            out |= set(layers)

    return out


Masks = tuple[
    Mapping[str, Tensor] | None,
    Tensor | None,
    tuple[int, ...] | None,
    Mapping[str, Tensor] | None,
]
"""`masks`, `output_mask` and `event_axes`, as `compute` takes them, and masks that only
decide which positions are counted.

The last are bool `[N, T]` by layer, for KFAC's `A`, `T_n` and the example count only; they
take precedence over the others there and never zero output gradients.
"""


def _run(
    module: nn.Module,
    params: Mapping[str, Tensor] | None,
    inputs: Any,
    factors: Callable[[Tensor], OutputFactors],
    *,
    layers: Sequence[str],
    call: Callable[[Mapping[str, Tensor], Any], Tensor] | None,
    reductions: Mapping[str, Reduction],
    weights: Tensor | None,
    masks_for: Callable[[Tensor, Mapping[str, int]], Masks],
    dtype: torch.dtype | None,
    rules: Mapping[type[nn.Module], LayerRule],
    check_reuse: bool,
    create_graph: bool,
    stacked: Stacked | None = None,
) -> Result:
    """`compute` with the reductions given, and the masks built from the output.

    `masks_for(f, positions)` gets the output, detached, and `T` by layer path, and returns
    what `compute` takes as `masks`, `output_mask` and `event_axes`, and masks that only
    decide which positions are counted (see `Masks`). The one-call
    functions (`kfac`, `diagonal`, ...) use it to build masks that depend on the output's shape.
    """

    _check_reductions(reductions)
    found = resolve(module, layers, rules)
    _check_one_hot(found, reductions)
    copies_of = check_stacked(stacked, layers)
    call_params, copies = parameters(module, params, found, create_graph)

    def default_call(p: Mapping[str, Tensor], x: Any) -> Tensor:
        return functional_call(module, dict(p), (x,))

    with torch.enable_grad():
        run = forward(module, call or default_call, call_params, inputs, found, create_graph)
        f = run.output
        n = f.shape[0] if f.ndim else 0

        if n == 0:
            raise FactorError(f"the batch is empty (output of shape {tuple(f.shape)})")

        # bfloat16 and float16 drop small terms from a long sum, so the sums take at least
        # float32 unless asked otherwise.
        dt = dtype or torch.promote_types(f.dtype, torch.float32)
        raw: dict[str, Tensor] = {}

        for layer in found:
            layer.rule.check(layer.module, run.inputs[layer.name], layer.name)

        for layer in found:
            x = layer.rule.inputs(layer.module, run.inputs[layer.name])
            x = x if one_hot(layer.rule) else x.to(dt)
            raw[layer.name] = unstack(layer.name, x, n, copies_of.get(layer.name, 1))

        # Masks and weights, then the factors: everything is checked before any backward.
        w = check_weights(weights, n, dt, f.device)
        masks, output_mask, event_axes, counting = masks_for(
            f.detach(), {name: x.shape[1] for name, x in raw.items()}
        )
        om, positions = (None, 0)

        if output_mask is not None:
            om, positions = check_output_mask(output_mask, f, event_axes)

        shapes = {name: (n, x.shape[1]) for name, x in raw.items()}
        ms, deleted = layer_masks(masks, om, positions, shapes, dt, f.device, counting)
        counts = {name: counted(m, w) for name, m in ms.items()}

        fac = factors(f if create_graph else f.detach())
        _check_factors(fac, f)

        if om is not None:
            fac = fac.masked(om)

        if fac.signs is not None and bool((fac.signs < 0).any()):
            _check_signs(reductions)

        specs = {
            layer.name: layer_view(
                layer.name,
                layer.module,
                copies[layer.weight],
                layer.bias is not None,
                raw[layer.name],
                dt,
                f.device,
                transposed(layer.rule),
                one_hot(layer.rule),
            )
            for layer in found
        }
        # Token ids go as they are: no bias column, and removed positions are zero in `d`.
        xs = {
            layer.name: raw[layer.name]
            if one_hot(layer.rule)
            else _with_bias(raw[layer.name], layer.bias is not None)
            for layer in found
        }

        for name, keep in deleted.items():
            if not specs[name].one_hot:
                xs[name] = xs[name] * keep[:, :, None, None]

        # Only the layers still to check keep their input without the masks and bias column.
        raw = raw if check_reuse else {}
        states = {
            r: {name: red.init(spec) for name, spec in specs.items()}
            for r, red in reductions.items()
        }
        support = {
            name: torch.zeros(m.shape, dtype=torch.bool, device=m.device) for name, m in ms.items()
        }
        ones = torch.ones(n, dtype=dt, device=f.device)

        for e in range(fac.num):
            vector = fac.vector(e).to(f.dtype)
            checking = {
                n: copies[n]
                for layer in found
                if layer.name in raw
                for n in (layer.weight, layer.bias)
                if n is not None
            }
            grads = backward(run, vector, checking, found, e == fac.num - 1, create_graph)
            s = ones

            if fac.signs is not None:
                s = fac.signs[e].detach().to(device=f.device, dtype=dt)

            for layer in found:
                name = layer.name
                d = layer.rule.grads(layer.module, run.grads[name]).to(dt)
                d = unstack(name, d, n, copies_of.get(name, 1))

                # The check compares with autograd's gradient, so it takes the layer's input
                # and output gradient as they were, before any mask, at the tolerance of the
                # dtype they were captured in.
                captured = run.grads[name].dtype

                if name in raw and _skips_reuse_check(layer, captured):
                    _warn_unchecked(layer, captured)
                    del raw[name]

                tol = _reuse_tolerance(captured)

                if name in raw and reuse_check(layer, d, raw[name], grads, tol):
                    del raw[name]

                if name in deleted:
                    d = d * deleted[name].unsqueeze(-1)

                support[name] = support[name] | (d.detach() != 0).any(-1)
                t, wc = counts[name]
                capture = Capture(
                    layer=specs[name],
                    x=xs[name],
                    d=d,
                    sign=s,
                    weight=wc,
                    count_mask=ms[name],
                    positions=t,
                    support=support[name],
                    factor=e,
                    num_factors=fac.num,
                )

                for r, red in reductions.items():
                    states[r][name] = red.update(states[r][name], capture)

    builtin = {name: states.pop(name, {}) for name in ("diagonal", "kron", "ekfac", "dense")}

    return Result(
        diagonal=builtin["diagonal"],
        kron=builtin["kron"],
        ekfac=builtin["ekfac"],
        dense=builtin["dense"],
        extra=states,
        reductions={r: reductions[r] for r in states},
    )


def _warn_if_training(module: nn.Module, stacklevel: int) -> None:
    """Warn (`HessiankitWarning`) when the module or one of its submodules is in training mode."""

    training = [name or type(module).__name__ for name, m in module.named_modules() if m.training]

    if not training:
        return

    shown = ", ".join(map(repr, training[:3])) + (", ..." if len(training) > 3 else "")
    warnings.warn(
        f"the model is in training mode ({shown}), so batch statistics couple the examples "
        f"and dropout is random; call model.eval() first",
        HessiankitWarning,
        stacklevel=stacklevel,
    )


def _check_reductions(reductions: Mapping[str, Reduction]) -> None:
    """Refuse an empty mapping, a value that isn't a `Reduction`, and misused built-in names.

    Raises:
        ArgumentTypeError: `reductions` is not a mapping, or a value lacks part of the protocol.
        ConfigurationError: Nothing is requested, or `"diagonal"`, `"kron"`, `"ekfac"` or
            `"dense"` names a reduction of another type than `Diagonal`, `KFAC`, `EKFAC` or
            `Dense`.
    """

    _check_mapping(reductions)

    if not reductions:
        raise ConfigurationError(
            "nothing to compute; pass diagonal=True, kfac=... or reductions={name: reduction}"
        )

    for name, red in reductions.items():
        _check_reduction_type(red, f"reductions[{name!r}]")

    builtins = (("diagonal", Diagonal), ("kron", KFAC), ("ekfac", EKFAC), ("dense", Dense))

    for name, kind in builtins:
        if name in reductions and not isinstance(reductions[name], kind):
            raise ConfigurationError(
                f"reductions[{name!r}] must be hk.{kind.__name__}(): Result.{name} holds its "
                f"states. Give a reduction of your own another name; its states go to "
                f"Result.extra[name]"
            )


def _check_reduction_type(reduction: object, label: str) -> None:
    """Refuse a value that isn't a `Reduction`, naming what it lacks.

    Args:
        reduction: The value.
        label: How the message names it, such as `"reductions['dense']"`.

    Raises:
        ArgumentTypeError: `reduction` lacks part of the protocol.
    """

    if isinstance(reduction, Reduction):
        return

    members = ("requires", "init", "update", "merge")
    # Only to say what is missing; dispatch never looks at names.
    missing = [m for m in members if not hasattr(reduction, m)]

    raise ArgumentTypeError(
        f"{label} is a {type(reduction).__name__}, which lacks {', '.join(missing)}; a "
        f"reduction has requires (hk.Requirements), init(layer), update(state, capture) and "
        f"merge(a, b)"
    )


def _check_mapping(reductions: object) -> None:
    if not isinstance(reductions, Mapping):
        raise ArgumentTypeError(
            f"reductions must be a mapping from a name to a reduction, such as "
            f"{{'block': MyReduction()}}; got {type(reductions).__name__}"
        )


def _check_one_hot(found: Sequence[Resolved], reductions: Mapping[str, Reduction]) -> None:
    """Refuse a layer whose rule gives token ids for a reduction that doesn't take them.

    Raises:
        UnsupportedLayerError: Such a layer has a bias.
        ConfigurationError: A reduction's `requires.one_hot` is `False`.
    """

    for layer in found:
        if not one_hot(layer.rule):
            continue

        if layer.bias is not None:
            raise UnsupportedLayerError(
                f"{layer.name}: its rule gives token ids (one_hot), and a layer on one-hot "
                f"inputs takes no bias; {layer.bias} is one"
            )

        for name, red in reductions.items():
            if red.requires.one_hot:
                continue

            raise ConfigurationError(
                f"{layer.name}: its rule gives token ids (one_hot), which reductions[{name!r}] "
                f"({type(red).__name__}) doesn't take; hk.diagonal (hk.Diagonal) covers it. "
                f"Leave {layer.name} out of layers=, or compute it in a call of its own"
            )


def _check_signs(reductions: Mapping[str, Reduction]) -> None:
    """Refuse negative signs for a reduction that doesn't take them, before any backward."""

    for name, red in reductions.items():
        if red.requires.signs_allowed:
            continue

        raise FactorError(
            f"reductions[{name!r}] ({type(red).__name__}) takes output factors with positive "
            f"signs only (a GGN or a Fisher); these have negative signs, as from an indefinite "
            f"Hessian. Pass factors of a positive semidefinite Hessian (fisher='exact' of a "
            f"likelihood, or from_dense of a PSD matrix) or fisher='empirical', or leave "
            f"{name!r} out"
        )


def layer_view(
    name: str,
    module: nn.Module,
    weight: Tensor,
    has_bias: bool,
    x: Tensor,
    dtype: torch.dtype,
    device: torch.device,
    transposed: bool = False,
    one_hot: bool = False,
) -> Layer:
    """The public view of a requested layer, from its weight and input `[N, T, G, D_in]`.

    `transposed` and `one_hot` are the rule's: the weight is stored `[D_in, D_out]`, and
    `x` is token ids `[N, T]`, whose sizes come from the weight `[D_in, D_out]` (transposed)
    or `[D_out, D_in]`.
    """

    if one_hot:
        rows, cols = weight.shape
        d_in, d_out = (rows, cols) if transposed else (cols, rows)

        return Layer(
            name=name,
            module=module,
            weight_shape=tuple(weight.shape),
            d_in=d_in,
            d_out=d_out,
            groups=1,
            has_bias=False,
            dtype=dtype,
            device=device,
            transposed=transposed,
            one_hot=True,
        )

    return Layer(
        name=name,
        module=module,
        weight_shape=tuple(weight.shape),
        d_in=x.shape[-1],
        d_out=weight.numel() // x.shape[-1],
        groups=x.shape[2],
        has_bias=has_bias,
        dtype=dtype,
        device=device,
        transposed=transposed,
    )


def _with_bias(x: Tensor, has_bias: bool) -> Tensor:
    """`x` with a column of ones appended when the layer has a bias."""

    if not has_bias:
        return x

    return torch.cat([x, x.new_ones(*x.shape[:-1], 1)], -1)


def _warn_unchecked(layer: Resolved, dtype: torch.dtype) -> None:
    """Warn that `check_reuse` is skipped on a LayerNorm or embedding subclass, in half.

    A plain `nn.LayerNorm` or `nn.Embedding` runs torch's own forward, so only a weight also
    used elsewhere would go unnoticed, and it gets no warning.
    """

    parent = nn.Embedding if one_hot(layer.rule) else nn.LayerNorm

    if type(layer.module) is parent:
        return

    warnings.warn(
        f"{layer.name}: the gradient check (check_reuse) is skipped in {dtype}, where torch's "
        f"nn.{parent.__name__} backward is too coarse to compare with, so a forward of "
        f"{type(layer.module).__name__} that isn't nn.{parent.__name__}'s goes unnoticed. "
        f"Run the model in float32 to check it",
        HessiankitWarning,
        stacklevel=2,
    )


def _check_factors(fac: OutputFactors, f: Tensor) -> None:
    if fac.shape[1:] != tuple(f.shape):
        raise FactorError(
            f"factors must have shape [E, *output.shape] = [E, {', '.join(map(str, f.shape))}]; "
            f"got {fac.shape}"
        )

    if fac.num == 0:
        raise FactorError("factors hold no vectors (E = 0)")
