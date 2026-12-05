"""`compute`: one forward, one backward pass per output factor, and the reductions."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, get_args

import torch
from torch import Tensor, nn
from torch.func import functional_call

from hessiankit._capture import backward, forward, parameters, resolve
from hessiankit._capture import check_reuse as reuse_check
from hessiankit._reduce import (
    check_output_mask,
    check_weights,
    counted,
    diagonal_sum,
    kfac_a,
    kfac_g,
    layer_masks,
)
from hessiankit.errors import CaptureError, FactorError
from hessiankit.factors import OutputFactors
from hessiankit.results import LayerDiagonal, LayerKron, Result
from hessiankit.rules import DEFAULT_RULES, LayerRule

KFACType = Literal["expand", "reduce"]
"""How KFAC treats several positions per example: expand them as examples, or sum them."""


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
) -> Result:
    """The exact GGN diagonal and the KFAC factors of the requested layers, summed over a batch.

    The model runs once, with forward hooks on the requested layers. Each output factor is
    then backpropagated, and each layer's rule turns its input and output gradient into the
    canonical form the reductions use: inputs `x_nt` and output gradients `d_nte` at
    positions `t`. With output factors `v_ne` and signs `s_ne`, the diagonal of a layer's
    parameter is `sum_n w_n sum_e s_ne (J_n^T v_ne)^2`, `J_n` the Jacobian of example `n`'s
    output in that parameter. The KFAC factors are, with `T_n` the unmasked positions of
    example `n` and `xbar_n` the mean of its unmasked inputs,

    - expand: `A = sum_n w_n / T_n sum_t m_nt x_nt x_nt^T`,
      `G = sum_n w_n sum_t m_nt sum_e d_nte d_nte^T`;
    - reduce: `A = sum_n w_n xbar_n xbar_n^T`,
      `G = sum_n w_n sum_e (sum_t m_nt d_nte)(sum_t m_nt d_nte)^T`.

    Results are sums; divide by `total_weight` for the per-example average. Masks and
    weights follow two rules: a weight `k` is the example repeated `k` times, and a masked
    position contributes nothing, to the sums, to `T_n` or to `total_weight` (an example with
    no unmasked position does not count). A mask derived from `output_mask` is weaker: it
    leaves output gradients alone (see `output_mask`). Works under `torch.no_grad()` too,
    also with `create_graph`. The model runs in the mode it is in: call `module.eval()`
    first, or batch statistics couple the examples and dropout makes the result random.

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
        diagonal: Compute the exact GGN diagonal.
        kfac: Compute the KFAC factors, `"expand"` or `"reduce"`. Takes positive signs only.
        weights: Example weights `[N]`, not negative. `None` weighs every example 1.
        masks: Position masks by layer path, `[N, T]` of bool or 0 and 1 at the layer's
            positions (1 keeps). A masked position is deleted, as padding should be: it adds
            nothing to the layer's sums and its output gradients are zeroed. A layer without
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
            loss and `G` is its KFAC. With a position axis of size 1 shapes can't tell it
            from an event axis, so the mask must be 1 on every event axis.
        event_axes: The output's event axes, non-negative, as a likelihood's `event_axes`
            gives them. Given, `output_mask` must be size 1 exactly on these axes and of the
            output's size on the others, which are its positions; `()` makes every entry a
            position (`hk.Bernoulli`). `None` takes any mask of the form above.
        dtype: The dtype the sums accumulate in. Defaults to the output's.
        rules: Layer rules by module type, looked up by the exact type.
        check_reuse: Check, for each layer on the first output factor that reaches it, that
            its autograd gradient equals the one rebuilt from its input and output gradient.
            This catches a parameter used outside its layer's call, and a rule that lays out
            a layer's input or output gradient in another order than its weight.
        create_graph: Make the results differentiable in the parameters: in `params`, or
            in the module's own when `params` is `None`, for every parameter that requires
            grad. `factors` then gets the outputs with their graph, so the output Hessian's
            dependence on the parameters is differentiated too when the factors keep that
            graph (the built-in helpers do). `weights`, `masks` and `output_mask` are
            constants. Without it, the results carry no graph.
        chunk_bytes: Upper bound on the bytes of per-example gradients held at once, for
            the diagonal of layers with several positions per example.

    Returns:
        A `Result` with a `LayerDiagonal` (if `diagonal`) and a `LayerKron` (if `kfac`) for
        each requested layer.

    Raises:
        UnsupportedLayerError: A path names no module, a layer has no rule, or its rule
            refuses its input.
        CaptureError: A layer runs other than once, shares a parameter with another
            requested layer, or is not reached by the output; a layer's input has a
            different batch size than the output; or the model returns something other
            than a Tensor.
        FunctionalReuseError: A layer's parameter is also used outside its call.
        FactorError: The batch is empty; the factors don't fit the output; KFAC got a
            negative sign; the weights are not `[N]` or are negative; a mask has the wrong
            shape or values, or names a layer not requested; or `output_mask` is given and
            a layer with neither `T = P` nor `T = 1` has no entry in `masks`. All before any
            backward pass.
        ValueError: Nothing is requested, `kfac` is not `None`, `"expand"` or `"reduce"`, a
            layer is listed twice, `params` has a name the module doesn't have, or
            `chunk_bytes` is below 1.
    """

    def given(f: Tensor, positions: Mapping[str, int]) -> Masks:
        return masks, output_mask, event_axes, None

    return _run(
        module,
        params,
        inputs,
        factors,
        layers=layers,
        call=call,
        diagonal=diagonal,
        kfac=kfac,
        weights=weights,
        masks_for=given,
        dtype=dtype,
        rules=rules,
        check_reuse=check_reuse,
        create_graph=create_graph,
        chunk_bytes=chunk_bytes,
    )


Masks = tuple[
    Mapping[str, Tensor] | None,
    Tensor | None,
    tuple[int, ...] | None,
    Mapping[str, Tensor] | None,
]
"""`masks`, `output_mask` and `event_axes`, as `compute` takes them, and masks that count.

The last are bool `[N, T]` by layer, for KFAC's `A`, `T_n` and the example count only; they
win over the others there and never zero output gradients.
"""


def _run(
    module: nn.Module,
    params: Mapping[str, Tensor] | None,
    inputs: Any,
    factors: Callable[[Tensor], OutputFactors],
    *,
    layers: Sequence[str],
    call: Callable[[Mapping[str, Tensor], Any], Tensor] | None,
    diagonal: bool,
    kfac: KFACType | None,
    weights: Tensor | None,
    masks_for: Callable[[Tensor, Mapping[str, int]], Masks],
    dtype: torch.dtype | None,
    rules: Mapping[type[nn.Module], LayerRule],
    check_reuse: bool,
    create_graph: bool,
    chunk_bytes: int,
) -> Result:
    """`compute`, with the masks built from the output and each layer's positions `T`.

    `masks_for(f, positions)` gets the output, detached, and `T` by layer path, and returns
    what `compute` takes as `masks`, `output_mask` and `event_axes`, and masks that only
    count (see `Masks`). The front door uses it to build masks that depend on the output's
    shape.
    """

    if kfac is not None and (isinstance(kfac, bool) or kfac not in get_args(KFACType)):
        raise ValueError(f"kfac must be None, 'expand' or 'reduce'; got {kfac!r}")

    if not diagonal and kfac is None:
        raise ValueError("nothing to compute; pass diagonal=True or kfac=...")

    if chunk_bytes < 1:
        raise ValueError(f"chunk_bytes must be at least 1; got {chunk_bytes}")

    found = resolve(module, layers, rules)
    call_params, copies = parameters(module, params, found, create_graph)

    def default_call(p: Mapping[str, Tensor], x: Any) -> Tensor:
        return functional_call(module, dict(p), (x,))

    with torch.enable_grad():
        run = forward(module, call or default_call, call_params, inputs, found, create_graph)
        f = run.output
        n = f.shape[0] if f.ndim else 0

        if n == 0:
            raise FactorError(f"the batch is empty (output of shape {tuple(f.shape)})")

        dt = dtype or f.dtype
        xs: dict[str, Tensor] = {}

        for layer in found:
            layer.rule.check(layer.module, run.inputs[layer.name], layer.name)

        for layer in found:
            x = layer.rule.inputs(layer.module, run.inputs[layer.name]).to(dt)

            if x.shape[0] != n:
                raise CaptureError(
                    f"{layer.name}: its input has {x.shape[0]} examples but the output has "
                    f"{n}; the layer must see the batch on dim 0"
                )

            xs[layer.name] = x

        # Masks and weights, then the factors: everything is checked before any backward.
        w = check_weights(weights, n, dt, f.device)
        masks, output_mask, event_axes, counting = masks_for(
            f.detach(), {name: x.shape[1] for name, x in xs.items()}
        )
        om, positions = (None, 0)

        if output_mask is not None:
            om, positions = check_output_mask(output_mask, f, event_axes)

        shapes = {name: (n, x.shape[1]) for name, x in xs.items()}
        ms, deleted = layer_masks(masks, om, positions, shapes, dt, f.device, counting)
        counts = {name: counted(m, w) for name, m in ms.items()}

        fac = factors(f if create_graph else f.detach())
        _check_factors(fac, f)

        if om is not None:
            fac = fac.masked(om)

        if kfac is not None and fac.signs is not None and bool((fac.signs < 0).any()):
            raise FactorError(
                "KFAC takes factors with positive signs only (a GGN or a Fisher); these have "
                "negative signs, as from an indefinite Hessian"
            )

        a: dict[str, Tensor] = {}

        if kfac is not None:
            for layer in found:
                t, wc = counts[layer.name]
                has_bias = layer.bias is not None
                a[layer.name] = kfac_a(xs[layer.name], ms[layer.name], wc, t, kfac, has_bias)

        weight: dict[str, Tensor] = {}
        bias: dict[str, Tensor] = {}
        g: dict[str, Tensor] = {}
        unchecked = {layer.name for layer in found} if check_reuse else set()
        tol = 1e-8 if f.dtype == torch.float64 else 1e-3

        for e in range(fac.num):
            vector = fac.vectors[e].to(f.dtype)
            grads = backward(run, vector, copies, found, e == fac.num - 1, create_graph)
            s = torch.ones(n, dtype=dt, device=f.device)

            if fac.signs is not None:
                s = fac.signs[e].detach().to(device=f.device, dtype=dt)

            for layer in found:
                name = layer.name
                d = layer.rule.grads(layer.module, run.grads[name]).to(dt)
                x = xs[name]

                if name in unchecked and reuse_check(layer, d, x, grads, tol):
                    unchecked.discard(name)

                if name in deleted:
                    d = d * deleted[name].unsqueeze(-1)

                wc = counts[name][1]

                if diagonal:
                    has_bias = layer.bias is not None
                    wd, bd = diagonal_sum(d, x, wc * s, x.shape[2], has_bias, chunk_bytes)
                    weight[name] = weight[name] + wd if name in weight else wd

                    if bd is not None:
                        bias[name] = bias[name] + bd if name in bias else bd

                if kfac is not None:
                    ge = kfac_g(d, wc, kfac)
                    g[name] = g[name] + ge if name in g else ge

    diagonals: dict[str, LayerDiagonal] = {}
    krons: dict[str, LayerKron] = {}

    for layer in found:
        total = counts[layer.name][1].sum()

        if diagonal:
            shape = copies[layer.weight].shape
            b = bias.get(layer.name)
            diagonals[layer.name] = LayerDiagonal(weight[layer.name].reshape(shape), b, total)

        if kfac is not None:
            krons[layer.name] = LayerKron(a[layer.name], g[layer.name], total)

    return Result(diagonal=diagonals, kron=krons)


def _check_factors(fac: OutputFactors, f: Tensor) -> None:
    if fac.vectors.shape[1:] != f.shape:
        raise FactorError(
            f"factors must have shape [E, *output.shape] = [E, {', '.join(map(str, f.shape))}]; "
            f"got {tuple(fac.vectors.shape)}"
        )

    if fac.num == 0:
        raise FactorError("factors hold no vectors (E = 0)")
