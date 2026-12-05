"""`compute`: one forward, one backward pass per output factor, and the reductions."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.func import functional_call

from hessiankit._capture import backward, forward, parameters, resolve
from hessiankit._capture import check_reuse as reuse_check
from hessiankit._reduce import diagonal_sum
from hessiankit.errors import CaptureError, FactorError
from hessiankit.factors import OutputFactors
from hessiankit.results import LayerDiagonal, Result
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
    dtype: torch.dtype | None = None,
    rules: Mapping[type[nn.Module], LayerRule] = DEFAULT_RULES,
    check_reuse: bool = True,
    create_graph: bool = False,
    chunk_bytes: int = 2**28,
) -> Result:
    """The exact GGN diagonal of the requested layers, summed over a batch.

    The model runs once, with forward hooks on the requested layers. Each output factor is
    then backpropagated, and each layer's rule turns its input and output gradient into the
    canonical form the reductions use. With output factors `v_ne` and signs `s_ne`, the
    diagonal of a layer's parameter is `sum_n sum_e s_ne (J_n^T v_ne)^2`, `J_n` the Jacobian
    of example `n`'s output in that parameter. Results are sums; divide by `total_weight`
    for the per-example average. Works under `torch.no_grad()` too.

    Args:
        module: The model. It is never changed, buffers included, and needs no
            `requires_grad`.
        params: Parameters by full dotted name (as `named_parameters(remove_duplicate=False)`
            gives them), overriding the module's own. `None` uses the module's.
        inputs: What the model takes.
        factors: Called with the detached outputs `[N, *output_shape]`; returns their
            output factors `[E, N, *output_shape]`.
        layers: Module paths of the layers to compute for, as `named_modules` gives them.
        call: Runs the model as `call(params, inputs)`, `params` holding every parameter
            and buffer name of the module. The buffers are clones, so the module's own never
            change. It must return one Tensor with the batch on dim 0. The default is
            `torch.func.functional_call(module, params, (inputs,))`.
        diagonal: Compute the exact GGN diagonal.
        kfac: Not available yet.
        weights: Not available yet.
        masks: Not available yet.
        output_mask: Not available yet.
        dtype: The dtype the sums accumulate in. Defaults to the output's.
        rules: Layer rules by module type, looked up by the exact type.
        check_reuse: Check, on the first output factor, that each layer's autograd gradient
            equals the one rebuilt from its input and output gradient. This catches a
            parameter used outside its layer's call.
        create_graph: Not available yet.
        chunk_bytes: Upper bound on the bytes of per-example gradients held at once, for
            layers with several positions per example.

    Returns:
        A `Result` with a `LayerDiagonal` for each requested layer.

    Raises:
        UnsupportedLayerError: A path names no module, a layer has no rule, or its rule
            refuses its input.
        CaptureError: A layer runs other than once, shares a parameter with another
            requested layer, or is not reached by the output; a layer's input has a
            different batch size than the output; or the model returns something other
            than a Tensor.
        FunctionalReuseError: A layer's parameter is also used outside its call.
        FactorError: The batch is empty, or the factors don't fit the output.
        NotImplementedError: `kfac`, `weights`, `masks`, `output_mask` or `create_graph`
            is set.
        ValueError: Nothing is requested, a layer is listed twice, `params` has a name
            the module doesn't have, or `chunk_bytes` is below 1.
    """

    later = {
        "kfac": kfac is not None,
        "weights": weights is not None,
        "masks": masks is not None,
        "output_mask": output_mask is not None,
        "create_graph": create_graph,
    }

    for option, given in later.items():
        if given:
            raise NotImplementedError(f"compute({option}=...) is not available yet")

    if not diagonal:
        raise ValueError("nothing to compute; pass diagonal=True")

    if chunk_bytes < 1:
        raise ValueError(f"chunk_bytes must be at least 1; got {chunk_bytes}")

    found = resolve(module, layers, rules)
    call_params, copies = parameters(module, params, found)

    def default_call(p: Mapping[str, Tensor], x: Any) -> Tensor:
        return functional_call(module, dict(p), (x,))

    with torch.enable_grad():
        run = forward(module, call or default_call, call_params, inputs, found)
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

        fac = factors(f.detach())
        _check_factors(fac, f)

        weight: dict[str, Tensor] = {}
        bias: dict[str, Tensor] = {}
        tol = 1e-8 if f.dtype == torch.float64 else 1e-3

        for e in range(fac.num):
            grads = backward(run, fac.vectors[e].to(f.dtype), copies, found, e == fac.num - 1)
            s = torch.ones(n, dtype=dt, device=f.device)

            if fac.signs is not None:
                s = fac.signs[e].to(device=f.device, dtype=dt)

            for layer in found:
                d = layer.rule.grads(layer.module, run.grads[layer.name]).to(dt)
                x = xs[layer.name]

                if e == 0 and check_reuse:
                    reuse_check(layer, d, x, grads, tol)

                w, b = diagonal_sum(d, x, s, x.shape[2], layer.bias is not None, chunk_bytes)
                weight[layer.name] = weight[layer.name] + w if layer.name in weight else w

                if b is not None:
                    bias[layer.name] = bias[layer.name] + b if layer.name in bias else b

    total = torch.tensor(float(n), dtype=dt, device=f.device)
    out: dict[str, LayerDiagonal] = {}

    for layer in found:
        shape = copies[layer.weight].shape
        b = bias.get(layer.name)
        out[layer.name] = LayerDiagonal(weight[layer.name].reshape(shape), b, total)

    return Result(diagonal=out)


def _check_factors(fac: OutputFactors, f: Tensor) -> None:
    if fac.vectors.shape[1:] != f.shape:
        raise FactorError(
            f"factors must have shape [E, *output.shape] = [E, {', '.join(map(str, f.shape))}]; "
            f"got {tuple(fac.vectors.shape)}"
        )

    if fac.num == 0:
        raise FactorError("factors hold no vectors (E = 0)")
