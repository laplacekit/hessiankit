"""Tests for a reduction of one's own: its laws, and a dense GGN to compare it with.

`check_reduction` runs a reduction through `hk.estimate` on one batch and checks what any
reduction must satisfy: `init` is the identity of `merge`, the two halves of the batch
merged give the whole batch, and float32 agrees with float64. Given `reference=`, it also
compares the result with a function of the dense GGN block of each layer, which
`dense_ggn` computes with `torch.func`, independently of the hooks.
"""

import copy
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.func import jacrev

from hessiankit.factors import OutputFactors
from hessiankit.front import Batch, Forward, _caller, _unpack, estimate
from hessiankit.likelihoods import Likelihood
from hessiankit.reductions import Capture, Layer, Reduction, Requirements
from hessiankit.results import Result
from hessiankit.rules import DEFAULT_RULES, LayerRule

__all__ = ["check_reduction", "dense_ggn"]

FLOAT32_RTOL = 1e-4
"""How far float32 may be from float64, relative to the norm, in `check_reduction`."""


def dense_ggn(
    model: nn.Module,
    params: Mapping[str, Tensor] | None,
    inputs: Any,
    factors: Callable[[Tensor], OutputFactors],
    *,
    layers: Sequence[str],
    forward: Forward | None = None,
    weights: Tensor | None = None,
) -> dict[str, Tensor]:
    """The dense GGN block of each layer, `sum_n w_n J_n^T H_n J_n`, from `torch.func`.

    `J_n` is the Jacobian of example `n`'s output in the layer's weight and bias, from
    `torch.func.jacrev` of the whole batch's output (no hooks, no layer rules), and
    `H_n = sum_e s_ne v_ne v_ne^T` the output Hessian the factors stand for. The parameters
    are in the order of `LayerDiagonal.flat()`: the weight flattened row-major, then the
    bias. Meant for small models: it holds the Jacobian of the whole output.

    Args:
        model: The model. It is not changed.
        params: Parameters by full name, overriding the model's own; `None` uses them.
        inputs: What the model takes.
        factors: Called with the outputs `[N, *output_shape]`; returns their output factors.
        layers: Module paths of the layers, each with a weight and at most a bias.
        forward: `forward(model, inputs)` returns the output; `None` calls `model(inputs)`.
        weights: Example weights `[N]`; `None` weighs every example 1.

    Returns:
        By layer, the block `[P, P]`, `P` the number of the layer's weight and bias entries.

    Examples:
        >>> import torch, hessiankit as hk
        >>> from torch import nn
        >>> from hessiankit.testing import dense_ggn
        >>> model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))
        >>> x = torch.randn(16, 4)
        >>> blocks = dense_ggn(
        ...     model, None, x, lambda f: hk.categorical(f, kind="exact"), layers=["2"]
        ... )
        >>> blocks["2"].shape
        torch.Size([27, 27])
    """

    call = _caller(model, forward)
    theta = {k: v.detach() for k, v in model.named_parameters()}
    theta.update({k: v.detach() for k, v in (params or {}).items()})
    names = {
        layer: [n for n in (f"{layer}.weight", f"{layer}.bias") if n in theta] for layer in layers
    }
    wanted = {n: theta[n] for ns in names.values() for n in ns}

    def output(sub: dict[str, Tensor]) -> Tensor:
        return call({**theta, **sub}, inputs)

    f = output(wanted).detach()
    fac = factors(f)
    n = f.shape[0]
    jac = jacrev(output)(wanted)  # by name, [*f.shape, *param.shape]
    v = fac.vectors.reshape(fac.num, n, -1).to(f.dtype)
    s = torch.ones(fac.num, n, dtype=f.dtype, device=f.device)

    if fac.signs is not None:
        s = fac.signs.to(f.dtype)

    if weights is not None:
        s = s * weights.to(f.dtype)

    blocks: dict[str, Tensor] = {}

    for layer, ns in names.items():
        j = torch.cat([jac[name].reshape(n, v.shape[-1], -1) for name in ns], -1)
        u = torch.einsum("enk,nkp->enp", v, j)  # J_n^T v_ne
        blocks[layer] = torch.einsum("en,enp,enq->pq", s, u, u)

    return blocks


def check_reduction(
    reduction: Reduction[Any],
    model: nn.Module,
    batch: Batch,
    likelihood: Likelihood,
    *,
    reference: Callable[[Tensor], Tensor] | None = None,
    view: Callable[[Any], Tensor] | None = None,
    layers: Sequence[str] | None = None,
    forward: Forward | None = None,
    rules: Mapping[type[nn.Module], LayerRule] = DEFAULT_RULES,
    rtol: float = 1e-8,
) -> Result:
    """Check a reduction's laws on one batch, and compare it with the dense GGN if asked.

    The reduction runs through `hk.estimate` with exact factors, on a float64 copy of the
    model (the model itself is not changed), and the checks are, for every layer:

    - identity: `merge(init(layer), s)` and `merge(s, init(layer))` equal `s`;
    - monoid: the state of the batch equals `merge` of the states of its two halves;
    - float32: the state computed in float32 equals the float64 one up to
      `FLOAT32_RTOL`;
    - reference (given `reference`): `view(state)` equals `reference(block)`, `block` the
      layer's dense GGN block from `dense_ggn`, with the likelihood's void labels masked.

    States compare tensor by tensor, through dataclasses, mappings, tuples and lists, by
    the relative error `||a - b|| / max(||a||, ||b||)`; other values must be equal.

    Args:
        reduction: The reduction to check.
        model: The model, in eval mode. Not changed.
        batch: `(inputs, targets)` or `(inputs, targets, weights)`, at least 2 examples,
            the inputs a tensor or a mapping, tuple or list of tensors with the batch first.
        likelihood: The likelihood; it must give exact factors.
        reference: Maps a layer's dense GGN block `[P, P]` (the order of
            `LayerDiagonal.flat()`) to what the reduction should give for it.
        view: Maps the reduction's state to the tensor `reference` gives. The default
            takes the state as it is.
        layers: The layers, as for `hk.estimate`; `None` takes the default.
        forward: `forward(model, inputs)`, as for `hk.estimate`.
        rules: Layer rules by module type.
        rtol: The relative error allowed in float64.

    Returns:
        The float64 `Result` of the whole batch; the states are in `extra["checked"]`.

    Raises:
        AssertionError: A check fails; the message names the check, the layer and the
            relative error.
        ValueError: The batch has fewer than 2 examples.

    Examples:
        >>> import torch, hessiankit as hk
        >>> from torch import nn
        >>> from hessiankit.testing import check_reduction
        >>> model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)).eval()
        >>> batch = (torch.randn(16, 4), torch.randint(0, 3, (16,)))
        >>> _ = check_reduction(
        ...     hk.Diagonal(), model, batch, hk.Categorical(),
        ...     reference=torch.diagonal, view=lambda s: s.flat(),
        ... )
    """

    inputs, targets, weights = _unpack(batch, 0)
    n = _batch_size(inputs)

    if n < 2:
        raise ValueError(f"check_reduction needs a batch of at least 2 examples; got {n}")

    model64 = copy.deepcopy(model).to(torch.float64)
    batch64 = _cast((inputs, targets, weights), torch.float64)
    recorder = _Recorder(reduction)

    def run(m: nn.Module, b: tuple[Any, Any, Any], dtype: torch.dtype) -> Mapping[str, Any]:
        result = estimate(
            m,
            [b],
            likelihood,
            {"checked": recorder},
            layers=layers,
            fisher="exact",
            forward=forward,
            dtype=dtype,
            rules=rules,
        )

        return result.extra["checked"]

    result = estimate(
        model64,
        [batch64],
        likelihood,
        {"checked": recorder},
        layers=layers,
        fisher="exact",
        forward=forward,
        dtype=torch.float64,
        rules=rules,
    )
    whole = result.extra["checked"]

    for name, state in whole.items():
        zero = reduction.init(recorder.layers[name])
        _assert_close("identity: merge(init, s)", name, reduction.merge(zero, state), state, rtol)
        _assert_close("identity: merge(s, init)", name, reduction.merge(state, zero), state, rtol)

    k = n // 2
    first = run(model64, _take(batch64, slice(0, k)), torch.float64)
    second = run(model64, _take(batch64, slice(k, n)), torch.float64)

    for name, state in whole.items():
        merged = reduction.merge(first[name], second[name])
        _assert_close("monoid: merge(half, half) vs the whole batch", name, merged, state, rtol)

    model32 = copy.deepcopy(model).to(torch.float32)
    single = run(model32, _cast((inputs, targets, weights), torch.float32), torch.float32)

    for name, state in whole.items():
        _assert_close("float32 vs float64", name, single[name], state, FLOAT32_RTOL)

    if reference is None:
        return result

    def factors(f: Tensor) -> OutputFactors:
        fac = likelihood.factors(f, batch64[1], fisher="exact", grouping="full")
        mask = likelihood.output_mask(f, batch64[1])

        return fac if mask is None else fac.masked(mask)

    blocks = dense_ggn(
        model64, None, batch64[0], factors, layers=list(whole), forward=forward, weights=batch64[2]
    )

    for name, state in whole.items():
        got = state if view is None else view(state)
        _assert_close("reference", name, got, reference(blocks[name]), rtol)

    return result


@dataclass
class _Recorder:
    """The reduction, recording the `Layer` each `init` gets."""

    inner: Reduction[Any]
    layers: dict[str, Layer] = field(default_factory=dict)

    @property
    def requires(self) -> Requirements:
        return self.inner.requires

    def init(self, layer: Layer, /) -> Any:
        self.layers[layer.name] = layer

        return self.inner.init(layer)

    def update(self, state: Any, capture: Capture, /) -> Any:
        return self.inner.update(state, capture)

    def merge(self, a: Any, b: Any, /) -> Any:
        return self.inner.merge(a, b)


def _assert_close(check: str, layer: str, got: Any, want: Any, rtol: float, at: str = "") -> None:
    """Assert two states agree, recursing through containers; name the check and the layer."""

    where = f"{check}: layer {layer!r}{at}"

    if isinstance(want, Tensor) or isinstance(got, Tensor):
        if not (isinstance(want, Tensor) and isinstance(got, Tensor)):
            raise AssertionError(f"{where}: a tensor against a {type(got).__name__}")

        if got.shape != want.shape:
            raise AssertionError(f"{where}: shape {tuple(got.shape)} against {tuple(want.shape)}")

        a, b = got.detach().double(), want.detach().double()
        scale = max(a.norm().item(), b.norm().item())
        err = (a - b).norm().item() / scale if scale > 0 else 0.0

        if not err <= rtol:
            raise AssertionError(f"{where}: relative error {err:.1e}, above {rtol:.0e}")

        return

    if is_dataclass(want) and not isinstance(want, type):
        if type(got) is not type(want):
            raise AssertionError(f"{where}: a {type(got).__name__} against a {type(want).__name__}")

        for f in fields(want):
            _assert_close(
                check, layer, getattr(got, f.name), getattr(want, f.name), rtol, f"{at}.{f.name}"
            )

        return

    if isinstance(want, Mapping):
        if not isinstance(got, Mapping) or set(got) != set(want):
            raise AssertionError(f"{where}: keys {_keys(got)} against {_keys(want)}")

        for key in want:
            _assert_close(check, layer, got[key], want[key], rtol, f"{at}[{key!r}]")

        return

    if isinstance(want, list | tuple):
        if not isinstance(got, list | tuple) or len(got) != len(want):
            raise AssertionError(f"{where}: {got!r} against {want!r}")

        for i, (a, b) in enumerate(zip(got, want, strict=True)):
            _assert_close(check, layer, a, b, rtol, f"{at}[{i}]")

        return

    if isinstance(want, float) and isinstance(got, float):
        if not math.isclose(got, want, rel_tol=rtol):
            raise AssertionError(f"{where}: {got!r} against {want!r}")

        return

    if got != want:
        raise AssertionError(f"{where}: {got!r} against {want!r}")


def _keys(value: Any) -> list[Any]:
    return sorted(value, key=repr) if isinstance(value, Mapping) else []


def _batch_size(inputs: Any) -> int:
    """The batch size of a tensor, or of the first tensor in a mapping, tuple or list."""

    if isinstance(inputs, Tensor):
        return inputs.shape[0]

    values = list(inputs.values()) if isinstance(inputs, Mapping) else list(inputs)

    for value in values:
        if isinstance(value, Tensor):
            return value.shape[0]

    raise ValueError("check_reduction needs inputs with a tensor, the batch first")


def _take(batch: tuple[Any, Any, Any], index: slice) -> tuple[Any, Any, Any]:
    """The examples `index` of the inputs, targets and weights."""

    return _map(batch, lambda t: t[index])


def _cast(batch: tuple[Any, Any, Any], dtype: torch.dtype | None) -> tuple[Any, Any, Any]:
    """Floating tensors of the batch in `dtype`; integer tensors (labels, token ids) as they are."""

    def cast(t: Tensor) -> Tensor:
        return t.to(dtype) if dtype is not None and t.is_floating_point() else t

    return _map(batch, cast)


def _map(value: Any, fn: Callable[[Tensor], Tensor]) -> Any:
    if isinstance(value, Tensor):
        return fn(value)

    if isinstance(value, Mapping):
        return {k: _map(v, fn) for k, v in value.items()}

    if isinstance(value, list | tuple):
        return type(value)(_map(v, fn) for v in value)

    return value
