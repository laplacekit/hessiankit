"""Tests for a reduction of one's own: its laws, and a dense GGN to compare it with.

`check_reduction` runs a reduction through `hk.estimate` on one batch and checks what any
reduction must satisfy: `init` is the identity of `merge`, the parts of the batch merged
in either order give the whole batch, a weight 2 equals the example repeated, signed
factors work when the reduction takes them, and float32 agrees with float64. Given
`reference=`, it also compares the result with a function of the dense GGN block of each
layer, which `dense_ggn` computes with `torch.func`, independently of the hooks.
"""

import copy
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.func import jacrev

from hessiankit.errors import ConfigurationError
from hessiankit.factors import Fisher, Grouping, OutputFactors, from_dense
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
        >>> model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)).eval()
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
    float32_rtol: float = FLOAT32_RTOL,
) -> Result:
    """Check a reduction's laws on one batch, and compare it with the dense GGN if asked.

    The reduction runs through `hk.estimate` with exact factors, on a float64 copy of the
    model (the model itself is not changed), and the checks are, for every layer:

    - identity: `merge(init(layer), s)` and `merge(s, init(layer))` equal `s`;
    - monoid: the state of the batch equals `merge` of the states of its two halves;
    - associativity: with the batch split in three, `merge(merge(a, b), c)` and
      `merge(a, merge(b, c))` both equal the state of the batch;
    - weights: the batch with its first example's weight doubled equals the batch with
      that example repeated (a weight `k` counts the example `k` times);
    - float32: the state computed in float32 equals the float64 one up to `float32_rtol`;
    - reference (given `reference`): `view(state)` equals `reference(block)`, `block` the
      layer's dense GGN block from `dense_ggn`, with the likelihood's void labels masked.

    When `reduction.requires.signs_allowed`, every check but float32 runs again with the
    output factors of an indefinite output Hessian, through `hk.from_dense`, so some
    factors have sign -1. Its event is the whole output of an example, so that run takes
    one backward pass per output entry.

    States compare tensor by tensor, through dataclasses, mappings, tuples and lists, by
    the relative error `||a - b|| / max(||a||, ||b||)`; other values must be equal.

    Args:
        reduction: The reduction to check.
        model: The model, in eval mode. Not changed.
        batch: `(inputs, targets)` or `(inputs, targets, weights)`, at least 3 examples,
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
        float32_rtol: The relative error allowed between float32 and float64.

    Returns:
        The float64 `Result` of the whole batch; the states are in `extra["checked"]`.

    Raises:
        AssertionError: A check fails; the message names the check, the layer and the
            relative error.
        ConfigurationError: The batch has fewer than 3 examples.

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

    if n < 3:
        raise ConfigurationError(f"check_reduction needs a batch of at least 3 examples; got {n}")

    model64 = copy.deepcopy(model).to(torch.float64)
    batch64 = _cast((inputs, targets, weights), torch.float64)

    if batch64[2] is None:
        ones = torch.ones(n, dtype=torch.float64, device=_device(inputs))
        batch64 = (batch64[0], batch64[1], ones)

    laws = _Laws(reduction, model64, layers, forward, rules, rtol)
    result = laws.check(batch64, likelihood, reference, view, "")
    whole = result.extra["checked"]

    model32 = copy.deepcopy(model).to(torch.float32)
    single = laws.run(model32, _cast(batch64, torch.float32), likelihood, torch.float32)

    for name, state in whole.items():
        _assert_close("float32 vs float64", name, single[name], state, float32_rtol)

    if reduction.requires.signs_allowed:
        laws.check(batch64, _Indefinite(), reference, view, "signed factors: ")

    return result


@dataclass
class _Laws:
    """The checks of `check_reduction` that run in float64, for one likelihood."""

    reduction: Reduction[Any]
    model: nn.Module
    layers: Sequence[str] | None
    forward: Forward | None
    rules: Mapping[type[nn.Module], LayerRule]
    rtol: float
    recorder: "_Recorder" = field(init=False)

    def __post_init__(self) -> None:
        self.recorder = _Recorder(self.reduction)

    def run(
        self,
        model: nn.Module,
        batch: tuple[Any, Any, Any],
        likelihood: Likelihood,
        dtype: torch.dtype = torch.float64,
    ) -> Mapping[str, Any]:
        return self.result(model, batch, likelihood, dtype).extra["checked"]

    def result(
        self,
        model: nn.Module,
        batch: tuple[Any, Any, Any],
        likelihood: Likelihood,
        dtype: torch.dtype,
    ) -> Result:
        return estimate(
            model,
            [batch],
            likelihood,
            {"checked": self.recorder},
            layers=self.layers,
            fisher="exact",
            forward=self.forward,
            dtype=dtype,
            rules=self.rules,
        )

    def check(
        self,
        batch: tuple[Any, Any, Any],
        likelihood: Likelihood,
        reference: Callable[[Tensor], Tensor] | None,
        view: Callable[[Any], Tensor] | None,
        prefix: str,
    ) -> Result:
        """Identity, two halves, three thirds, weights and the reference; the whole batch."""

        red, rtol = self.reduction, self.rtol
        n = batch[2].shape[0]
        result = self.result(self.model, batch, likelihood, torch.float64)
        whole = result.extra["checked"]

        def close(check: str, name: str, got: Any, want: Any) -> None:
            _assert_close(prefix + check, name, got, want, rtol)

        for name, state in whole.items():
            zero = red.init(self.recorder.layers[name])
            close("identity: merge(init, s)", name, red.merge(zero, state), state)
            close("identity: merge(s, init)", name, red.merge(state, zero), state)

        k = n // 2
        first = self.run(self.model, _take(batch, slice(0, k)), likelihood)
        second = self.run(self.model, _take(batch, slice(k, n)), likelihood)

        for name, state in whole.items():
            merged = red.merge(first[name], second[name])
            close("monoid: merge(half, half) vs the whole batch", name, merged, state)

        i, j = n // 3, 2 * n // 3
        a = self.run(self.model, _take(batch, slice(0, i)), likelihood)
        b = self.run(self.model, _take(batch, slice(i, j)), likelihood)
        c = self.run(self.model, _take(batch, slice(j, n)), likelihood)

        for name, state in whole.items():
            left = red.merge(red.merge(a[name], b[name]), c[name])
            right = red.merge(a[name], red.merge(b[name], c[name]))
            close("associativity: merge(merge(a, b), c) vs the whole batch", name, left, state)
            close("associativity: merge(a, merge(b, c)) vs the whole batch", name, right, state)

        x, y, w = batch
        doubled = w.clone()
        doubled[0] = 2 * doubled[0]
        weighted = self.run(self.model, (x, y, doubled), likelihood)
        repeated = self.run(self.model, _cat(_take(batch, slice(0, 1)), batch), likelihood)

        for name, state in weighted.items():
            close("weights: weight 2 vs the example repeated", name, state, repeated[name])

        if reference is None:
            return result

        def factors(f: Tensor) -> OutputFactors:
            fac = likelihood.factors(f, y, fisher="exact", grouping="full")
            mask = likelihood.output_mask(f, y)

            return fac if mask is None else fac.masked(mask)

        blocks = dense_ggn(
            self.model, None, x, factors, layers=list(whole), forward=self.forward, weights=w
        )

        for name, state in whole.items():
            got = state if view is None else view(state)
            close("reference", name, got, reference(blocks[name]))

        return result


@dataclass(frozen=True)
class _Indefinite:
    """A likelihood whose output Hessian is indefinite: the same for every example.

    The whole output of an example is one event, `K` entries, and the Hessian has
    eigenvalues `+-(1 + i / K)`, alternating in sign, in a fixed random basis.
    """

    def event_axes(self, f: Tensor, /) -> tuple[int, ...]:
        return tuple(range(1, f.ndim))

    def output_mask(self, f: Tensor, targets: Tensor | None, /) -> Tensor | None:
        return None

    def factors(
        self,
        f: Tensor,
        targets: Tensor | None,
        /,
        *,
        fisher: Fisher,
        mc_samples: int = 1,
        generator: torch.Generator | None = None,
        grouping: Grouping = "full",
    ) -> OutputFactors:
        n, k = f.shape[0], math.prod(f.shape[1:])
        seeded = torch.Generator().manual_seed(0)
        q, _ = torch.linalg.qr(torch.randn(k, k, generator=seeded, dtype=torch.float64))
        i = torch.arange(k, dtype=torch.float64)
        lam = (1 + i / k) * torch.where(i % 2 == 0, 1.0, -1.0)
        h = (q * lam) @ q.T

        return from_dense(h.to(f).expand(n, k, k), tuple(f.shape[1:]))

    def fishers(self) -> frozenset[Fisher]:
        return frozenset({"exact"})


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

    raise ConfigurationError("check_reduction needs inputs with a tensor, the batch first")


def _device(inputs: Any) -> torch.device:
    """The device of the first tensor of the inputs."""

    if isinstance(inputs, Tensor):
        return inputs.device

    values = list(inputs.values()) if isinstance(inputs, Mapping) else list(inputs)

    return next(v.device for v in values if isinstance(v, Tensor))


def _cat(a: Any, b: Any) -> Any:
    """Two batches as one, tensor by tensor along the batch axis."""

    if isinstance(a, Tensor):
        return torch.cat([a, b])

    if isinstance(a, Mapping):
        return {k: _cat(v, b[k]) for k, v in a.items()}

    if isinstance(a, list | tuple):
        return type(a)(_cat(x, y) for x, y in zip(a, b, strict=True))

    return a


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
