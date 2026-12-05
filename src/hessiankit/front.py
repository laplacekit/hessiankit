"""The front door: `kfac`, `diagonal` and `plan`, with defaults from the likelihood.

Each call takes the model, an iterable of batches and a likelihood, picks the layers, the
Fisher and the KFAC form by the rule in `hessiankit.defaults` on the first batch, runs
`compute` on every batch with those choices, and returns the sum. `plan` states the
choices without computing.
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import chain
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.func import functional_call

from hessiankit.compute import run
from hessiankit.defaults import Method, Plan, build_masks, make_plan
from hessiankit.errors import FactorError
from hessiankit.factors import OutputFactors
from hessiankit.likelihoods import Likelihood
from hessiankit.results import Result
from hessiankit.rules import DEFAULT_RULES, LayerRule

Batch = tuple[Any, Tensor | None] | tuple[Any, Tensor | None, Tensor]
"""`(inputs, targets)` or `(inputs, targets, weights)`; `targets` may be `None`.

`weights` are per-example weights `[N]`: a weight `k` counts the example `k` times.
"""

FisherOption = Literal["auto", "exact", "mc", "empirical"]
FormOption = Literal["auto", "expand", "reduce"]
Forward = Callable[[nn.Module, Any], Tensor]


class _Forward(nn.Module):
    """Runs `forward(model, inputs)`, so `functional_call` swaps the model's parameters."""

    def __init__(self, model: nn.Module, forward: Forward | None) -> None:
        super().__init__()
        self.model = model
        self.fn = forward

    def forward(self, inputs: Any) -> Any:
        return self.model(inputs) if self.fn is None else self.fn(self.model, inputs)


def _caller(
    model: nn.Module, forward: Forward | None
) -> Callable[[Mapping[str, Tensor], Any], Any]:
    """`call(params, inputs)` for `compute`, with the model's own parameter names."""

    wrapper = _Forward(model, forward)

    def call(params: Mapping[str, Tensor], inputs: Any) -> Any:
        return functional_call(wrapper, {f"model.{k}": v for k, v in params.items()}, (inputs,))

    return call


def _unpack(batch: Any, i: int) -> tuple[Any, Tensor | None, Tensor | None]:
    if not isinstance(batch, tuple | list) or len(batch) not in (2, 3):
        raise ValueError(
            f"batch {i} must be (inputs, targets) or (inputs, targets, weights), with targets "
            f"None when there are none; got {type(batch).__name__}"
            + (f" of length {len(batch)}" if isinstance(batch, tuple | list) else "")
        )

    return batch[0], batch[1], batch[2] if len(batch) == 3 else None


def _no_layer_hint(reasons: Iterable[str]) -> str:
    """What to do when the default takes no layer, from the reasons it left them out."""

    reasons = list(reasons)
    hints = []

    if any(r.startswith("ran ") for r in reasons):
        hint = (
            "A layer must run once per forward: call the model once per batch, with the two "
            "sides of a pair as positions [N, 2, ...], say"
        )

        if all(r.startswith(("ran ", "no rule")) for r in reasons):
            hint += (
                ". A layer that runs several times in one forward (weight sharing, a looped "
                "block) can be computed by neither hk.kfac nor hk.compute"
            )
        else:
            hint += ", or pass layers= without the reused modules"

        hints.append(hint)

    if any(r.startswith("no rule") for r in reasons):
        hints.append("Pass rules= with a LayerRule for the missing layer types")

    return ". ".join(hints) or "Pass layers=... with layers that have a rule"


def _front(
    method: Method,
    model: nn.Module,
    batches: Iterable[Batch],
    likelihood: Likelihood,
    *,
    layers: Sequence[str] | None,
    fisher: FisherOption,
    mc_samples: int | None,
    form: FormOption,
    forward: Forward | None,
    position_mask: Callable[[Any], Tensor] | None,
    dtype: torch.dtype,
    generator: torch.Generator | None,
    create_graph: bool,
    rules: Mapping[type[nn.Module], LayerRule],
) -> Result:
    """Plan on the first batch, then `compute` on every batch with the plan's choices."""

    it = iter(batches)
    first = next(it, None)

    if first is None:
        raise ValueError("batches is empty; pass an iterable of (inputs, targets) batches")

    call = _caller(model, forward)
    inputs, targets, _ = _unpack(first, 0)
    plan = make_plan(
        model,
        call,
        inputs,
        targets,
        likelihood,
        method=method,
        layers=layers,
        fisher=fisher,
        mc_samples=mc_samples,
        form=form,
        position_mask=position_mask,
        dtype=dtype,
        rules=rules,
    )

    if not plan.layers:
        raise FactorError(
            "no layer to compute for; every trainable parameter is uncovered: "
            f"{dict(plan.uncovered)}. {_no_layer_hint(plan.uncovered.values())}"
        )

    gens: list[torch.Generator] = [] if generator is None else [generator]
    total = Result()

    for i, batch in enumerate(chain([first], it)):
        x, y, w = _unpack(batch, i)

        if plan.fisher == "empirical" and y is None:
            raise FactorError(
                f'fisher="empirical" needs targets, and batch {i} has none: pass batches of '
                f'(inputs, targets), or fisher="exact" or "mc"'
            )

        def factors(f: Tensor, y: Tensor | None = y) -> OutputFactors:
            if not gens:
                gens.append(torch.Generator(device=f.device).manual_seed(0))

            return likelihood.factors(
                f,
                y,
                fisher=plan.fisher,
                mc_samples=plan.mc_samples or 1,
                generator=gens[0],
                grouping="full",
            )

        pm = None if position_mask is None else position_mask(x)

        def masks_for(
            f: Tensor, positions: Mapping[str, int], y: Tensor | None = y, pm: Tensor | None = pm
        ) -> tuple[Mapping[str, Tensor], Tensor | None, tuple[int, ...]]:
            return build_masks(f, positions, likelihood, y, pm)

        total = total + run(
            model,
            None,
            x,
            factors,
            layers=list(plan.layers),
            call=call,
            diagonal=method == "diagonal",
            kfac=plan.form,
            weights=w,
            masks_for=masks_for,
            dtype=dtype,
            rules=rules,
            check_reuse=True,
            create_graph=create_graph,
            chunk_bytes=2**28,
        )

    return Result(total.diagonal, total.kron, dict(plan.uncovered))


def kfac(
    model: nn.Module,
    batches: Iterable[Batch],
    likelihood: Likelihood,
    *,
    layers: Sequence[str] | None = None,
    fisher: FisherOption = "auto",
    mc_samples: int | None = None,
    form: FormOption = "auto",
    forward: Forward | None = None,
    position_mask: Callable[[Any], Tensor] | None = None,
    dtype: torch.dtype = torch.float64,
    generator: torch.Generator | None = None,
    create_graph: bool = False,
    rules: Mapping[type[nn.Module], LayerRule] = DEFAULT_RULES,
) -> Result:
    """KFAC factors of the model's layers, summed over the batches, with defaults.

    The choices come from the first batch (see `plan`, which prints them): the layers,
    exact factors when they take at most `EXACT_MAX_PASSES` backward passes per batch (one
    per output position and entry of an event, factors grouped `"full"`) else Monte Carlo
    with `MC_SAMPLES["kfac"]` samples, and the form `"expand"`. Exact and Monte Carlo
    target the same matrix: MC draws each position's label independently, and `"full"`
    is its expectation. Every batch then goes through `compute` with them, and the results
    are added. The model is never changed.

    `compute` with factors grouped `"columns"` gives Curvlinops' exact KFAC instead, which
    keeps the cross terms between positions; it differs from `"full"` when positions
    interact (attention, a convolution before an upsampling).

    Args:
        model: The model.
        batches: An iterable of `(inputs, targets)` or `(inputs, targets, weights)`, a
            `DataLoader` say. `targets` may be `None` unless `fisher="empirical"` or the
            likelihood needs them for void labels.
        likelihood: `hk.Categorical`, `hk.Bernoulli`, `hk.Gaussian`, `hk.FromHessian`, or
            any `Likelihood`.
        layers: Module paths to compute for. `None` picks every module whose type has a
            rule, whose own parameters all require grad, which ran once on the first batch
            and shares no parameter. Given, the list goes to `compute` as it is.
        fisher: `"auto"`, or `"exact"`, `"mc"` or `"empirical"`.
        mc_samples: Samples per example for `"mc"`; `None` takes `MC_SAMPLES["kfac"]`.
        form: `"auto"` (`"expand"`), or `"expand"` or `"reduce"`. Reduce sums a layer's
            output gradients over its positions before the outer product: cheaper, but it
            cancels to zero when positions enter the output with opposite signs.
        forward: `forward(model, inputs)` returns the output tensor, the batch first. The
            default is `model(inputs)`; for a Hugging Face model,
            `lambda m, x: m(**x).logits`.
        position_mask: `position_mask(inputs)` returns a mask `[N, T]` (the attention mask),
            1 at positions to keep. It masks every layer with `T` positions, and the output
            too when that has `T` positions, together with the likelihood's output mask.
            A layer whose positions match neither the output's, nor 1, nor this mask's
            (a downsampled convolution under void pixels) keeps all its positions of every
            example with an unmasked output: its `G` and diagonal stay exact, since void
            outputs have zero factors, and its `A` counts those positions. `plan` shows the
            mask of each layer. For a finer mask, call `compute` with `masks={...}`.
        dtype: The dtype the sums accumulate in.
        generator: Random generator for `"mc"`. `None` uses a new one seeded 0 on every
            call, so results are reproducible.
        create_graph: Make the results differentiable in the model's parameters.
        rules: Layer rules by module type.

    Returns:
        A `Result` with a `LayerKron` per layer and `uncovered`, the trainable parameters
        no layer covers with the reason.

    Raises:
        FactorError: The likelihood can't give the chosen Fisher; `"empirical"` without
            targets; no layer to compute for; or a mask doesn't fit.
        ValueError: `batches` is empty, or a batch is not a tuple of 2 or 3.
        HessiankitError: Whatever `compute` raises, such as for an explicit layer it
            refuses.

    Examples:
        >>> import torch, hessiankit as hk
        >>> from torch import nn
        >>> model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))
        >>> batches = [(torch.randn(16, 4), torch.randint(0, 3, (16,))) for _ in range(2)]
        >>> result = hk.kfac(model, batches, hk.Categorical())
        >>> kron = result.kron["2"]
        >>> kron.a.shape, kron.g.shape, kron.total_weight.item()
        (torch.Size([9, 9]), torch.Size([3, 3]), 32.0)
    """

    return _front(
        "kfac",
        model,
        batches,
        likelihood,
        layers=layers,
        fisher=fisher,
        mc_samples=mc_samples,
        form=form,
        forward=forward,
        position_mask=position_mask,
        dtype=dtype,
        generator=generator,
        create_graph=create_graph,
        rules=rules,
    )


def diagonal(
    model: nn.Module,
    batches: Iterable[Batch],
    likelihood: Likelihood,
    *,
    layers: Sequence[str] | None = None,
    fisher: FisherOption = "auto",
    mc_samples: int | None = None,
    forward: Forward | None = None,
    position_mask: Callable[[Any], Tensor] | None = None,
    dtype: torch.dtype = torch.float64,
    generator: torch.Generator | None = None,
    create_graph: bool = False,
    rules: Mapping[type[nn.Module], LayerRule] = DEFAULT_RULES,
) -> Result:
    """The GGN diagonal of the model's layers, summed over the batches, with defaults.

    As `kfac`, without `form`: exact factors when they take at most `EXACT_MAX_PASSES`
    backward passes per batch (one per position and entry of an event, factors grouped
    `"full"`), else Monte Carlo with `MC_SAMPLES["diagonal"]` samples. With exact factors
    the diagonal is exact.

    Args:
        model: The model.
        batches: An iterable of `(inputs, targets)` or `(inputs, targets, weights)`.
        likelihood: The likelihood.
        layers: Module paths, or `None` for the default (see `kfac`).
        fisher: `"auto"`, or `"exact"`, `"mc"` or `"empirical"`.
        mc_samples: Samples per example for `"mc"`; `None` takes `MC_SAMPLES["diagonal"]`.
        forward: `forward(model, inputs)` returns the output tensor.
        position_mask: `position_mask(inputs)` returns a mask `[N, T]`. See `kfac`, also for
            a layer whose positions don't match the output's: it keeps all its positions of
            every example with an unmasked output, which leaves the diagonal exact.
        dtype: The dtype the sums accumulate in.
        generator: Random generator for `"mc"`; `None` seeds a new one with 0.
        create_graph: Make the results differentiable in the model's parameters.
        rules: Layer rules by module type.

    Returns:
        A `Result` with a `LayerDiagonal` per layer and `uncovered`.

    Raises:
        FactorError: As for `kfac`.
        ValueError: As for `kfac`.

    Examples:
        >>> import torch, hessiankit as hk
        >>> from torch import nn
        >>> model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))
        >>> batches = [(torch.randn(16, 4), torch.randint(0, 3, (16,))) for _ in range(2)]
        >>> result = hk.diagonal(model, batches, hk.Categorical())
        >>> {k: tuple(v.shape) for k, v in result.by_parameter().items()}
        {'0.weight': (8, 4), '0.bias': (8,), '2.weight': (3, 8), '2.bias': (3,)}
    """

    return _front(
        "diagonal",
        model,
        batches,
        likelihood,
        layers=layers,
        fisher=fisher,
        mc_samples=mc_samples,
        form="auto",
        forward=forward,
        position_mask=position_mask,
        dtype=dtype,
        generator=generator,
        create_graph=create_graph,
        rules=rules,
    )


def plan(
    model: nn.Module,
    batch: Batch,
    likelihood: Likelihood,
    *,
    method: Method = "kfac",
    layers: Sequence[str] | None = None,
    fisher: FisherOption = "auto",
    mc_samples: int | None = None,
    form: FormOption = "auto",
    forward: Forward | None = None,
    position_mask: Callable[[Any], Tensor] | None = None,
    dtype: torch.dtype = torch.float64,
    generator: torch.Generator | None = None,
    create_graph: bool = False,
    rules: Mapping[type[nn.Module], LayerRule] = DEFAULT_RULES,
) -> Plan:
    """What `kfac` or `diagonal` would do on this batch, and why, without computing it.

    The model runs forward once under `no_grad`, with its buffers cloned, to find the layers
    and the output's shape; no Hessian or output factor is computed. The options are those
    of `kfac` (`form` only with `method="kfac"`); `generator` and `create_graph` don't
    change the plan and are taken so the same keywords work for both.

    Returns:
        A `Plan`; `print` it for a table of the layers, the uncovered parameters and the
        choices with their reasons.

    Raises:
        FactorError: As for `kfac`.
        UnsupportedLayerError: `layers` names a module the model doesn't have, or one
            `compute` would refuse.

    Examples:
        >>> import torch, hessiankit as hk
        >>> from torch import nn
        >>> model = nn.Sequential(nn.Linear(4, 8), nn.LayerNorm(8), nn.Linear(8, 3))
        >>> batch = (torch.randn(16, 4), torch.randint(0, 3, (16,)))
        >>> print(hk.plan(model, batch, hk.Categorical()))
        hk.plan: kfac on output [16, 3], event axes (1,), 1 position per example
        layer  type    T  params  A  G  mask
        0      Linear  1  40      5  8  none
        2      Linear  1  27      9  3  none
        uncovered (trainable, not computed):
          1.weight  no rule for LayerNorm
          1.bias    no rule for LayerNorm
        fisher: exact (3 backward passes per batch, at most EXACT_MAX_PASSES = 64)
        form: expand (reduce is opt-in: it cancels to zero when positions enter with opposite signs)
        backward passes per batch: 3
        memory: 1.4 KiB in float64
    """

    del generator, create_graph
    inputs, targets, _ = _unpack(batch, 0)

    return make_plan(
        model,
        _caller(model, forward),
        inputs,
        targets,
        likelihood,
        method=method,
        layers=layers,
        fisher=fisher,
        mc_samples=mc_samples,
        form=form,
        position_mask=position_mask,
        dtype=dtype,
        rules=rules,
    )
