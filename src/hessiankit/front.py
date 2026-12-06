"""The front door: `kfac`, `diagonal` and `plan`, with defaults from the likelihood.

Each call takes the model, an iterable of batches and a likelihood, picks the layers, the
Fisher and the KFAC form by the rule in `hessiankit.defaults` on the first batch, runs
`compute` on every batch with those choices, and returns the sum. `plan` states the
choices without computing.
"""

import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from itertools import chain
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.func import functional_call

from hessiankit.compute import KFACType, Masks, _run
from hessiankit.defaults import (
    REDUCE_CANCEL_RATIO,
    FisherOption,
    FormOption,
    Method,
    Plan,
    build_masks,
    form_for,
    make_plan,
    ratio,
)
from hessiankit.errors import FactorError, HessiankitWarning
from hessiankit.factors import OutputFactors
from hessiankit.likelihoods import Likelihood
from hessiankit.results import LayerKron, Result
from hessiankit.rules import DEFAULT_RULES, LayerRule

Batch = tuple[Any, Tensor | None] | tuple[Any, Tensor | None, Tensor]
"""`(inputs, targets)` or `(inputs, targets, weights)`; `targets` may be `None`.

`weights` are per-example weights `[N]`: a weight `k` counts the example `k` times.
"""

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
        hint = ""

        if isinstance(batch, Mapping):
            hint = (
                '; for a loader of dicts, pass ((b, b["labels"]) for b in loader) and '
                "pick the model's inputs out of b with forward="
            )

        raise ValueError(
            f"batch {i} must be (inputs, targets) or (inputs, targets, weights), with targets "
            f"None when there are none; got {type(batch).__name__}"
            + (f" of length {len(batch)}" if isinstance(batch, tuple | list) else "")
            + hint
        )

    return batch[0], batch[1], batch[2] if len(batch) == 3 else None


def _check_likelihood(likelihood: Any) -> None:
    """Refuse a likelihood class, a string or anything else that isn't a `Likelihood`."""

    if isinstance(likelihood, type):
        raise TypeError(
            f"likelihood must be an instance, not the class {likelihood.__name__}: pass "
            f"{likelihood.__name__}(), e.g. hk.Categorical()"
        )

    if not isinstance(likelihood, Likelihood):
        raise TypeError(
            f"likelihood must be a Likelihood, such as hk.Categorical(), hk.Bernoulli(), "
            f"hk.Gaussian() or hk.FromHessian(...); got {type(likelihood).__name__}"
        )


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

    _check_likelihood(likelihood)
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

    if not plan.layers and not plan.uncovered:
        raise FactorError(
            f"no layer to compute for: no parameter of {type(model).__name__} requires grad. "
            f"Call requires_grad_(True) on the parameters to compute for"
        )

    if not plan.layers:
        raise FactorError(
            "no layer to compute for; every trainable parameter is uncovered: "
            f"{dict(plan.uncovered)}. {_no_layer_hint(plan.uncovered.values())}"
        )

    gens: list[torch.Generator] = [] if generator is None else [generator]
    total = Result()
    forms: dict[str, KFACType] = {}
    r: dict[str, float] = {}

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
        ) -> Masks:
            return build_masks(f, positions, likelihood, y, pm)

        kfac: KFACType | Mapping[str, KFACType] | Literal["both"] | None = None
        stats: dict[str, tuple[Tensor, Tensor]] | None = None
        both: dict[str, dict[KFACType, LayerKron]] = {}

        if method == "kfac" and i == 0:
            stats = {}

            if plan.form == "auto":
                kfac = "both" if plan.output_positions == 1 else "expand"
            else:
                kfac = plan.form
        elif method == "kfac":
            kfac = forms

        part = _run(
            model,
            None,
            x,
            factors,
            layers=list(plan.layers),
            call=call,
            diagonal=method == "diagonal",
            kfac=kfac,
            weights=w,
            masks_for=masks_for,
            dtype=dtype,
            rules=rules,
            check_reuse=True,
            create_graph=create_graph,
            chunk_bytes=2**28,
            a_positions="support",
            coherence=stats,
            both=both,
        )

        if stats is not None:
            r = {name: ratio(*stats[name]) for name in plan.layers}
            forms = _pick(plan, r)

            if both:
                part = Result(part.diagonal, {n: both[n][f] for n, f in forms.items()})

        total = total + part

    krons = {name: replace(k, coherence=r[name]) for name, k in total.kron.items()}

    return Result(total.diagonal, krons, dict(plan.uncovered))


def _pick(plan: Plan, r: Mapping[str, float]) -> dict[str, KFACType]:
    """The form of each layer: by `form_for` under `"auto"`, else the given one.

    A given `"reduce"` warns for each layer whose output gradients cancel.
    """

    if plan.form == "auto":
        p = plan.output_positions

        return {name: form_for(v, p) or "expand" for name, v in r.items()}

    if plan.form == "reduce":
        for name, v in r.items():
            if v >= REDUCE_CANCEL_RATIO:
                continue

            warnings.warn(
                f"{name}: its output gradients cancel over its {plan.layers[name].positions} "
                f"positions on the first batch, so the reduce form's G is close to zero "
                f"(coherence r = {v:.3f}, below REDUCE_CANCEL_RATIO = {REDUCE_CANCEL_RATIO}). "
                f'Pass form="auto", which takes expand for such a layer, or form="expand"',
                HessiankitWarning,
                stacklevel=4,
            )

    form: KFACType = "reduce" if plan.form == "reduce" else "expand"

    return dict.fromkeys(r, form)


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
    with `MC_SAMPLES["kfac"]` samples, and each layer's form. Exact and Monte Carlo
    target the same matrix: MC draws each position's label independently, and `"full"`
    is its expectation. Every batch then goes through `compute` with them, and the results
    are added: a later batch with more positions keeps the first batch's exact or MC. The
    model is never changed, and it runs in the mode it is in: call `model.eval()` first, or
    batch statistics couple the examples and dropout makes the result random.

    The form is expand on every layer when the output has several positions per example
    (tokens, pixels). With one, it is picked per layer on the first batch, from the
    coherence `r` of the layer's output gradients `d_nte`:
    `sum_n w_n sum_e ||sum_t d_nte||^2` over `sum_n w_n sum_e sum_t ||d_nte||^2`, the trace
    of reduce's `G` over expand's. Reduce when `r > REDUCE_COHERENCE` (positions pooled into
    the output, where expand's `G` is up to `T` times too small), else expand (one position
    reaching the output, or gradients that cancel, as for a pair `r(a) - r(b)` or attention
    keys). Both forms are computed on the first batch, so picking costs no extra backward
    pass. Each
    `LayerKron` records its `form` and `coherence`. `A` and `T_n` count only the positions
    where the layer's output gradient is nonzero (`compute`'s `a_positions="support"`): a
    head that runs on every token of which the last is kept gets the last token's `A`.

    Void labels (the likelihood's `ignore_index`) zero the output factors at their
    positions, which then add nothing to `G` or the diagonal; they are also left out of a
    layer's `A` and `T_n` when the layer has the output's positions. Their output gradients
    at hidden layers stay, since a position without a loss can still feed the kept outputs
    (attention, a 3x3 convolution), so `G` and the diagonal are those of the masked loss.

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
            rule, whose own parameters all require grad, which ran once on the first batch,
            which the output depends on, and which shares no parameter. Given, the list goes
            to `compute` as it is.
        fisher: `"auto"`, or `"exact"`, `"mc"` or `"empirical"`.
        mc_samples: Samples per example for `"mc"`; `None` takes `MC_SAMPLES["kfac"]`.
        form: `"auto"`, as above, or `"expand"` or `"reduce"` for every layer.
            Reduce sums a layer's output gradients over its positions before the outer
            product, which cancels to zero when positions enter the output with opposite
            signs; a given `"reduce"` warns (`HessiankitWarning`) for a layer whose `r` is
            below `REDUCE_CANCEL_RATIO` on the first batch.
        forward: `forward(model, inputs)` returns the output tensor, the batch first. The
            default is `model(inputs)`; for a Hugging Face model,
            `lambda m, x: m(**x).logits`.
        position_mask: `position_mask(inputs)` returns a mask `[N, T]` (the attention mask),
            1 at positions to keep. Masked positions are deleted, as padding should be: in
            every layer with `T` positions they add nothing to `A`, `G`, the diagonal or
            `T_n`, and when the output has `T` positions it masks the output too, together
            with the likelihood's output mask. A layer whose positions match neither the
            output's, nor 1, nor this mask's (a downsampled convolution under void pixels)
            counts all its positions of every example with an unmasked output in `A`.
            `plan` shows the mask of each layer. For a finer mask, call `compute` with
            `masks={...}`.
        dtype: The dtype the sums accumulate in.
        generator: Random generator for `"mc"`. `None` uses a new one seeded 0 on every
            call, so results are reproducible.
        create_graph: Make the results differentiable in the model's parameters.
        rules: Layer rules by module type.

    Returns:
        A `Result` with a `LayerKron` per layer, with its `form` and `coherence`, and
        `uncovered`, the trainable parameters no layer covers with the reason.

    Raises:
        FactorError: The likelihood can't give the chosen Fisher; `"empirical"` without
            targets; no layer to compute for; or a mask doesn't fit.
        ValueError: `batches` is empty, a batch is not a tuple of 2 or 3, or `fisher` or
            `form` is not one of its values.
        TypeError: `likelihood` is a class or not a `Likelihood`.
        HessiankitError: Whatever `compute` raises, such as for an explicit layer it
            refuses.

    Examples:
        >>> import torch, hessiankit as hk
        >>> from torch import nn
        >>> model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)).eval()
        >>> batches = [(torch.randn(16, 4), torch.randint(0, 3, (16,))) for _ in range(2)]
        >>> result = hk.kfac(model, batches, hk.Categorical())
        >>> kron = result.kron["2"]
        >>> kron.a.shape, kron.g.shape, kron.total_weight.item(), kron.form
        (torch.Size([9, 9]), torch.Size([3, 3]), 32.0, 'expand')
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
    backward passes per batch on the first batch (one per position and entry of an event,
    factors grouped `"full"`), else Monte Carlo with `MC_SAMPLES["diagonal"]` samples. Call
    `model.eval()` first. With exact factors the result is the exact diagonal of the GGN of
    the loss summed over the kept positions: void labels drop out of the loss, and
    `position_mask` deletes the padded positions from every layer with as many.

    Args:
        model: The model.
        batches: An iterable of `(inputs, targets)` or `(inputs, targets, weights)`.
        likelihood: The likelihood.
        layers: Module paths, or `None` for the default (see `kfac`).
        fisher: `"auto"`, or `"exact"`, `"mc"` or `"empirical"`.
        mc_samples: Samples per example for `"mc"`; `None` takes `MC_SAMPLES["diagonal"]`.
        forward: `forward(model, inputs)` returns the output tensor.
        position_mask: `position_mask(inputs)` returns a mask `[N, T]` of positions to
            delete. See `kfac`.
        dtype: The dtype the sums accumulate in.
        generator: Random generator for `"mc"`; `None` seeds a new one with 0.
        create_graph: Make the results differentiable in the model's parameters.
        rules: Layer rules by module type.

    Returns:
        A `Result` with a `LayerDiagonal` per layer and `uncovered`.

    Raises:
        FactorError: As for `kfac`.
        ValueError: As for `kfac`.
        TypeError: As for `kfac`.

    Examples:
        >>> import torch, hessiankit as hk
        >>> from torch import nn
        >>> model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)).eval()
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

    The model runs forward once, with its buffers cloned, to find the layers and the
    output's shape, and one backward pass of the output's sum finds the layers it depends
    on. For KFAC with one output position per example, one more forward and backward pass,
    of a random combination of the output factors, estimates each layer's coherence `r`
    and the form it implies; no Hessian of the model is computed. The options are those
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
        >>> model = nn.Sequential(nn.Linear(4, 8), nn.LayerNorm(8), nn.Linear(8, 3)).eval()
        >>> batch = (torch.randn(16, 4), torch.randint(0, 3, (16,)))
        >>> print(hk.plan(model, batch, hk.Categorical()))
        hk.plan: kfac on output [16, 3], event axes (1,), 1 position per example
        layer  type    T  params  A  G  r     form    mask
        0      Linear  1  40      5  8  1.00  expand  none
        2      Linear  1  27      9  3  1.00  expand  none
        uncovered (trainable, not computed):
          1.weight  no rule for LayerNorm
          1.bias    no rule for LayerNorm
        fisher: exact (3 backward passes per batch, at most EXACT_MAX_PASSES = 64)
        form: auto (one output position: reduce where r > REDUCE_COHERENCE = 2.0, else expand)
        r: estimated from one backward pass (T when positions pool, 0 when they cancel)
        backward passes per batch: 3
        memory: 1.4 KiB in float64
    """

    del generator, create_graph
    _check_likelihood(likelihood)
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
