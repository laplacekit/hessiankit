"""The one-call functions `kfac`, `ekfac`, `diagonal`, `dense` and `estimate`, and `plan`.

Each call takes the model, an iterable of batches and a likelihood, picks the layers, the
Fisher and the KFAC form by the rule in `hessiankit.defaults` on the first batch, runs
`compute` on every batch with those choices, and returns the sum. `estimate` does the same
for any reductions, and `ekfac` runs `kfac` and then `estimate` with `EKFAC`. `plan`
reports the choices without computing anything.
"""

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from itertools import chain
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.func import functional_call

from hessiankit._capture import Stacked
from hessiankit._form import Coherence, Form, pick, ratio
from hessiankit.compute import Masks, _check_reductions, _run, _warn_if_training
from hessiankit.defaults import (
    KFAC_METHODS,
    FisherOption,
    Method,
    Plan,
    build_masks,
    check_dense_size,
    make_plan,
)
from hessiankit.errors import ArgumentTypeError, ConfigurationError, FactorError
from hessiankit.factors import OutputFactors
from hessiankit.likelihoods import Likelihood
from hessiankit.reductions import EKFAC, KFAC, Dense, Diagonal, KFACType, Reduction
from hessiankit.results import Result
from hessiankit.rules import DEFAULT_RULES, LayerRule

Batch = tuple[Any, Tensor | None] | tuple[Any, Tensor | None, Tensor]
"""`(inputs, targets)` or `(inputs, targets, weights)`; `targets` may be `None`.

`weights` are per-example weights `[N]`: a weight `k` has the effect of repeating the
example `k` times.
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

        raise ConfigurationError(
            f"batch {i} must be (inputs, targets) or (inputs, targets, weights), with targets "
            f"None when there are none; got {type(batch).__name__}"
            + (f" of length {len(batch)}" if isinstance(batch, tuple | list) else "")
            + hint
        )

    return batch[0], batch[1], batch[2] if len(batch) == 3 else None


def _check_likelihood(likelihood: Any) -> None:
    """Refuse a likelihood class, a string or anything else that isn't a `Likelihood`."""

    if isinstance(likelihood, type):
        raise ArgumentTypeError(
            f"likelihood must be an instance, not the class {likelihood.__name__}: pass "
            f"{likelihood.__name__}(), e.g. hk.Categorical()"
        )

    if not isinstance(likelihood, Likelihood):
        raise ArgumentTypeError(
            f"likelihood must be a Likelihood, such as hk.Categorical(), hk.Bernoulli(), "
            f"hk.Gaussian(), hk.FromHessian(...) or hk.FromLoss(...); "
            f"got {type(likelihood).__name__}"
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

    if any(r.startswith("its class ") for r in reasons):
        hints.append(
            "Pass rules= with a LayerRule for the subclasses whose output isn't their parent's"
        )

    return ". ".join(hints) or "Pass layers=... with layers that have a rule"


def _front(
    method: Method,
    model: nn.Module,
    batches: Iterable[Batch],
    likelihood: Likelihood,
    *,
    reductions: Mapping[str, Reduction] | None = None,
    layers: Sequence[str] | None,
    fisher: FisherOption,
    mc_samples: int | None,
    form: Form,
    forward: Forward | None,
    position_mask: Callable[[Any], Tensor] | None,
    dtype: torch.dtype,
    generator: torch.Generator | None,
    create_graph: bool,
    rules: Mapping[type[nn.Module], LayerRule],
    stacked: Stacked | None = None,
    warn_training: bool = True,
) -> Result:
    """Plan on the first batch, then `compute` on every batch with the plan's choices.

    `method="ekfac"` is `kfac` with `MC_SAMPLES["ekfac"]`, EKFAC's first pass.
    """

    _check_likelihood(likelihood)

    if method == "estimate":
        _check_reductions(reductions or {})

    if warn_training:
        _warn_if_training(model, stacklevel=4)

    it = iter(batches)
    first = next(it, None)

    if first is None:
        raise ConfigurationError("batches is empty; pass an iterable of (inputs, targets) batches")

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
        stacked=stacked,
        reductions=reductions,
        # KFAC's forms come from the first batch's own backward passes, below.
        coherence=False,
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
    todo = _first_reductions(method, plan, reductions, form)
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
                grouping=plan.grouping,
            )

        pm = None if position_mask is None else position_mask(x)

        def masks_for(
            f: Tensor, positions: Mapping[str, int], y: Tensor | None = y, pm: Tensor | None = pm
        ) -> Masks:
            return build_masks(f, positions, likelihood, y, pm)

        part = _run(
            model,
            None,
            x,
            factors,
            layers=list(plan.layers),
            call=call,
            reductions=todo,
            weights=w,
            masks_for=masks_for,
            dtype=dtype,
            rules=rules,
            stacked=stacked,
            check_reuse=True,
            create_graph=create_graph,
        )

        if method in KFAC_METHODS and i == 0:
            part, r, todo = _choose_forms(plan, form, part)

        total = total + part

    krons = dict(total.kron)
    form_used: Literal["expand", "reduce", "per layer"] | None = None

    # Only kfac measures r; a KFAC given to estimate keeps what it computed.
    if method in KFAC_METHODS:
        krons = {name: replace(k, coherence=r[name]) for name, k in krons.items()}
        forms = {k.form for k in krons.values()}
        form_used = "per layer"

        if len(forms) == 1:
            form_used = forms.pop()

    return replace(
        total,
        kron=krons,
        uncovered=dict(plan.uncovered),
        fisher=plan.fisher,
        mc_samples=plan.mc_samples if plan.fisher == "mc" else None,
        form=form_used,
    )


def _first_reductions(
    method: Method, plan: Plan, reductions: Mapping[str, Reduction] | None, form: Form
) -> dict[str, Reduction]:
    """The reductions of the first batch.

    For KFAC the first batch also gives each layer's coherence `r`, and both forms where
    one may be picked (one output position under `"auto"` and a layer with several, or a
    reduce given by layer), so `_choose_forms` keeps either without another backward pass.
    """

    if method == "diagonal":
        return {"diagonal": Diagonal()}

    if method == "dense":
        return {"dense": Dense()}

    if method == "estimate":
        return dict(reductions or {})

    first: KFACType = "reduce" if plan.form == "reduce" else "expand"
    todo: dict[str, Reduction] = {
        "kron": KFAC(first, a_positions="support"),
        "coherence": Coherence(),
    }

    by_layer = isinstance(form, Mapping) and "reduce" in form.values()

    # With one position per layer, the two forms are the same.
    several = any(info.positions > 1 for info in plan.layers.values())

    if by_layer or (plan.form == "auto" and plan.output_positions == 1 and several):
        todo["reduce"] = KFAC("reduce", a_positions="support")

    return todo


def _choose_forms(
    plan: Plan, form: Form, part: Result
) -> tuple[Result, dict[str, float], dict[str, Reduction]]:
    """Each layer's form, from the first batch.

    Returns:
        The first batch's `LayerKron` of each layer in its form, each layer's `r`, and the
        reductions of the later batches.
    """

    sums = part.extra["coherence"]
    r = {name: ratio(*s) for name, s in sums.items()}
    silent = {name for name, (_, squares) in sums.items() if not squares > 0}
    positions = {name: info.positions for name, info in plan.layers.items()}
    forms = pick(form, plan.output_positions, r, positions, silent)
    reduced = part.extra.get("reduce", {})
    kron = {
        n: reduced[n] if f == "reduce" and n in reduced else part.kron[n] for n, f in forms.items()
    }

    return Result(kron=kron), r, {"kron": KFAC(forms, a_positions="support")}


def kfac(
    model: nn.Module,
    batches: Iterable[Batch],
    likelihood: Likelihood,
    *,
    layers: Sequence[str] | None = None,
    fisher: FisherOption = "auto",
    mc_samples: int | None = None,
    form: Form = "auto",
    forward: Forward | None = None,
    position_mask: Callable[[Any], Tensor] | None = None,
    dtype: torch.dtype = torch.float64,
    generator: torch.Generator | None = None,
    create_graph: bool = False,
    rules: Mapping[type[nn.Module], LayerRule] = DEFAULT_RULES,
    stacked: Stacked | None = None,
) -> Result:
    """KFAC factors of the model's layers, summed over the batches, with defaults.

    The choices come from the first batch (see `plan`, which prints them): the layers;
    exact factors when they take at most `EXACT_MAX_PASSES` backward passes per batch (one
    per output position and entry of an event, factors grouped `"full"`), else Monte Carlo
    with `MC_SAMPLES["kfac"]` samples; and each layer's form. Exact and Monte Carlo
    target the same matrix: MC draws each position's label independently, and `"full"`
    is its expectation. Every batch then goes through `compute` with these choices, and the
    results are added. A later batch with more positions keeps the first batch's choice of
    exact or MC. The model is never changed, and it runs in the mode it is in: call
    `model.eval()` first, or batch statistics couple the examples and dropout makes the
    result random. A model with
    any module in training mode gets a `HessiankitWarning`, once per call.

    The form is expand on every layer when the output has several positions per example
    (tokens, pixels). With one, it is picked per layer on the first batch, from the
    coherence `r` of the layer's output gradients `d_nte`, which measures how much they
    agree across the layer's positions `t`:
    `sum_n w_n sum_e ||sum_t d_nte||^2` over `sum_n w_n sum_e sum_t ||d_nte||^2`, the trace
    of reduce's `G` over expand's. Reduce when `r > REDUCE_COHERENCE` (positions pooled into
    the output, where expand's `G` is up to `T` times too small), else expand (one position
    reaching the output, or gradients that cancel, as for a pair `r(a) - r(b)` or attention
    keys). Both forms are computed on the first batch, so picking costs no extra backward
    pass. Each `LayerKron` records its `form` and `coherence`. `A` and `T_n` include only
    the positions where the layer's output gradient is nonzero (`compute`'s
    `a_positions="support"`): a head that runs on every token, of which only the last
    reaches the output, gets the last token's `A`. An example the output gradients don't
    reach at all (a head it doesn't use) keeps all its positions in `A`, since it is still
    included in `total_weight`. A grouped convolution gets one `A` and one `G` per group,
    stacked on a leading axis (`LayerKron`).

    Void labels (the likelihood's `ignore_index`, such as -100 for padding tokens) zero the
    output factors at their positions, which then add nothing to `G` or the diagonal; they
    are also left out of a layer's `A` and `T_n` when the layer has the output's positions.
    Their output gradients at hidden layers stay, since a position without a loss can still
    feed the kept outputs (attention, a 3x3 convolution), so `G` and the diagonal are those
    of the masked loss.

    `compute` with factors grouped `"columns"` gives Curvlinops' exact KFAC instead, which
    keeps the cross terms between positions. In the expand form it differs from `"full"`
    when positions interact (attention, a convolution before an upsampling); in the reduce
    form it differs in general.

    Args:
        model: The model.
        batches: An iterable of `(inputs, targets)` or `(inputs, targets, weights)`, a
            `DataLoader` say. `targets` may be `None` unless `fisher="empirical"` or the
            likelihood needs them (void labels, `hk.FromLoss`).
        likelihood: `hk.Categorical`, `hk.Bernoulli`, `hk.Gaussian`, `hk.FromHessian`,
            `hk.FromLoss`, or any `Likelihood`.
        layers: Module paths to compute for. `None` picks every module whose class, or a
            parent class, has a rule, whose own parameters all require grad, which ran once
            on the first batch, which the output depends on, and which shares no parameter.
            A subclass whose output isn't its parent's is left out: on the first batch,
            autograd's gradient of its weight differs from the one its parent's rule builds
            from the layer's input and output gradient (the gradient check,
            `check_reuse`). A given list goes to `compute` as it is.
        fisher: `"auto"`, or `"exact"`, `"mc"` or `"empirical"`.
        mc_samples: Samples per example for `"mc"`; `None` takes `MC_SAMPLES["kfac"]`.
            With `fisher="exact"` or `"empirical"` it raises `ConfigurationError`.
        form: `"auto"`, as above, `"expand"` or `"reduce"` for every layer, or a form by
            layer path, `{"features.3": "reduce"}`, where the layers not listed take
            `"auto"`'s choice (`str(hk.plan(...))` prints this mapping for the layers whose
            `r` makes the choice unclear). Reduce sums a layer's output gradients over its
            positions before the outer product, which cancels to zero when positions enter
            the output with opposite signs; a given `"reduce"` warns (`HessiankitWarning`)
            for a layer whose `r` is below `REDUCE_CANCEL_RATIO` on the first batch.
        forward: `forward(model, inputs)` returns the output tensor, the batch first. The
            default is `model(inputs)`; for a Hugging Face model,
            `lambda m, x: m(**x).logits`.
        position_mask: `position_mask(inputs)` returns a mask `[N, T]` (the attention mask),
            1 at positions to keep. Masked positions are removed, as padding should be: in
            every layer with `T` positions they add nothing to `A`, `G`, the diagonal or
            `T_n`, and when the output has `T` positions it masks the output too, together
            with the likelihood's output mask. A layer whose positions match neither the
            output's, nor 1, nor this mask's (a downsampled convolution under void pixels)
            includes in `A` all its positions of every example with an unmasked output.
            `plan` shows the mask of each layer. For a finer mask, call `compute` with
            `masks={...}`.
        dtype: The dtype the results are summed in.
        generator: Random generator for `"mc"`. `None` uses a new one seeded 0 on every
            call, so results are reproducible.
        create_graph: Make the results differentiable in the model's parameters.
        rules: Layer rules by module type.
        stacked: Layers that see each example `k` times, stacked on dim 0 as `torch.cat`
            of `k` blocks of the batch, by path (`{path: k}`); see `compute`.

    Returns:
        A `Result` with a `LayerKron` per layer, with its `form` and `coherence`;
        `uncovered`, the trainable parameters no layer covers with the reason; and the
        choices made: `fisher` (exact, MC or empirical), `mc_samples` and `form`.

    Raises:
        FactorError: The likelihood can't give the chosen Fisher; `"empirical"` without
            targets; a target out of range for the likelihood (a void label without
            `ignore_index`, say); no layer to compute for; or a mask doesn't fit.
        ConfigurationError: `batches` is empty, a batch is not a tuple of 2 or 3, or
            `fisher` or `form` is not one of its values, or `form` names a layer that isn't
            computed for.
        ArgumentTypeError: `likelihood` is a class or not a `Likelihood`.
        HessiankitError: Whatever `compute` raises, such as for a given layer it can't
            compute for.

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
        stacked=stacked,
    )


def ekfac(
    model: nn.Module,
    batches: Iterable[Batch],
    likelihood: Likelihood,
    *,
    layers: Sequence[str] | None = None,
    fisher: FisherOption = "auto",
    mc_samples: int | None = None,
    form: Form = "auto",
    forward: Forward | None = None,
    position_mask: Callable[[Any], Tensor] | None = None,
    dtype: torch.dtype = torch.float64,
    generator: torch.Generator | None = None,
    rules: Mapping[type[nn.Module], LayerRule] = DEFAULT_RULES,
    stacked: Stacked | None = None,
) -> Result:
    """EKFAC of the model's layers: KFAC, then the GGN's diagonal in its eigenbases.

    Two passes over the batches. The first is `kfac` with these options, `mc_samples`
    defaulting to `MC_SAMPLES["ekfac"]`. The second is `estimate` with
    `hk.EKFAC.from_kfac` of its factors, on the same layers, with the first pass's
    `fisher` and `mc_samples`, and the same draws: with `generator=None` each pass seeds a
    new generator with 0, and a given generator's state is restored before the second
    pass. A `DataLoader` that shuffles gives the two passes different orders. With exact
    factors the result is the same; Monte Carlo labels then differ between the passes, as
    they would between two calls of `kfac`.

    `batches` must be iterable twice: a list, or a `DataLoader`, not an iterator or a
    generator. There is no `create_graph`; `hk.EKFAC` under `compute(create_graph=True)`
    differentiates the scale in fixed bases. `plan(method="ekfac")` prints the choices.

    Args:
        model: The model.
        batches: A list or a `DataLoader` of `(inputs, targets)` or
            `(inputs, targets, weights)`.
        likelihood: The likelihood.
        layers: Module paths, or `None` for the default (see `kfac`).
        fisher: `"auto"`, or `"exact"`, `"mc"` or `"empirical"`.
        mc_samples: Samples per example for `"mc"`, in both passes; `None` takes
            `MC_SAMPLES["ekfac"]`. With `fisher="exact"` or `"empirical"` it raises
            `ConfigurationError`.
        form: KFAC's form, as for `kfac`; it sets the bases, not how the scale is summed.
        forward: `forward(model, inputs)` returns the output tensor.
        position_mask: `position_mask(inputs)` returns a mask `[N, T]` of positions to
            keep. See `kfac`.
        dtype: The dtype the results are summed in.
        generator: Random generator for `"mc"`; `None` seeds a new one with 0 per pass.
        rules: Layer rules by module type.
        stacked: Layers that see each example `k` times, stacked on dim 0 as `torch.cat`
            of `k` blocks of the batch, by path (`{path: k}`); see `compute`.

    Returns:
        A `Result` with a `LayerKron` (the first pass) and a `LayerEKFAC` per layer,
        `uncovered`, and the choices: `fisher`, `mc_samples` and `form`.

    Raises:
        ConfigurationError: `batches` is an iterator (before any forward pass); and as for
            `kfac`.
        FactorError: As for `kfac`.
        ArgumentTypeError: As for `kfac`.

    Examples:
        >>> import torch, hessiankit as hk
        >>> from torch import nn
        >>> model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)).eval()
        >>> batches = [(torch.randn(16, 4), torch.randint(0, 3, (16,))) for _ in range(2)]
        >>> result = hk.ekfac(model, batches, hk.Categorical())
        >>> e = result.ekfac["2"]
        >>> e.qa.shape, e.qg.shape, e.scale.shape, e.total_weight.item()
        (torch.Size([9, 9]), torch.Size([3, 3]), torch.Size([3, 9]), 32.0)
    """

    if isinstance(batches, Iterator):
        raise ConfigurationError(
            f"batches is an iterator ({type(batches).__name__}), which runs out after one "
            f"pass, and EKFAC takes two passes; pass a list or a DataLoader"
        )

    state = None if generator is None else generator.get_state()
    first = _front(
        "ekfac",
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
        create_graph=False,
        rules=rules,
        stacked=stacked,
    )

    if generator is not None and state is not None:
        generator.set_state(state)

    second = _front(
        "estimate",
        model,
        batches,
        likelihood,
        reductions={"ekfac": EKFAC.from_kfac(first.kron)},
        layers=list(first.kron),
        fisher=first.fisher or "auto",
        mc_samples=first.mc_samples,
        form="auto",
        forward=forward,
        position_mask=position_mask,
        dtype=dtype,
        generator=generator,
        create_graph=False,
        rules=rules,
        stacked=stacked,
        warn_training=False,
    )

    return Result(
        kron=first.kron,
        ekfac=second.ekfac,
        uncovered=first.uncovered,
        fisher=first.fisher,
        mc_samples=first.mc_samples,
        form=first.form,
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
    stacked: Stacked | None = None,
) -> Result:
    """The GGN diagonal of the model's layers, summed over the batches, with defaults.

    As `kfac`, without `form`: exact factors when they take at most `EXACT_MAX_PASSES`
    backward passes per batch on the first batch (one per position and entry of an event,
    factors grouped `"full"`), else Monte Carlo with `MC_SAMPLES["diagonal"]` samples. Call
    `model.eval()` first: a model in training mode gets a `HessiankitWarning`. With exact
    factors the result is the exact diagonal of the GGN of the loss summed over the kept
    positions: void labels drop out of the loss, and `position_mask` removes the padded
    positions from every layer with as many positions as the mask.

    Args:
        model: The model.
        batches: An iterable of `(inputs, targets)` or `(inputs, targets, weights)`.
        likelihood: The likelihood.
        layers: Module paths, or `None` for the default (see `kfac`).
        fisher: `"auto"`, or `"exact"`, `"mc"` or `"empirical"`.
        mc_samples: Samples per example for `"mc"`; `None` takes `MC_SAMPLES["diagonal"]`.
            With `fisher="exact"` or `"empirical"` it raises `ConfigurationError`.
        forward: `forward(model, inputs)` returns the output tensor.
        position_mask: `position_mask(inputs)` returns a mask `[N, T]` of positions to
            keep. See `kfac`.
        dtype: The dtype the results are summed in.
        generator: Random generator for `"mc"`; `None` seeds a new one with 0.
        create_graph: Make the results differentiable in the model's parameters.
        rules: Layer rules by module type.
        stacked: Layers that see each example `k` times, stacked on dim 0 as `torch.cat`
            of `k` blocks of the batch, by path (`{path: k}`); see `compute`.

    Returns:
        A `Result` with a `LayerDiagonal` per layer, `uncovered`, `fisher` and
        `mc_samples`.

    Raises:
        FactorError: As for `kfac`.
        ConfigurationError: As for `kfac`.
        ArgumentTypeError: As for `kfac`.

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
        stacked=stacked,
    )


def dense(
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
    stacked: Stacked | None = None,
) -> Result:
    """The dense GGN block of each layer, summed over the batches, with defaults.

    As `diagonal`, with the whole block of each layer (`hk.Dense`): exact factors when they
    take at most `EXACT_MAX_PASSES` backward passes per batch on the first batch, else Monte
    Carlo with `MC_SAMPLES["dense"]` samples, the diagonal's count, so the block's diagonal
    is `diagonal`'s with the same draws. Call `model.eval()` first: a model in training mode
    gets a `HessiankitWarning`. Each block is `[P, P]`, `P` the layer's parameter count, in
    the order of the gradient matrices (`LayerDense`). A grouped convolution's block keeps
    the entries between groups. With the exact Fisher of a loss that isn't convex
    (`hk.FromLoss`), the blocks can be indefinite.

    Before any forward pass, it raises `ConfigurationError` when the blocks need more than
    `DENSE_MAX_ENTRIES` entries in all. With `layers=None` it adds up the blocks of every
    module that has a rule and whose parameters all require grad and are tied to no other
    module.
    `plan(method="dense")` prints the memory.

    Args:
        model: The model.
        batches: An iterable of `(inputs, targets)` or `(inputs, targets, weights)`.
        likelihood: The likelihood.
        layers: Module paths, or `None` for the default (see `kfac`).
        fisher: `"auto"`, or `"exact"`, `"mc"` or `"empirical"`.
        mc_samples: Samples per example for `"mc"`; `None` takes `MC_SAMPLES["dense"]`.
            With `fisher="exact"` or `"empirical"` it raises `ConfigurationError`.
        forward: `forward(model, inputs)` returns the output tensor.
        position_mask: `position_mask(inputs)` returns a mask `[N, T]` of positions to
            keep. See `kfac`.
        dtype: The dtype the results are summed in.
        generator: Random generator for `"mc"`; `None` seeds a new one with 0.
        create_graph: Make the results differentiable in the model's parameters.
        rules: Layer rules by module type.
        stacked: Layers that see each example `k` times, stacked on dim 0 as `torch.cat`
            of `k` blocks of the batch, by path (`{path: k}`); see `compute`.

    Returns:
        A `Result` with a `LayerDense` per layer, `uncovered`, `fisher` and `mc_samples`.

    Raises:
        ConfigurationError: The blocks need more than `DENSE_MAX_ENTRIES` entries; and as
            for `kfac`.
        FactorError: As for `kfac`.
        ArgumentTypeError: As for `kfac`.

    Examples:
        >>> import torch, hessiankit as hk
        >>> from torch import nn
        >>> model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)).eval()
        >>> batches = [(torch.randn(16, 4), torch.randint(0, 3, (16,))) for _ in range(2)]
        >>> result = hk.dense(model, batches, hk.Categorical())
        >>> {k: tuple(d.matrix.shape) for k, d in result.dense.items()}
        {'0': (40, 40), '2': (27, 27)}
    """

    check_dense_size(model, layers, rules, dtype)

    return _front(
        "dense",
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
        stacked=stacked,
    )


def estimate(
    model: nn.Module,
    batches: Iterable[Batch],
    likelihood: Likelihood,
    reductions: Mapping[str, Reduction],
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
    stacked: Stacked | None = None,
) -> Result:
    """Any reductions of the model's layers, summed over the batches, with the defaults.

    It runs reductions of one's own (see `Reduction`) with the defaults of `kfac` and
    `diagonal`, chosen on the first batch. The layers, the Fisher (exact or Monte Carlo with
    `MC_SAMPLES["estimate"]` samples, by the number of backward passes), the factors'
    grouping (`"full"`, unless the reductions ask for `"columns"` in `requires`), the masks,
    the example weights and the seeded generator are those of `kfac`. Every batch goes
    through `compute` with the reductions, and the results are added with their `merge`.
    Call `model.eval()` first (training mode warns, as in `kfac`);
    `plan(..., reductions=...)` shows the choices.

    Args:
        model: The model.
        batches: An iterable of `(inputs, targets)` or `(inputs, targets, weights)`.
        likelihood: The likelihood.
        reductions: Reductions by name, run in one pass per batch. `"diagonal"` takes an
            `hk.Diagonal`, `"kron"` an `hk.KFAC`, `"ekfac"` an `hk.EKFAC` and `"dense"` an
            `hk.Dense`; any other name's states go to `Result.extra[name]`. For KFAC with
            its automatic choice of form, call `kfac`.
        layers: Module paths, or `None` for the default (see `kfac`).
        fisher: `"auto"`, or `"exact"`, `"mc"` or `"empirical"`.
        mc_samples: Samples per example for `"mc"`; `None` takes `MC_SAMPLES["estimate"]`.
            With `fisher="exact"` or `"empirical"` it raises `ConfigurationError`.
        forward: `forward(model, inputs)` returns the output tensor.
        position_mask: `position_mask(inputs)` returns a mask `[N, T]` of positions to
            keep. See `kfac`.
        dtype: The dtype the results are summed in.
        generator: Random generator for `"mc"`; `None` seeds a new one with 0.
        create_graph: Make the results differentiable in the model's parameters.
        rules: Layer rules by module type.
        stacked: Layers that see each example `k` times, stacked on dim 0 as `torch.cat`
            of `k` blocks of the batch, by path (`{path: k}`); see `compute`.

    Returns:
        A `Result` with the states of each reduction by layer, `uncovered`, `fisher` and
        `mc_samples`.

    Raises:
        FactorError: As for `kfac`, and when a reduction refuses the factors' signs.
        ConfigurationError: As for `kfac`; the reductions ask for different groupings.
        ArgumentTypeError: As for `kfac`; `reductions` is not a mapping of reductions.

    Examples:
        >>> import torch, hessiankit as hk
        >>> from torch import nn
        >>> model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)).eval()
        >>> batches = [(torch.randn(16, 4), torch.randint(0, 3, (16,))) for _ in range(2)]
        >>> result = hk.estimate(model, batches, hk.Categorical(), {"d": hk.Diagonal()})
        >>> result.extra["d"]["2"].weight.shape
        torch.Size([3, 8])
    """

    return _front(
        "estimate",
        model,
        batches,
        likelihood,
        reductions=reductions,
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
        stacked=stacked,
    )


def plan(
    model: nn.Module,
    batch: Batch,
    likelihood: Likelihood,
    *,
    method: Method | None = None,
    reductions: Mapping[str, Reduction] | None = None,
    layers: Sequence[str] | None = None,
    fisher: FisherOption = "auto",
    mc_samples: int | None = None,
    form: Form = "auto",
    forward: Forward | None = None,
    position_mask: Callable[[Any], Tensor] | None = None,
    dtype: torch.dtype = torch.float64,
    generator: torch.Generator | None = None,
    create_graph: bool = False,
    rules: Mapping[type[nn.Module], LayerRule] = DEFAULT_RULES,
    stacked: Stacked | None = None,
) -> Plan:
    """What `kfac`, `ekfac`, `diagonal`, `dense` or `estimate` would do, without computing.

    The model runs forward once, with its buffers cloned, to find the layers and the
    output's shape. One backward pass finds the layers the output depends on and, for each
    layer whose rule came from a parent class, checks that autograd's weight gradient
    matches the one the rule builds from the layer's input and output gradient (the
    gradient check, `check_reuse`). For KFAC with one output position per example, one more
    forward and backward pass, of a random combination of the output factors, estimates each
    layer's coherence `r` and the form it implies; no Hessian of the model is computed. For
    KFAC with the exact Fisher, the plan notes output factors with negative signs, which
    `kfac` and `ekfac` refuse. The options are those of `kfac` (`form` only with
    `method="kfac"` or `"ekfac"`); `generator` and `create_graph` don't change the plan and
    are accepted so the same keywords work for every call.
    `method` is `"kfac"`, `"ekfac"` (KFAC's choices with `MC_SAMPLES["ekfac"]`, for its two
    passes, and the memory of the factors, bases and scale), `"diagonal"` or `"dense"` (the
    diagonal's choices, the memory of the blocks, and a note when `dense` would refuse
    them); `None` takes
    `"kfac"`, or `"estimate"` when `reductions` (those of `estimate`, by name) is given: the
    plan is then `estimate`'s, with the Fisher and the grouping they ask for and the memory
    of their states.

    Returns:
        A `Plan`; `print` it for a table of the layers, the uncovered parameters and the
        choices with their reasons.

    Raises:
        FactorError: As for `kfac`.
        UnsupportedLayerError: `layers` names a module the model doesn't have, or one
            `compute` would refuse.
        ConfigurationError: `reductions` with a `method` other than `"estimate"`; `form`
            not `"auto"` with a `method` other than `"kfac"` or `"ekfac"`; `form` naming a
            layer that isn't computed for.

    Examples:
        >>> import torch, hessiankit as hk
        >>> from torch import nn
        >>> model = nn.Sequential(
        ...     nn.Linear(4, 8), nn.LayerNorm(8), nn.PReLU(8), nn.Linear(8, 3)
        ... ).eval()
        >>> batch = (torch.randn(16, 4), torch.randint(0, 3, (16,)))
        >>> print(hk.plan(model, batch, hk.Categorical()))
        hk.plan: kfac on output [16, 3], event axes (1,), 1 position per example
        layer  type       T  params  A     G     r     form    mask
        0      Linear     1  40      5     8     1.00  expand  none
        1      LayerNorm  1  16      2 x8  1 x8  1.00  expand  none
        3      Linear     1  27      9     3     1.00  expand  none
        uncovered (trainable, not computed):
          2.weight  no rule for PReLU
        fisher: exact (3 backward passes per batch, at most EXACT_MAX_PASSES = 64)
        form: auto (one output position: reduce where r > REDUCE_COHERENCE = 4.0, else expand)
        r: estimated from one backward pass (T when positions pool, 0 when they cancel)
        backward passes per batch: 3
        memory: 1.7 KiB in float64
    """

    del generator, create_graph
    _check_likelihood(likelihood)
    inputs, targets, _ = _unpack(batch, 0)

    if method is None:
        method = "kfac" if reductions is None else "estimate"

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
        stacked=stacked,
        reductions=reductions,
    )
