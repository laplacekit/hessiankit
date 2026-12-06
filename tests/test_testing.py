"""`hessiankit.testing`: the dense GGN reference and `check_reduction`."""

from dataclasses import dataclass

import pytest
import torch
import use_cases
from reference import ggn_block, outer_sum
from test_reductions import DenseBlock

import hessiankit as hk
from hessiankit.testing import check_reduction, dense_ggn

DT = torch.float64


@pytest.mark.parametrize("name", ["mlp", "cnn", "encoder"])
def test_dense_ggn_equals_the_reference_block(name):
    case = use_cases.ALL[name]()
    x, y = case.batches[0]
    lik = case.likelihood
    plan = hk.plan(case.model, case.batches[0], lik, method="diagonal", **case.kwargs())
    layers = list(plan.layers)

    def factors(f):
        return lik.factors(f, y, fisher="exact")

    got = dense_ggn(case.model, None, x, factors, layers=layers, forward=case.forward)
    hessian = outer_sum(factors(case.run(x).detach()))

    assert list(got) == layers
    run = case.forward or (lambda m, x: m(x))

    for layer in layers:
        names = [f"{layer}.weight", f"{layer}.bias"]
        want = ggn_block(case.model, run, x, hessian, names)

        torch.testing.assert_close(got[layer], want)


def test_dense_ggn_takes_weights_and_params():
    case = use_cases.mlp()
    x, y = case.batches[0]
    w = torch.rand(x.shape[0], dtype=DT)
    params = {k: v.detach() * 1.5 for k, v in case.model.named_parameters()}

    def factors(f):
        return hk.categorical(f, kind="exact")

    got = dense_ggn(case.model, params, x, factors, layers=["0"], weights=w)
    want = sum(
        w[i] * dense_ggn(case.model, params, x[i : i + 1], factors, layers=["0"])["0"]
        for i in range(x.shape[0])
    )

    torch.testing.assert_close(got["0"], want)


@pytest.mark.parametrize("name", ["mlp", "cnn", "encoder"])
def test_dense_block_reduction_passes_against_dense_ggn(name):
    case = use_cases.ALL[name]()
    result = check_reduction(
        DenseBlock(),
        case.model,
        case.batches[0],
        case.likelihood,
        reference=lambda block: block,
        forward=case.forward,
    )

    assert result.extra


def test_builtins_pass_their_laws():
    case = use_cases.cnn()
    check_reduction(
        hk.Diagonal(),
        case.model,
        case.batches[0],
        case.likelihood,
        reference=torch.diagonal,
        view=lambda s: s.flat(),
    )
    check_reduction(hk.KFAC(), case.model, case.batches[0], case.likelihood)
    check_reduction(hk.KFAC("reduce"), case.model, case.batches[0], case.likelihood)


@dataclass(frozen=True)
class Averaging(DenseBlock):
    """Averages over the batch instead of summing: not a monoid over batches."""

    def update(self, state, c):
        return state + super().update(torch.zeros_like(state), c) / c.x.shape[0]


@dataclass(frozen=True)
class NotZero(DenseBlock):
    """`init` is not the identity of `merge`."""

    def init(self, layer):
        return super().init(layer) + 1


@dataclass(frozen=True)
class Twice(DenseBlock):
    """Twice the GGN: a monoid, but not the reference."""

    def update(self, state, c):
        return state + 2 * (super().update(torch.zeros_like(state), c))


@dataclass(frozen=True)
class Drifting(DenseBlock):
    """One percent off in float32 only: float32 and float64 disagree."""

    def update(self, state, c):
        new = super().update(state, c)

        return new * 1.01 if new.dtype == torch.float32 else new


@pytest.mark.parametrize(
    ("reduction", "match"),
    [
        (Averaging(), "monoid"),
        (NotZero(), "identity"),
        (Twice(), "reference"),
        (Drifting(), "float32"),
    ],
)
def test_check_reduction_catches_a_broken_law(reduction, match):
    case = use_cases.mlp()

    with pytest.raises(AssertionError, match=match):
        check_reduction(
            reduction, case.model, case.batches[0], case.likelihood, reference=lambda b: b
        )


def test_check_reduction_names_the_layer_and_the_relative_error():
    case = use_cases.mlp()

    with pytest.raises(AssertionError, match=r"layer '0'.*relative error 5\.0e-01"):
        check_reduction(
            Twice(), case.model, case.batches[0], case.likelihood, reference=lambda b: b
        )


def test_check_reduction_leaves_the_model_alone():
    case = use_cases.cnn()
    model = case.model
    before = {k: v.clone() for k, v in model.state_dict().items()}
    dtype = next(model.parameters()).dtype

    check_reduction(DenseBlock(), model, case.batches[0], case.likelihood)

    assert next(model.parameters()).dtype == dtype
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


def test_check_reduction_needs_three_examples():
    case = use_cases.mlp()
    x, y = case.batches[0]

    with pytest.raises(hk.ConfigurationError, match="at least 3 examples"):
        check_reduction(DenseBlock(), case.model, (x[:2], y[:2]), case.likelihood)


@dataclass(frozen=True)
class RunningMean:
    """The per-example mean of the dense block, with a merge that averages two means.

    The merge is right for two states of as many examples, so the identity and two equal
    halves pass; it is not associative.
    """

    requires = hk.Requirements()

    def init(self, layer):
        return DenseBlock().init(layer), 0

    def update(self, state, c):
        block = DenseBlock().update(torch.zeros_like(state[0]), c) / c.x.shape[0]

        return state[0] + block, c.x.shape[0]

    def merge(self, a, b):
        if a[1] == 0:
            return b

        if b[1] == 0:
            return a

        return (a[0] + b[0]) / 2, a[1] + b[1]


def test_check_reduction_catches_a_merge_that_is_not_associative():
    case = use_cases.mlp()
    x = torch.randn(6, 6, dtype=DT)
    y = torch.randint(0, 10, (6,))

    with pytest.raises(AssertionError, match="associativity"):
        check_reduction(RunningMean(), case.model, (x, y), case.likelihood)


@dataclass(frozen=True)
class Unweighted(DenseBlock):
    """Ignores the example weights."""

    def update(self, state, c):
        return super().update(state, hk.Capture(**{**vars(c), "weight": torch.ones_like(c.weight)}))


@dataclass(frozen=True)
class Unsigned(DenseBlock):
    """Takes negative signs and drops them."""

    def update(self, state, c):
        return super().update(state, hk.Capture(**{**vars(c), "sign": c.sign.abs()}))


def test_check_reduction_catches_ignored_weights():
    case = use_cases.mlp()

    with pytest.raises(AssertionError, match="weights: weight 2 vs the example repeated"):
        check_reduction(Unweighted(), case.model, case.batches[0], case.likelihood)


def test_check_reduction_catches_ignored_signs():
    case = use_cases.mlp()

    # With the likelihood's factors, all signs are +1 and Unsigned is DenseBlock.
    with pytest.raises(AssertionError, match="signed factors: reference"):
        check_reduction(
            Unsigned(), case.model, case.batches[0], case.likelihood, reference=lambda b: b
        )


def test_check_reduction_takes_a_float32_tolerance():
    case = use_cases.mlp()

    check_reduction(Drifting(), case.model, case.batches[0], case.likelihood, float32_rtol=0.1)


def test_docstring_examples_run():
    import doctest

    import hessiankit.testing

    result = doctest.testmod(hessiankit.testing)

    assert result.attempted >= 2
    assert result.failed == 0
