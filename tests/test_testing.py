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


def test_check_reduction_needs_two_examples():
    case = use_cases.mlp()
    x, y = case.batches[0]

    with pytest.raises(ValueError, match="at least 2 examples"):
        check_reduction(DenseBlock(), case.model, (x[:1], y[:1]), case.likelihood)


def test_docstring_examples_run():
    import doctest

    import hessiankit.testing

    result = doctest.testmod(hessiankit.testing)

    assert result.attempted >= 2
    assert result.failed == 0
