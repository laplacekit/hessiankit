"""`hessiankit.testing`: the dense GGN reference and `check_reduction`."""

from dataclasses import dataclass

import pytest
import torch
import use_cases
from reference import ggn_block, outer_sum
from test_reductions import DenseBlock
from torch import nn
from torch.func import functional_call, grad, vmap

import hessiankit as hk
from hessiankit.testing import check_reduction, dense_ggn, matrix_order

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
        reference=lambda block, layer: block,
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
        reference=lambda b, layer: b.diagonal(),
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
            reduction, case.model, case.batches[0], case.likelihood, reference=lambda b, layer: b
        )


def test_check_reduction_names_the_layer_and_the_relative_error():
    case = use_cases.mlp()

    with pytest.raises(AssertionError, match=r"layer '0'.*relative error 5\.0e-01"):
        check_reduction(
            Twice(), case.model, case.batches[0], case.likelihood, reference=lambda b, layer: b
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
            Unsigned(), case.model, case.batches[0], case.likelihood, reference=lambda b, layer: b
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


# reference(block, layer) ---------------------------------------------------------------


def test_reference_gets_each_layer():
    case = use_cases.cnn()
    seen = {}

    def reference(block, layer):
        seen[layer.name] = (layer, block.shape)

        return block

    check_reduction(DenseBlock(), case.model, case.batches[0], case.likelihood, reference=reference)

    assert set(seen) == {"0", "3", "6"}

    for name, (layer, shape) in seen.items():
        module = case.model.get_submodule(name)

        assert type(layer.module) is type(module)  # of the float64 copy
        assert layer.weight_shape == tuple(module.weight.shape)
        assert layer.d_out == module.weight.shape[0]
        assert layer.num_parameters == sum(p.numel() for p in module.parameters())
        assert shape == (layer.num_parameters, layer.num_parameters)
        assert layer.dtype == torch.float64
        assert layer.device == torch.device("cpu")


# matrix_order ----------------------------------------------------------------------------


def _matrix_index(d_out, d_in, has_bias):
    """The flat index (weight row-major, then the bias) of each entry of `[D_out, D_in (+1)]`."""

    weight = torch.arange(d_out * d_in).reshape(d_out, d_in)

    if not has_bias:
        return weight.flatten()

    bias = d_out * d_in + torch.arange(d_out)

    return torch.cat([weight, bias[:, None]], 1).flatten()


def _layer(module, d_in, groups=1):
    return hk.Layer(
        name="0",
        module=module,
        weight_shape=tuple(module.weight.shape),
        d_in=d_in,
        d_out=module.weight.shape[0],
        groups=groups,
        has_bias=module.bias is not None,
        dtype=DT,
        device=torch.device("cpu"),
    )


ORDER_CASES = {
    "linear": (lambda: nn.Linear(5, 4), (5,), 5, 1),
    "linear without bias": (lambda: nn.Linear(5, 4, bias=False), (5,), 5, 1),
    "grouped conv": (lambda: nn.Conv2d(4, 6, 3, groups=2), (4, 4, 4), 2 * 9, 2),
}


@pytest.mark.parametrize("name", list(ORDER_CASES))
def test_matrix_order_reorders_the_dense_block_into_gradient_matrices(name):
    make, shape, d_in, groups = ORDER_CASES[name]
    torch.manual_seed(0)
    module = make().to(DT)
    model = nn.Sequential(module, nn.Flatten()).eval()
    layer = _layer(module, d_in, groups)
    n = 7
    x = torch.randn(n, *shape, dtype=DT)
    v = torch.randn_like(model(x))

    p = matrix_order(layer)

    assert p.dtype == torch.long
    assert torch.equal(p, _matrix_index(layer.d_out, d_in, layer.has_bias))

    # Per-example gradients of <v_n, f_n> from torch.func, as matrices [D_out, D_in (+1)].
    params = {k: t.detach() for k, t in model.named_parameters()}

    def scalar(params, x, v):
        return (functional_call(model, params, (x[None],))[0] * v).sum()

    grads = vmap(grad(scalar), in_dims=(None, 0, 0))(params, x, v)
    g = grads["0.weight"].reshape(n, layer.d_out, d_in)

    if layer.has_bias:
        g = torch.cat([g, grads["0.bias"][..., None]], -1)

    g = g.reshape(n, -1)
    want = g.T @ g

    block = dense_ggn(model, None, x, lambda f: hk.OutputFactors(v[None]), layers=["0"])["0"]

    torch.testing.assert_close(block[p][:, p], want)
    torch.testing.assert_close(want[torch.argsort(p)][:, torch.argsort(p)], block)
    torch.testing.assert_close(block.diagonal()[p], want.diagonal())


# position_mask ---------------------------------------------------------------------------


def _tokens(n=6, t=4, kept=2):
    """A token-wise MLP on `[N, T, 4]`, labels at every position, `kept` positions kept."""

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 3)).to(DT).eval()
    mask = torch.rand(n, t).argsort(1) < kept
    inputs = {"x": torch.randn(n, t, 4, dtype=DT), "mask": mask}
    labels = torch.randint(0, 3, (n, t))

    return model, (inputs, labels)


def _token_kwargs():
    return {"forward": lambda m, b: m(b["x"])}


@dataclass(frozen=True)
class PerPosition(DenseBlock):
    """Each example's block over its counted positions `T_n`, as KFAC's `A` normalizes."""

    def update(self, state, c):
        scaled = hk.Capture(**{**vars(c), "weight": c.weight / c.positions.clamp(min=1)})

        return super().update(state, scaled)


@dataclass(frozen=True)
class PerAllPositions(DenseBlock):
    """Normalizes by all `T` positions: ignores `count_mask`."""

    def update(self, state, c):
        scaled = hk.Capture(**{**vars(c), "weight": c.weight / c.x.shape[1]})

        return super().update(state, scaled)


def test_dense_block_passes_with_a_position_mask():
    model, batch = _tokens()

    check_reduction(
        DenseBlock(),
        model,
        batch,
        hk.Categorical(),
        reference=lambda b, layer: b,
        position_mask=lambda x: x["mask"],
        **_token_kwargs(),
    )


def test_dense_block_passes_on_a_padded_encoder():
    case = use_cases.encoder()

    check_reduction(
        DenseBlock(),
        case.model,
        use_cases.concat(case.batches),
        case.likelihood,
        reference=lambda b, layer: b,
        **case.kwargs(),
    )


def test_position_mask_catches_a_normalizer_that_ignores_count_mask():
    model, batch = _tokens()
    lik = hk.Categorical()
    kw = _token_kwargs()

    # Without a mask, T_n = T = 4 and the two agree.
    for reduction in (PerPosition(), PerAllPositions()):
        check_reduction(reduction, model, batch, lik, reference=lambda b, layer: b / 4, **kw)

    def masked(reduction):
        check_reduction(
            reduction,
            model,
            batch,
            lik,
            reference=lambda b, layer: b / 2,
            position_mask=lambda x: x["mask"],
            **kw,
        )

    masked(PerPosition())

    with pytest.raises(AssertionError, match="reference"):
        masked(PerAllPositions())


# Errors ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class NoMerge:
    requires = hk.Requirements()

    def init(self, layer):
        return DenseBlock().init(layer)

    def update(self, state, c):
        return DenseBlock().update(state, c)


def test_a_reduction_without_merge_gets_estimates_message():
    case = use_cases.mlp()

    with pytest.raises(hk.ArgumentTypeError) as from_estimate:
        hk.estimate(case.model, case.batches, case.likelihood, {"r": NoMerge()})

    with pytest.raises(hk.ArgumentTypeError) as from_check:
        check_reduction(NoMerge(), case.model, case.batches[0], case.likelihood)

    want = str(from_estimate.value).removeprefix("reductions['r']")
    got = str(from_check.value).removeprefix("reduction")

    assert "lacks merge" in got
    assert got == want


@dataclass(frozen=True)
class Float64Field(DenseBlock):
    """Holds a float64 tensor, as a later pass holds the result of an earlier one."""

    scale: torch.Tensor = torch.ones(1, 1, dtype=DT)

    def update(self, state, c):
        return super().update(state, c) + 0 * (c.x[..., :1] @ self.scale).sum()


def test_an_error_inside_the_reduction_names_the_run_the_layer_and_the_method():
    case = use_cases.mlp()

    with pytest.raises(AssertionError, match=r"float32.*layer '0'.*Float64Field\.update") as info:
        check_reduction(Float64Field(), case.model, case.batches[0], case.likelihood)

    assert isinstance(info.value.__cause__, RuntimeError)
