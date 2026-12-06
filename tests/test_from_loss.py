import math
import warnings

import pytest
import torch
from reference import dense_ggn
from torch import nn

import hessiankit as hk

DT = torch.float64


def autograd_hessians(loss, f, y):
    """`[N, K, K]`: autograd's Hessian of `loss(f_n, y_n)`, one example at a time."""

    k = math.prod(f.shape[1:])
    out = []

    for i in range(f.shape[0]):

        def one(fi, i=i):
            return loss(fi, y[i])

        out.append(torch.autograd.functional.hessian(one, f[i].detach()).reshape(k, k))

    return torch.stack(out)


def autograd_scores(loss, f, y):
    """`[N, *f.shape[1:]]`: `torch.autograd.grad` of `loss(f_n, y_n)`, one example at a time."""

    out = []

    for i in range(f.shape[0]):
        fi = f[i].detach().clone().requires_grad_(True)
        (g,) = torch.autograd.grad(loss(fi, y[i]), fi)
        out.append(g)

    return torch.stack(out)


def cauchy(f, y):
    return torch.log1p((y - f) ** 2).sum()


def mlp(dtype=DT, out=3):
    torch.manual_seed(0)

    return nn.Sequential(nn.Linear(4, 6), nn.Tanh(), nn.Linear(6, out)).to(dtype).eval()


# The interface ---------------------------------------------------------------------------


def test_is_a_public_likelihood():
    lik = hk.FromLoss(nn.HuberLoss(reduction="sum"))

    assert "FromLoss" in hk.__all__
    assert isinstance(lik, hk.Likelihood)
    assert lik.fishers() == frozenset({"exact", "empirical"})
    assert lik.output_mask(torch.randn(3, 2), torch.randn(3, 2)) is None
    assert lik.event_axes(torch.randn(3, 4, 2)) == (2,)
    assert hk.FromLoss(cauchy, event_dims=2).event_axes(torch.randn(3, 4, 2)) == (1, 2)


@pytest.mark.parametrize("reduction", ["mean", "none"])
def test_a_loss_module_must_sum(reduction):
    with pytest.raises(hk.ConfigurationError, match='reduction="sum"'):
        hk.FromLoss(nn.MSELoss(reduction=reduction))


def test_a_summing_loss_module_and_a_plain_function_are_fine():
    hk.FromLoss(nn.CrossEntropyLoss(reduction="sum"))
    hk.FromLoss(cauchy)
    hk.FromLoss(nn.Identity())  # a module without `reduction`


# Exact factors ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(5, 3), (5, 4, 3)])
def test_mse_equals_gaussian(shape):
    # sum (y - f)^2 = (y - f)^2 / (2 sigma^2) with sigma = 1 / sqrt(2).
    torch.manual_seed(0)
    f, y = torch.randn(*shape, dtype=DT), torch.randn(*shape, dtype=DT)

    got = hk.FromLoss(nn.MSELoss(reduction="sum")).factors(f, y, fisher="exact")
    want = hk.Gaussian(sigma=1 / math.sqrt(2)).factors(f, y, fisher="exact")

    torch.testing.assert_close(got.dense(), want.dense())


@pytest.mark.parametrize("grouping", ["full", "columns"])
@pytest.mark.parametrize("shape", [(5, 4), (3, 6, 4)])
def test_cross_entropy_equals_categorical(shape, grouping):
    torch.manual_seed(0)
    f = torch.randn(*shape, dtype=DT)
    y = torch.randint(0, shape[-1], shape[:-1])

    lik = hk.FromLoss(nn.CrossEntropyLoss(reduction="sum"))
    got = lik.factors(f, y, fisher="exact", grouping=grouping)
    want = hk.Categorical().factors(f, y, fisher="exact", grouping=grouping)

    assert got.vectors.shape[1:] == want.vectors.shape[1:]

    if grouping == "full":
        torch.testing.assert_close(got.dense(), want.dense())

    # Each position's own Hessian, from either grouping.
    def per_position(fac):
        signs = torch.ones(fac.vectors.shape[:2], dtype=DT) if fac.signs is None else fac.signs
        v = fac.vectors.reshape(fac.num, f.shape[0], -1, shape[-1])

        return torch.einsum("en,entk,entl->ntkl", signs, v, v)

    torch.testing.assert_close(per_position(got), per_position(want))


def test_cross_entropy_with_label_smoothing_matches_autograd():
    torch.manual_seed(0)
    f, y = torch.randn(5, 4, dtype=DT), torch.randint(0, 4, (5,))
    loss = nn.CrossEntropyLoss(reduction="sum", label_smoothing=0.1)

    got = hk.FromLoss(loss).factors(f, y, fisher="exact")

    torch.testing.assert_close(got.dense(), autograd_hessians(loss, f, y))


def test_huber_matches_autograd_on_both_sides_of_delta():
    torch.manual_seed(0)
    f = torch.randn(6, 3, dtype=DT)
    r = torch.tensor([0.2, -0.5, 3.0], dtype=DT)  # |r| < delta = 1 for two, beyond for one
    y = f + r
    loss = nn.HuberLoss(reduction="sum")

    got = hk.FromLoss(loss).factors(f, y, fisher="exact").dense()
    want = autograd_hessians(loss, f, y)

    torch.testing.assert_close(got, want)
    torch.testing.assert_close(want[0], torch.diag(torch.tensor([1.0, 1.0, 0.0], dtype=DT)))


def test_event_dims_two():
    torch.manual_seed(0)
    f, y = torch.randn(4, 3, 2, dtype=DT), torch.randn(4, 3, 2, dtype=DT)

    got = hk.FromLoss(cauchy, event_dims=2).factors(f, y, fisher="exact")

    assert got.vectors.shape[1:] == f.shape
    torch.testing.assert_close(got.dense(), autograd_hessians(cauchy, f, y))


def test_cauchy_gives_signed_factors():
    torch.manual_seed(0)
    f = torch.randn(4, 2, dtype=DT)
    y = f + torch.tensor([0.1, 3.0], dtype=DT)

    fac = hk.FromLoss(cauchy).factors(f, y, fisher="exact")

    assert fac.signs is not None
    assert bool((fac.signs < 0).any())
    torch.testing.assert_close(fac.dense(), autograd_hessians(cauchy, f, y))


# Empirical factors -----------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(5, 3), (5, 4, 3)])
def test_empirical_is_the_gradient(shape):
    torch.manual_seed(0)
    f, y = torch.randn(*shape, dtype=DT), 2 * torch.randn(*shape, dtype=DT)
    loss = nn.HuberLoss(reduction="sum")

    fac = hk.FromLoss(loss).factors(f, y, fisher="empirical")

    # As for the other likelihoods, the factor is the negative gradient, with sign +1.
    assert fac.num == 1
    assert fac.signs is None
    torch.testing.assert_close(fac.vectors[0], -autograd_scores(loss, f, y))


def test_empirical_cross_entropy_equals_categorical():
    torch.manual_seed(0)
    f, y = torch.randn(3, 6, 4, dtype=DT), torch.randint(0, 4, (3, 6))

    got = hk.FromLoss(nn.CrossEntropyLoss(reduction="sum")).factors(f, y, fisher="empirical")
    want = hk.Categorical().factors(f, y, fisher="empirical")

    torch.testing.assert_close(got.vectors, want.vectors)


def test_empirical_keeps_the_graph_in_f():
    torch.manual_seed(0)
    f = torch.randn(4, 3, dtype=DT, requires_grad=True)
    y = torch.randn(4, 3, dtype=DT)

    fac = hk.FromLoss(nn.MSELoss(reduction="sum")).factors(f, y, fisher="empirical")
    (g,) = torch.autograd.grad(fac.vectors.sum(), f)

    # The factor is 2 (y - f), so its sum has gradient -2 in every entry.
    torch.testing.assert_close(g, torch.full_like(f, -2.0))


# Errors ----------------------------------------------------------------------------------


def test_mc_raises():
    lik = hk.FromLoss(nn.MSELoss(reduction="sum"))

    with pytest.raises(hk.FactorError, match=r'no sampler.*"exact".*"empirical"'):
        lik.factors(torch.randn(3, 2), torch.randn(3, 2), fisher="mc")


@pytest.mark.parametrize("fisher", ["exact", "empirical"])
def test_no_targets_raises(fisher):
    lik = hk.FromLoss(nn.MSELoss(reduction="sum"))

    with pytest.raises(hk.FactorError, match="targets"):
        lik.factors(torch.randn(3, 2), None, fisher=fisher)


def test_targets_without_the_position_axes_raise():
    lik = hk.FromLoss(nn.CrossEntropyLoss(reduction="sum"))

    with pytest.raises(hk.FactorError, match=r"\(3, 5\)"):
        lik.factors(torch.randn(3, 5, 4), torch.randint(0, 4, (3,)), fisher="exact")


def item_loss(f, y):
    return ((y - f) ** 2).sum() * float((y - f).abs().max().item())


def branch_loss(f, y):
    r = y - f

    if r.sum() > 0:
        return (r**2).sum()

    return r.abs().sum()


@pytest.mark.parametrize("loss", [item_loss, branch_loss])
@pytest.mark.parametrize("fisher", ["exact", "empirical"])
def test_a_loss_vmap_cannot_run_raises(loss, fisher):
    with pytest.raises(hk.FactorError, match=r"FromLoss.*torch\.func\.vmap") as error:
        hk.FromLoss(loss).factors(torch.randn(3, 2), torch.randn(3, 2), fisher=fisher)

    assert error.value.__cause__ is not None
    assert str(error.value.__cause__) in str(error.value)


@pytest.mark.parametrize("fisher", ["exact", "empirical"])
def test_a_loss_that_does_not_return_a_scalar_raises(fisher):
    lik = hk.FromLoss(lambda f, y: (y - f) ** 2)

    with pytest.raises(hk.FactorError, match="must return a scalar"):
        lik.factors(torch.randn(3, 2), torch.randn(3, 2), fisher=fisher)


@pytest.mark.parametrize("fisher", ["exact", "empirical"])
def test_a_warning_from_the_loss_is_not_wrapped(fisher):
    calls = []

    def loss(f, y):
        calls.append(1)

        if len(calls) > 1:
            warnings.warn("from the loss", UserWarning, stacklevel=1)

        return ((y - f) ** 2).sum()

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        with pytest.raises(UserWarning, match="from the loss"):
            hk.FromLoss(loss).factors(torch.randn(3, 2), torch.randn(3, 2), fisher=fisher)


# Through the front door ------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_diagonal_with_huber_equals_dense_ggn(dtype):
    model = mlp(dtype)
    x = torch.randn(8, 4, dtype=dtype)
    y = model(x).detach() + torch.randn(8, 3, dtype=dtype)  # residuals on both sides of 1
    loss = nn.HuberLoss(reduction="sum")

    result = hk.diagonal(model, [(x, y)], hk.FromLoss(loss), fisher="exact")

    ref = model.to(DT)
    f = ref(x.to(DT)).detach()
    h = autograd_hessians(loss, f, y.to(DT))
    want = dense_ggn(ref, None, x.to(DT), h)
    tol = {"rtol": 1e-10, "atol": 1e-14} if dtype == DT else {"rtol": 1e-4, "atol": 1e-6}

    assert result.fisher == "exact"

    for name in ("0", "2"):
        assert result.diagonal[name].weight.dtype == DT
        torch.testing.assert_close(result.diagonal[name].weight, want[f"{name}.weight"], **tol)
        torch.testing.assert_close(result.diagonal[name].bias, want[f"{name}.bias"], **tol)


def test_cauchy_runs_with_the_diagonal_and_kfac_refuses_it():
    model = mlp()
    x = torch.randn(8, 4, dtype=DT)
    y = model(x).detach() + 3 * torch.randn(8, 3, dtype=DT)
    lik = hk.FromLoss(cauchy)

    result = hk.diagonal(model, [(x, y)], lik)
    h = autograd_hessians(cauchy, model(x).detach(), y)
    want = dense_ggn(model, None, x, h)

    for name in ("0", "2"):
        torch.testing.assert_close(result.diagonal[name].weight, want[f"{name}.weight"])

    with pytest.raises(hk.FactorError, match="(?s)positive signs.*fisher='empirical'"):
        hk.kfac(model, [(x, y)], lik)

    assert set(hk.kfac(model, [(x, y)], lik, fisher="empirical").kron) == {"0", "2"}


def test_empirical_through_the_front_door():
    model = mlp()
    x = torch.randn(8, 4, dtype=DT)
    y = torch.randint(0, 3, (8,))

    got = hk.diagonal(
        model, [(x, y)], hk.FromLoss(nn.CrossEntropyLoss(reduction="sum")), fisher="empirical"
    )
    want = hk.diagonal(model, [(x, y)], hk.Categorical(), fisher="empirical")

    assert got.fisher == "empirical"

    for name in ("0", "2"):
        torch.testing.assert_close(got.diagonal[name].weight, want.diagonal[name].weight)


def test_auto_with_many_classes_behaves_as_from_hessian():
    # 100 classes take 100 exact passes, more than EXACT_MAX_PASSES: auto picks MC, which
    # neither FromHessian nor FromLoss gives.
    model = mlp(out=100)
    x, y = torch.randn(4, 4, dtype=DT), torch.randint(0, 100, (4,))

    def softmax_hessian(f, y):
        p = f.softmax(-1)

        return torch.diag_embed(p) - p.unsqueeze(-1) * p.unsqueeze(-2)

    with pytest.raises(hk.FactorError, match="EXACT_MAX_PASSES") as from_hessian:
        hk.diagonal(model, [(x, y)], hk.FromHessian(softmax_hessian))

    with pytest.raises(hk.FactorError, match="EXACT_MAX_PASSES") as from_loss:
        hk.diagonal(model, [(x, y)], hk.FromLoss(nn.CrossEntropyLoss(reduction="sum")))

    # The same refusal, each listing the Fishers it gives.
    for error in (from_hessian, from_loss):
        assert 'the default picked fisher="mc"' in str(error.value)

    assert 'Pass fisher="exact"' in str(from_hessian.value)
    assert 'Pass fisher="empirical" or fisher="exact"' in str(from_loss.value)

    got = hk.diagonal(
        model, [(x, y)], hk.FromLoss(nn.CrossEntropyLoss(reduction="sum")), fisher="exact"
    )
    want = hk.diagonal(model, [(x, y)], hk.Categorical(), fisher="exact")

    torch.testing.assert_close(got.diagonal["2"].weight, want.diagonal["2"].weight)


class SequenceNet(nn.Module):
    """Logits `[N, T, C]` from inputs `[N, T, 4]`, with a LayerNorm on each position."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(4, 6)
        self.norm = nn.LayerNorm(6)
        self.head = nn.Linear(6, 3)

    def forward(self, x):
        return self.head(torch.tanh(self.norm(self.fc(x))))


def sequence_data():
    torch.manual_seed(0)
    model = SequenceNet().to(DT).eval()

    return model, torch.randn(5, 4, 4, dtype=DT), torch.randint(0, 3, (5, 4))


@pytest.mark.parametrize("fisher", ["exact", "empirical"])
def test_cross_entropy_equals_categorical_on_positions_through_the_front_door(fisher):
    model, x, y = sequence_data()
    lik = hk.FromLoss(nn.CrossEntropyLoss(reduction="sum"))

    for method in (hk.kfac, hk.diagonal):
        got = method(model, [(x, y)], lik, fisher=fisher)
        want = method(model, [(x, y)], hk.Categorical(), fisher=fisher)

        for name in ("fc", "norm", "head"):
            if method is hk.kfac:
                torch.testing.assert_close(got.kron[name].a, want.kron[name].a)
                torch.testing.assert_close(got.kron[name].g, want.kron[name].g)
                assert got.kron[name].total_weight == want.kron[name].total_weight
            else:
                torch.testing.assert_close(got.diagonal[name].flat(), want.diagonal[name].flat())


def test_plan_with_from_loss_on_positions():
    model, x, y = sequence_data()

    got = hk.plan(model, (x, y), hk.FromLoss(nn.CrossEntropyLoss(reduction="sum")))
    want = hk.plan(model, (x, y), hk.Categorical())

    assert list(got.layers) == ["fc", "norm", "head"]
    assert got.output_positions == 4
    assert got.event_axes == want.event_axes
    assert got.backward_passes == want.backward_passes
    assert "hk.kfac" not in str(got)


def test_plan_says_kfac_refuses_signed_factors():
    model = mlp()
    x = torch.randn(8, 4, dtype=DT)
    y = model(x).detach() + 3 * torch.randn(8, 3, dtype=DT)

    text = str(hk.plan(model, (x, y), hk.FromLoss(cauchy)))

    assert "negative signs" in text
    assert "hk.kfac" in text

    # With several positions there is no coherence pass; the plan builds the factors once.
    seq, xs, _ = sequence_data()
    ys = 3 * torch.randn(5, 4, 3, dtype=DT)

    assert "negative signs" in str(hk.plan(seq, (xs, ys), hk.FromLoss(cauchy), method="ekfac"))
    assert "negative signs" not in str(
        hk.plan(model, (x, y), hk.FromLoss(cauchy), method="diagonal")
    )
    assert "negative signs" not in str(
        hk.plan(model, (x, y), hk.FromLoss(cauchy), fisher="empirical")
    )
