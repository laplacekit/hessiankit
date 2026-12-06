import warnings

import pytest
import torch
from curvlinops import KFACLinearOperator
from nets import make
from torch import nn

import hessiankit as hk

DT = torch.float64


class ClassFirst(nn.Module):
    """Moves the class axis of a `[N, T, C]` model to dim 1, as `nn.CrossEntropyLoss` wants."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, x):
        return self.inner(x).transpose(1, 2)


def setup(net_name: str, lik: str):
    """A model, inputs, layers, targets, the Curvlinops loss and `categorical`'s class axis."""

    net = make(net_name, n=6)
    model, layers, class_dim = net.model, net.layers, -1

    if net_name == "grouped_cnn":
        # Curvlinops unfolds with zero padding whatever the padding mode.
        model[0].padding_mode = "zeros"

    if net_name == "seq" and lik == "categorical":
        model, layers, class_dim = ClassFirst(model), [f"inner.{n}" for n in layers], 1

    with torch.no_grad():
        f = model(net.x)

    torch.manual_seed(3)

    if lik == "categorical":
        shape = f.shape[: class_dim % f.ndim] + f.shape[class_dim % f.ndim + 1 :]
        y = torch.randint(0, f.shape[class_dim], shape)
        loss = nn.CrossEntropyLoss(reduction="sum")

    elif lik == "bernoulli":
        y = torch.rand(f.shape, dtype=DT).round()
        loss = nn.BCEWithLogitsLoss(reduction="sum")

    else:
        y = torch.randn(f.shape, dtype=DT)
        loss = nn.MSELoss(reduction="sum")

    return model, net.x, layers, y, loss, class_dim


def factors_for(lik: str, kind: str, y, class_dim: int):
    if lik == "categorical":
        return lambda f: hk.categorical(
            f, kind=kind, targets=y, class_dim=class_dim, grouping="columns"
        )

    if lik == "bernoulli":
        return lambda f: hk.bernoulli(f, kind=kind, targets=y, grouping="columns")

    return lambda f: hk.gaussian(f, kind=kind, sigma=1.0, targets=y, grouping="columns")


def curvlinops_factors(model, x, y, loss, fisher: str, kfac: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        op = KFACLinearOperator(
            model,
            loss,
            [p for p in model.parameters()],
            [(x, y)],
            check_deterministic=False,
            fisher_type=fisher,
            kfac_approx=kfac,
            separate_weight_and_bias=False,
            num_data=x.shape[0],
        )
        op.compute_kronecker_factors()

    n = x.shape[0]

    return {k: n * v for k, v in op._input_covariances.items()}, dict(op._gradient_covariances)


def rel(a, b) -> float:
    return float((a - b).abs().max() / b.abs().max())


@pytest.mark.parametrize("net", ["mlp", "cnn", "grouped_cnn", "seq"])
@pytest.mark.parametrize("lik", ["categorical", "bernoulli", "gaussian"])
@pytest.mark.parametrize("fisher", ["exact", "empirical"])
@pytest.mark.parametrize("kfac", ["expand", "reduce"])
def test_kfac_matches_curvlinops(net, lik, fisher, kfac):
    model, x, layers, y, loss, class_dim = setup(net, lik)
    a_ref, g_ref = curvlinops_factors(
        model, x, y, loss, {"exact": "type-2", "empirical": "empirical"}[fisher], kfac
    )

    # MSELoss(sum) has Hessian 2 I, gaussian(sigma=1) has I; its gradient is twice ours.
    scale = 1.0 if lik != "gaussian" else {"exact": 0.5, "empirical": 0.25}[fisher]

    # Curvlinops averages a grouped convolution's patches over the groups.
    result = hk.compute(
        model,
        None,
        x,
        factors_for(lik, fisher, y, class_dim),
        layers=layers,
        kfac=kfac,
        conv_groups="average",
    )

    assert set(result.kron) == set(layers) == set(a_ref)
    assert result.diagonal == {}

    for name in layers:
        got = result.kron[name]
        torch.testing.assert_close(got.a, a_ref[name], rtol=1e-10, atol=1e-13)
        torch.testing.assert_close(got.g, scale * g_ref[name], rtol=1e-10, atol=1e-13)
        assert got.total_weight.item() == x.shape[0]
        assert got.a.dtype == got.g.dtype == DT

    print(
        f"{net} {lik} {fisher} {kfac}: "
        f"A {max(rel(result.kron[k].a, a_ref[k]) for k in layers):.1e} "
        f"G {max(rel(result.kron[k].g, scale * g_ref[k]) for k in layers):.1e}"
    )


def test_kfac_exact_single_example_rank_one():
    net = make("mlp", n=1)
    model = net.model
    y = torch.tensor([1])

    def factors(f):
        return hk.categorical(f, kind="empirical", targets=y)

    fac = factors(model(net.x).detach())
    v = fac.vectors[0, 0]

    for kfac in ("expand", "reduce"):
        result = hk.compute(model, None, net.x, factors, layers=net.layers, kfac=kfac)

        for name in net.layers:
            weight = dict(model.named_parameters())[f"{name}.weight"]
            bias = dict(model.named_parameters())[f"{name}.bias"]

            def out(w, b, name=name):
                params = {f"{name}.weight": w, f"{name}.bias": b}

                return torch.func.functional_call(model, params, (net.x,))[0]

            jw, jb = torch.func.jacrev(out, argnums=(0, 1))(weight.detach(), bias.detach())
            j = torch.cat([jw, jb.unsqueeze(-1)], -1).reshape(jw.shape[0], -1)  # [K, P]
            dense = j.T @ torch.outer(v, v) @ j

            got = result.kron[name]
            torch.testing.assert_close(torch.kron(got.g, got.a), dense, rtol=1e-10, atol=1e-14)


def test_kfac_with_diagonal_in_one_call():
    net = make("seq")

    def factors(f):
        return hk.categorical(f, kind="exact")

    both = hk.compute(
        net.model, None, net.x, factors, layers=net.layers, diagonal=True, kfac="reduce"
    )
    diag = hk.compute(net.model, None, net.x, factors, layers=net.layers, diagonal=True)
    kron = hk.compute(net.model, None, net.x, factors, layers=net.layers, kfac="reduce")

    for name in net.layers:
        assert torch.equal(both.diagonal[name].weight, diag.diagonal[name].weight)
        assert torch.equal(both.kron[name].a, kron.kron[name].a)
        assert torch.equal(both.kron[name].g, kron.kron[name].g)


def test_kfac_without_bias_has_no_bias_column():
    model = nn.Sequential(nn.Linear(4, 3, bias=False)).to(DT)
    x = torch.randn(5, 4, dtype=DT)
    result = hk.compute(
        model, None, x, lambda f: hk.categorical(f, kind="exact"), layers=["0"], kfac="expand"
    )

    torch.testing.assert_close(result.kron["0"].a, x.T @ x, rtol=1e-12, atol=0)


class Boom(torch.autograd.Function):
    """Identity forward; raises in backward, to show nothing was backpropagated."""

    @staticmethod
    def forward(ctx, x):
        return x.clone()

    @staticmethod
    def backward(ctx, g):
        raise RuntimeError("backward ran")


def test_kfac_refuses_negative_signs():
    net = make("mlp")
    torch.manual_seed(1)
    a = torch.randn(net.x.shape[0], 3, 3, dtype=DT)
    h = a + a.transpose(1, 2)

    assert (torch.linalg.eigvalsh(h) < 0).any()

    def call(params, x):
        return Boom.apply(torch.func.functional_call(net.model, params, (x,)))

    with pytest.raises(hk.FactorError, match="sign"):
        hk.compute(
            net.model,
            None,
            net.x,
            lambda f: hk.from_dense(h, (3,)),
            layers=net.layers,
            kfac="expand",
            call=call,
        )

    # Positive semidefinite factors from from_dense carry +1 signs and are taken.
    h_psd = a @ a.transpose(1, 2)
    result = hk.compute(
        net.model,
        None,
        net.x,
        lambda f: hk.from_dense(h_psd, (3,)),
        layers=net.layers,
        kfac="expand",
    )
    assert set(result.kron) == set(net.layers)


def test_nothing_requested_names_kfac():
    net = make("mlp")

    with pytest.raises(ValueError, match="kfac"):
        hk.compute(net.model, None, net.x, lambda f: hk.categorical(f, kind="exact"), layers=["0"])
