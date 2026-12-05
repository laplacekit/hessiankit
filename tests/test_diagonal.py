from copy import deepcopy

import pytest
import torch
from nets import make
from reference import dense_ggn, nll_hessian
from torch import nn

import hessiankit as hk

DT = torch.float64


def exact(lik: str):
    """Exact factors of a likelihood, as `compute` takes them, and its `nll` keywords."""

    if lik == "categorical":
        return (lambda f: hk.categorical(f, kind="exact")), {}

    if lik == "bernoulli":
        return (lambda f: hk.bernoulli(f, kind="exact")), {}

    return (lambda f: hk.gaussian(f, kind="exact", sigma=0.7)), {"sigma": 0.7}


def outputs(net, params=None) -> torch.Tensor:
    with torch.no_grad():
        return torch.func.functional_call(net.model, params or {}, (net.x,))


def assert_matches(result: hk.Result, dense: dict, layers, rtol=1e-10, atol=1e-14):
    assert set(result.diagonal) == set(layers)

    for name in layers:
        got = result.diagonal[name]
        torch.testing.assert_close(got.weight, dense[f"{name}.weight"], rtol=rtol, atol=atol)
        torch.testing.assert_close(got.bias, dense[f"{name}.bias"], rtol=rtol, atol=atol)


@pytest.mark.parametrize(
    "net,lik",
    [
        ("mlp", "categorical"),
        ("mlp", "bernoulli"),
        ("mlp", "gaussian"),
        ("cnn", "categorical"),
        ("grouped_cnn", "categorical"),
        ("seq", "categorical"),
        ("inplace", "categorical"),
    ],
)
def test_diagonal_equals_dense_ggn(net, lik):
    net = make(net)
    factors, kw = exact(lik)

    result = hk.compute(net.model, None, net.x, factors, layers=net.layers, diagonal=True)

    h = nll_hessian(lik, outputs(net), **kw)
    assert_matches(result, dense_ggn(net.model, None, net.x, h), net.layers)

    for name in net.layers:
        assert result.diagonal[name].total_weight.item() == net.x.shape[0]
        assert result.diagonal[name].weight.dtype == DT

    assert result.kron == {}


def test_diagonal_with_signed_factors():
    net = make("mlp")
    torch.manual_seed(1)
    a = torch.randn(net.x.shape[0], 3, 3, dtype=DT)
    h = a + a.transpose(1, 2)

    assert (torch.linalg.eigvalsh(h) < 0).any()

    result = hk.compute(
        net.model,
        None,
        net.x,
        lambda f: hk.from_dense(h, (3,)),
        layers=net.layers,
        diagonal=True,
    )

    assert_matches(result, dense_ggn(net.model, None, net.x, h), net.layers)


@pytest.mark.parametrize("net", ["seq", "cnn", "mlp"])
def test_diagonal_chunking_invariant(net):
    net = make(net, n=7)
    factors, _ = exact("categorical")

    def run(**kw):
        return hk.compute(net.model, None, net.x, factors, layers=net.layers, diagonal=True, **kw)

    small, default = run(chunk_bytes=1), run()

    for name in net.layers:
        torch.testing.assert_close(
            small.diagonal[name].weight, default.diagonal[name].weight, rtol=1e-12, atol=0
        )
        torch.testing.assert_close(
            small.diagonal[name].bias, default.diagonal[name].bias, rtol=1e-12, atol=0
        )


def test_chunk_bytes_must_be_positive():
    net = make("mlp")
    factors, _ = exact("categorical")

    with pytest.raises(ValueError, match="chunk_bytes"):
        hk.compute(net.model, None, net.x, factors, layers=["0"], diagonal=True, chunk_bytes=0)


def test_params_override_live():
    net = make("mlp")
    factors, _ = exact("categorical")
    torch.manual_seed(2)
    params = {k: v + 0.3 * torch.randn_like(v) for k, v in net.model.named_parameters()}
    before = {k: v.clone() for k, v in net.model.named_parameters()}

    result = hk.compute(net.model, params, net.x, factors, layers=net.layers, diagonal=True)

    h = nll_hessian("categorical", outputs(net, params))
    assert_matches(result, dense_ggn(net.model, params, net.x, h), net.layers)

    live = hk.compute(net.model, None, net.x, factors, layers=net.layers, diagonal=True)
    assert not torch.allclose(live.diagonal["0"].weight, result.diagonal["0"].weight)

    # The module itself is untouched.
    for k, v in net.model.named_parameters():
        assert torch.equal(v, before[k])
        assert v.requires_grad


def test_params_override_partial():
    net = make("mlp")
    factors, _ = exact("categorical")
    params = {"2.weight": torch.zeros(4, 5, dtype=DT) + 0.1}

    result = hk.compute(net.model, params, net.x, factors, layers=net.layers, diagonal=True)

    h = nll_hessian("categorical", outputs(net, params))
    assert_matches(result, dense_ggn(net.model, params, net.x, h), net.layers)


def test_params_unknown_name_refused():
    net = make("mlp")
    factors, _ = exact("categorical")

    with pytest.raises(ValueError, match="nope.weight"):
        hk.compute(
            net.model,
            {"nope.weight": torch.zeros(1)},
            net.x,
            factors,
            layers=["0"],
            diagonal=True,
        )


def test_frozen_parameters():
    net = make("mlp")
    factors, _ = exact("categorical")
    unfrozen = hk.compute(net.model, None, net.x, factors, layers=net.layers, diagonal=True)

    net.model.requires_grad_(False)
    frozen = hk.compute(net.model, None, net.x, factors, layers=net.layers, diagonal=True)

    for name in net.layers:
        torch.testing.assert_close(frozen.diagonal[name].weight, unfrozen.diagonal[name].weight)
        torch.testing.assert_close(frozen.diagonal[name].bias, unfrozen.diagonal[name].bias)

    assert not any(p.requires_grad for p in net.model.parameters())


def test_under_no_grad():
    net = make("mlp")
    factors, _ = exact("categorical")

    with torch.no_grad():
        result = hk.compute(net.model, None, net.x, factors, layers=net.layers, diagonal=True)

    h = nll_hessian("categorical", outputs(net))
    assert_matches(result, dense_ggn(net.model, None, net.x, h), net.layers)


def test_float64_accumulation_of_float32_model():
    net = make("cnn", n=6, dtype=torch.float32)
    factors, _ = exact("categorical")

    result = hk.compute(
        net.model, None, net.x, factors, layers=net.layers, diagonal=True, dtype=torch.float64
    )

    model64 = make("cnn", n=6, dtype=torch.float64).model
    model64.load_state_dict({k: v.double() for k, v in net.model.state_dict().items()})
    x64 = net.x.double()
    with torch.no_grad():
        h = nll_hessian("categorical", model64(x64))
    dense = dense_ggn(model64, None, x64, h)

    for name in net.layers:
        got = result.diagonal[name]
        assert got.weight.dtype == got.bias.dtype == got.total_weight.dtype == torch.float64

        for part in ("weight", "bias"):
            ref = dense[f"{name}.{part}"]
            rel = (getattr(got, part) - ref).norm() / ref.norm()
            assert rel < 1e-6, (name, part, rel.item())

    default = hk.compute(net.model, None, net.x, factors, layers=net.layers, diagonal=True)
    assert default.diagonal["0"].weight.dtype == torch.float32


def test_result_add_is_monoid():
    net = make("cnn", n=6)
    factors, _ = exact("categorical")

    def run(x):
        return hk.compute(net.model, None, x, factors, layers=net.layers, diagonal=True)

    r1, r2, both = run(net.x[:2]), run(net.x[2:]), run(net.x)

    for r in (hk.Result() + r1, r1 + hk.Result()):
        assert set(r.diagonal) == set(r1.diagonal)

        for name in net.layers:
            assert torch.equal(r.diagonal[name].weight, r1.diagonal[name].weight)
            assert torch.equal(r.diagonal[name].bias, r1.diagonal[name].bias)
            assert torch.equal(r.diagonal[name].total_weight, r1.diagonal[name].total_weight)

    total = r1 + r2

    for name in net.layers:
        torch.testing.assert_close(total.diagonal[name].weight, both.diagonal[name].weight)
        torch.testing.assert_close(total.diagonal[name].bias, both.diagonal[name].bias)
        assert total.diagonal[name].total_weight.item() == 6

    # Keys in either side are kept.
    only0 = hk.compute(net.model, None, net.x[:2], factors, layers=["0"], diagonal=True)
    only4 = hk.compute(net.model, None, net.x[:2], factors, layers=["4"], diagonal=True)
    assert set((only0 + only4).diagonal) == {"0", "4"}


def test_result_add_refuses_mismatch():
    w = torch.ones(2, 3)
    a = hk.Result(diagonal={"l": hk.LayerDiagonal(w, torch.ones(2), torch.tensor(1.0))})

    for other in (
        hk.LayerDiagonal(torch.ones(3, 2), torch.ones(2), torch.tensor(1.0)),
        hk.LayerDiagonal(w.double(), torch.ones(2), torch.tensor(1.0)),
        hk.LayerDiagonal(w, None, torch.tensor(1.0)),
    ):
        with pytest.raises(hk.FactorError, match="l"):
            a + hk.Result(diagonal={"l": other})

    k = hk.Result(kron={"l": hk.LayerKron(torch.eye(2), torch.eye(3), torch.tensor(1.0))})
    k2 = k + k
    torch.testing.assert_close(k2.kron["l"].a, 2 * torch.eye(2))

    with pytest.raises(hk.FactorError, match="l"):
        k + hk.Result(kron={"l": hk.LayerKron(torch.eye(3), torch.eye(3), torch.tensor(1.0))})


def test_empty_batch_refused():
    net = make("mlp")
    factors, _ = exact("categorical")

    with pytest.raises(hk.FactorError, match="empty"):
        hk.compute(net.model, None, net.x[:0], factors, layers=net.layers, diagonal=True)


def test_factor_shape_checked():
    net = make("mlp")

    with pytest.raises(hk.FactorError, match="shape"):
        hk.compute(
            net.model,
            None,
            net.x,
            lambda f: hk.OutputFactors(torch.ones(2, f.shape[0], 4, dtype=DT)),
            layers=["0"],
            diagonal=True,
        )


def test_layer_without_bias():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(6, 4, bias=False), nn.Tanh(), nn.Linear(4, 3)).to(DT)
    x = torch.randn(5, 6, dtype=DT)

    result = hk.compute(
        model, None, x, lambda f: hk.categorical(f, kind="exact"), layers=["0"], diagonal=True
    )

    assert result.diagonal["0"].bias is None

    with torch.no_grad():
        h = nll_hessian("categorical", model(x))
    dense = dense_ggn(model, None, x, h)
    torch.testing.assert_close(result.diagonal["0"].weight, dense["0.weight"], rtol=1e-10, atol=0)


@pytest.mark.parametrize(
    "kw",
    [
        dict(kfac="expand"),
        dict(weights=torch.ones(5)),
        dict(masks={"0": torch.ones(5, 1)}),
        dict(output_mask=torch.ones(5, 3)),
        dict(create_graph=True),
    ],
    ids=["kfac", "weights", "masks", "output_mask", "create_graph"],
)
def test_not_yet_implemented(kw):
    net = make("mlp")
    factors, _ = exact("categorical")

    with pytest.raises(NotImplementedError):
        hk.compute(net.model, None, net.x, factors, layers=["0"], diagonal=True, **kw)


def test_nothing_requested():
    net = make("mlp")
    factors, _ = exact("categorical")

    with pytest.raises(ValueError, match="diagonal"):
        hk.compute(net.model, None, net.x, factors, layers=["0"])


def test_buffers_never_updated():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(6, 5), nn.BatchNorm1d(5), nn.ReLU(), nn.Linear(5, 3))
    model = model.to(DT).train()
    x = torch.randn(8, 6, dtype=DT)
    before = {k: v.clone() for k, v in model.named_buffers()}

    def check_buffers():
        for k, v in model.named_buffers():
            assert torch.equal(v, before[k]), k

    hk.compute(
        model, None, x, lambda f: hk.categorical(f, kind="exact"), layers=["0"], diagonal=True
    )
    check_buffers()
    assert model.get_buffer("1.num_batches_tracked").item() == 0

    result = hk.compute(
        model, None, x, lambda f: hk.categorical(f, kind="exact"), layers=["3"], diagonal=True
    )
    check_buffers()
    assert model.training

    # Reference in the same (train) mode on a copy: the Jacobian of the whole batch's output
    # in the last layer's parameters.
    copy = deepcopy(model)
    bn = copy[1]
    # Batch statistics without the running buffers: the same train-mode output, and nothing
    # for `jacrev` to update in place.
    bn.track_running_stats = False
    bn.running_mean = bn.running_var = bn.num_batches_tracked = None
    theta = {k: v.detach() for k, v in copy.named_parameters()}

    def out(p):
        return torch.func.functional_call(copy, {**theta, **p}, (x,))

    with torch.no_grad():
        h = nll_hessian("categorical", out({}))

    last = {k: theta[k] for k in ("3.weight", "3.bias")}
    jac = torch.func.jacrev(out)(last)

    for k, part in (("3.weight", "weight"), ("3.bias", "bias")):
        j = jac[k].reshape(8, 3, -1)  # [N, K, P]
        ref = torch.einsum("nkp,nkl,nlp->p", j, h, j).reshape(theta[k].shape)
        torch.testing.assert_close(getattr(result.diagonal["3"], part), ref, rtol=1e-10, atol=1e-14)
