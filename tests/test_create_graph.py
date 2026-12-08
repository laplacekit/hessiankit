"""`create_graph=True`: results differentiable in the parameters; by default, no graph."""

import pytest
import torch
from nets import make
from reference import dense_ggn, nll_hessian

import hessiankit as hk

DT = torch.float64
SIGMA = 0.7


def gaussian(f: torch.Tensor) -> hk.OutputFactors:
    """Exact Gaussian factors: constant in `f`, so the GGN depends on the params through J."""

    return hk.gaussian(f, kind="exact", sigma=SIGMA)


FACTORS = {
    "gaussian": (gaussian, {"sigma": SIGMA}),
    "categorical": (lambda f: hk.categorical(f, kind="exact"), {}),
    "bernoulli": (lambda f: hk.bernoulli(f, kind="exact"), {}),
}
"""Exact factors by likelihood, and `nll_hessian`'s keywords. Categorical and Bernoulli
factors depend on `f`, so their GGN depends on the params through `H_n(f)` as well."""


def leaf_params(net) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone().requires_grad_(True) for k, v in net.model.named_parameters()}


def tensors(result: hk.Result) -> list[torch.Tensor]:
    out = []

    for d in result.diagonal.values():
        out += [d.weight, d.total_weight] + ([d.bias] if d.bias is not None else [])

    for k in result.kron.values():
        out += [k.a, k.g, k.total_weight]

    return out


@pytest.mark.parametrize(
    "name,lik",
    [
        ("mlp", "gaussian"),
        ("cnn", "gaussian"),
        ("seq", "gaussian"),
        ("mlp", "categorical"),
        ("seq", "categorical"),
        ("cnn", "categorical"),
        ("mlp", "bernoulli"),
    ],
)
def test_diagonal_gradient_matches_reference(name, lik):
    net = make(name)
    params = leaf_params(net)
    names = list(params)
    factors, kw = FACTORS[lik]

    result = hk.compute(
        net.model, params, net.x, factors, layers=net.layers, diagonal=True, create_graph=True
    )
    total = sum(d.weight.sum() + d.bias.sum() for d in result.diagonal.values())
    got = torch.autograd.grad(total, [params[n] for n in names], allow_unused=True)

    # The reference keeps H_n(f) differentiable: f and the Hessians carry the graph.
    f = torch.func.functional_call(net.model, params, (net.x,))
    h = nll_hessian(lik, f, keep_graph=True, **kw)
    dense = dense_ggn(net.model, params, net.x, h, keep_graph=True)
    ref_total = sum(dense[f"{layer}.{p}"].sum() for layer in net.layers for p in ("weight", "bias"))
    want = torch.autograd.grad(ref_total, [params[n] for n in names], allow_unused=True)

    for n, g, w in zip(names, got, want, strict=True):
        g = torch.zeros_like(params[n]) if g is None else g
        w = torch.zeros_like(params[n]) if w is None else w
        torch.testing.assert_close(g, w, rtol=1e-8, atol=1e-12, msg=n)


@pytest.mark.parametrize(
    "name,kfac,lik",
    [
        ("seq", "expand", "gaussian"),
        ("seq", "reduce", "gaussian"),
        ("mlp", "expand", "gaussian"),
        ("seq", "expand", "categorical"),
        ("seq", "reduce", "categorical"),
        ("mlp", "expand", "categorical"),
    ],
)
def test_kfac_gradient_matches_finite_differences(name, kfac, lik):
    net = make(name)
    params = leaf_params(net)
    factors, _ = FACTORS[lik]

    def total(p: dict[str, torch.Tensor], create_graph: bool) -> torch.Tensor:
        result = hk.compute(
            net.model, p, net.x, factors, layers=net.layers, kfac=kfac, create_graph=create_graph
        )

        return sum(k.a.sum() + k.g.sum() for k in result.kron.values())

    grads = torch.autograd.grad(total(params, True), list(params.values()), allow_unused=True)
    eps = 1e-6

    for (n, p), g in zip(params.items(), grads, strict=True):
        fd = torch.zeros_like(p)

        for i in range(p.numel()):
            step = torch.zeros_like(p).reshape(-1)
            step[i] = eps
            step = step.reshape(p.shape)
            up = {**params, n: p.detach() + step}
            down = {**params, n: p.detach() - step}
            fd.reshape(-1)[i] = (total(up, False) - total(down, False)) / (2 * eps)

        g = torch.zeros_like(p) if g is None else g
        torch.testing.assert_close(g, fd, rtol=1e-6, atol=1e-7, msg=n)


@pytest.mark.parametrize("given", ["params", "module"])
def test_default_results_have_no_graph(given):
    net = make("seq")
    params = leaf_params(net) if given == "params" else None

    result = hk.compute(
        net.model, params, net.x, gaussian, layers=net.layers, diagonal=True, kfac="expand"
    )

    for t in tensors(result):
        assert not t.requires_grad
        assert t.grad_fn is None


def test_module_parameters_get_gradients():
    """With `params=None`, the module's own parameters are the ones differentiated."""

    net = make("mlp")

    result = hk.compute(
        net.model, None, net.x, gaussian, layers=["2"], diagonal=True, create_graph=True
    )
    result.diagonal["2"].weight.sum().backward()

    assert net.model[0].weight.grad is not None
    assert net.model[0].weight.grad.abs().sum() > 0
    assert net.model[4].weight.grad is not None


def test_create_graph_under_no_grad():
    net = make("mlp")
    params = leaf_params(net)

    with torch.no_grad():
        result = hk.compute(
            net.model, params, net.x, gaussian, layers=["0"], kfac="reduce", create_graph=True
        )

    assert result.kron["0"].g.requires_grad


def test_weights_and_masks_stay_detached():
    net = make("seq")
    params = leaf_params(net)
    n, t = net.x.shape[:2]
    weights = torch.rand(n, dtype=DT, requires_grad=True)
    mask = torch.ones(n, t, dtype=DT, requires_grad=True)

    result = hk.compute(
        net.model,
        params,
        net.x,
        gaussian,
        layers=net.layers,
        diagonal=True,
        kfac="expand",
        weights=weights,
        masks={"fc1": mask},
        create_graph=True,
    )
    total = result.diagonal["fc1"].weight.sum() + result.kron["fc2"].g.sum()
    got = torch.autograd.grad(total, [weights, mask, params["fc1.weight"]], allow_unused=True)

    assert got[0] is None
    assert got[1] is None
    assert got[2] is not None
    assert not result.diagonal["fc1"].total_weight.requires_grad


def test_create_graph_matches_default_values():
    net = make("cnn")
    params = leaf_params(net)

    kw = {"layers": net.layers, "diagonal": True, "kfac": "reduce"}
    plain = hk.compute(net.model, params, net.x, gaussian, **kw)
    graph = hk.compute(net.model, params, net.x, gaussian, create_graph=True, **kw)

    for a, b in zip(tensors(plain), tensors(graph), strict=True):
        torch.testing.assert_close(a, b.detach(), rtol=1e-12, atol=0)


def test_diagonal_gradient_in_sigma():
    """A `sigma` that requires grad reaches the result: the diagonal scales as 1 / sigma^2."""

    net = make("mlp")
    sigma = torch.tensor(SIGMA, dtype=DT, requires_grad=True)

    def factors(f: torch.Tensor) -> hk.OutputFactors:
        return hk.gaussian(f, kind="exact", sigma=sigma)

    result = hk.compute(
        net.model, None, net.x, factors, layers=["0"], diagonal=True, create_graph=True
    )
    total = result.diagonal["0"].weight.sum()
    (got,) = torch.autograd.grad(total, sigma)

    torch.testing.assert_close(got, -2 * total.detach() / SIGMA, rtol=1e-12, atol=0)


def test_factors_get_detached_outputs_by_default():
    net = make("mlp")
    seen = []

    def factors(f: torch.Tensor) -> hk.OutputFactors:
        seen.append(f.requires_grad)

        return hk.categorical(f, kind="exact")

    hk.compute(net.model, None, net.x, factors, layers=["0"], diagonal=True)
    hk.compute(net.model, None, net.x, factors, layers=["0"], diagonal=True, create_graph=True)

    assert seen == [False, True]


def test_gradient_through_parameters_outside_params():
    """Frozen requested layer, and the parameters before it closed over in `call`: the
    diagonal is differentiable in them, through the layer's input and output gradients."""

    net = make("mlp")
    upstream = {k: v for k, v in leaf_params(net).items() if not k.startswith("4.")}
    frozen = {k: v.detach() for k, v in net.model.named_parameters() if k.startswith("4.")}

    def call(p, x):
        return torch.func.functional_call(net.model, {**p, **upstream}, (x,))

    factors, kw = FACTORS["categorical"]
    result = hk.compute(
        net.model, frozen, net.x, factors, layers=["4"], call=call, diagonal=True, create_graph=True
    )
    got = torch.autograd.grad(result.diagonal["4"].weight.sum(), list(upstream.values()))

    f = torch.func.functional_call(net.model, {**frozen, **upstream}, (net.x,))
    h = nll_hessian("categorical", f, keep_graph=True, **kw)
    dense = dense_ggn(net.model, upstream, net.x, h, keep_graph=True)
    want = torch.autograd.grad(dense["4.weight"].sum(), list(upstream.values()))

    for n, g, w in zip(upstream, got, want, strict=True):
        assert g.abs().sum() > 0, n
        torch.testing.assert_close(g, w, rtol=1e-8, atol=1e-12, msg=n)
