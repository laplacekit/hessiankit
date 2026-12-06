"""KFAC on grouped convolutions: one pair of factors per group, or Curvlinops' average."""

import pytest
import torch
from nets import make
from torch import nn

import hessiankit as hk
from hessiankit.testing import check_reduction

DT = torch.float64


def grouped_head(groups: int) -> nn.Module:
    """A grouped Conv2d whose output has one position on a 3x3 input, then a linear head."""

    torch.manual_seed(0)

    return nn.Sequential(
        nn.Conv2d(4, 4, 3, groups=groups),
        nn.Flatten(),
        nn.Linear(4, 3),
    ).to(DT)


def dense_rows(model: nn.Module, name: str, x, hessian) -> torch.Tensor:
    """`sum_n J_n^T H_n J_n` in the layer's `[W, b]`, flattened row by row (one row per
    output channel: its weights, then its bias), from `torch.func.jacrev` per example."""

    layer = model.get_submodule(name)
    w, b = layer.weight.detach(), layer.bias.detach()
    theta = {k: v.detach() for k, v in model.named_parameters()}
    total = 0

    for i in range(x.shape[0]):

        def out(w, b, i=i):
            params = {**theta, f"{name}.weight": w, f"{name}.bias": b}

            return torch.func.functional_call(model, params, (x[i : i + 1],))[0].reshape(-1)

        jw, jb = torch.func.jacrev(out, argnums=(0, 1))(w, b)
        j = torch.cat([jw.flatten(2), jb.unsqueeze(-1)], -1).flatten(1)  # [K, P]
        total = total + j.T @ hessian[i] @ j

    return total


def group_blocks(dense: torch.Tensor, groups: int) -> list[torch.Tensor]:
    size = dense.shape[0] // groups

    return [dense[g * size : (g + 1) * size, g * size : (g + 1) * size] for g in range(groups)]


@pytest.mark.parametrize("groups", [2, 4])  # 4: depthwise
def test_separate_equals_dense_block_of_each_group_where_kfac_is_exact(groups):
    # One example, one position, a rank-one output Hessian: KFAC is exact per group.
    model = grouped_head(groups)
    x = torch.randn(1, 4, 3, 3, dtype=DT)
    y = torch.tensor([2])

    def factors(f):
        return hk.categorical(f, kind="empirical", targets=y)

    v = factors(model(x).detach()).vectors[0]  # [1, 3]
    hessian = torch.einsum("ni,nj->nij", v, v)
    dense = dense_rows(model, "0", x, hessian)

    for result in (
        hk.compute(model, None, x, factors, layers=["0"], kfac="expand"),
        hk.compute(model, None, x, factors, layers=["0"], reductions={"kron": hk.KFAC()}),
    ):
        k = result.kron["0"]

        assert k.a.shape == (groups, 4 // groups * 9 + 1, 4 // groups * 9 + 1)
        assert k.g.shape == (groups, 4 // groups, 4 // groups)

        for gi, block in enumerate(group_blocks(dense, groups)):
            torch.testing.assert_close(torch.kron(k.g[gi], k.a[gi]), block, rtol=1e-10, atol=1e-14)

    # Curvlinops' average is not exact here.
    avg = hk.compute(model, None, x, factors, layers=["0"], kfac="expand", conv_groups="average")
    approx = torch.kron(avg.kron["0"].g, avg.kron["0"].a)
    err = (approx - torch.block_diag(*group_blocks(dense, groups))).norm() / dense.norm()

    assert err > 0.1


def test_one_group_is_unchanged():
    net = make("cnn")

    def factors(f):
        return hk.categorical(f, kind="exact")

    for kfac in ("expand", "reduce"):
        sep = hk.compute(net.model, None, net.x, factors, layers=net.layers, kfac=kfac)
        avg = hk.compute(
            net.model, None, net.x, factors, layers=net.layers, kfac=kfac, conv_groups="average"
        )

        for name in net.layers:
            assert sep.kron[name].a.ndim == sep.kron[name].g.ndim == 2
            assert torch.equal(sep.kron[name].a, avg.kron[name].a)
            assert torch.equal(sep.kron[name].g, avg.kron[name].g)


@pytest.mark.parametrize("form", ["expand", "reduce"])
def test_separate_is_per_group_kfac_of_the_captured_inputs(form):
    # Several examples and positions, masks and weights: each group's factors are KFAC of
    # that group's inputs and output gradients, rebuilt by hand.
    net = make("grouped_cnn", n=4)
    model, x = net.model, net.x
    w = torch.tensor([1.0, 2.0, 0.5, 3.0], dtype=DT)

    def factors(f):
        return hk.categorical(f, kind="exact")

    got = hk.compute(model, None, x, factors, layers=["2"], kfac=form, weights=w).kron["2"]
    seen = {}

    class Grab:
        requires = hk.Requirements()

        def init(self, layer):
            return []

        def update(self, s, c):
            seen.setdefault("x", c.x)
            return [*s, c.d]

        def merge(self, a, b):
            return a + b

    ds = hk.compute(model, None, x, factors, layers=["2"], reductions={"grab": Grab()}).extra[
        "grab"
    ]["2"]
    xs = seen["x"]  # [N, T, G, D_in + 1]
    n, t, groups, _ = xs.shape

    for gi in range(groups):
        xg = xs[:, :, gi]

        if form == "expand":
            a = torch.einsum("n,nti,ntj->ij", w / t, xg, xg)
        else:
            a = torch.einsum("n,ni,nj->ij", w, xg.mean(1), xg.mean(1))

        g = 0

        for d in ds:
            dg = d.unflatten(-1, (groups, -1))[:, :, gi]

            if form == "expand":
                g = g + torch.einsum("n,nto,ntp->op", w, dg, dg)
            else:
                g = g + torch.einsum("n,no,np->op", w, dg.sum(1), dg.sum(1))

        torch.testing.assert_close(got.a[gi], a, rtol=1e-12, atol=1e-14)
        torch.testing.assert_close(got.g[gi], g, rtol=1e-12, atol=1e-14)


def test_separate_keeps_the_reduction_laws():
    torch.manual_seed(1)
    model = make("grouped_cnn", n=6).model.eval()
    batch = (torch.randn(6, 2, 6, 6), torch.randint(0, 3, (6,)))

    for kind in ("separate", "average"):
        check_reduction(hk.KFAC(conv_groups=kind), model, batch, hk.Categorical())


def test_results_add_and_refuse_mixed_conventions():
    net = make("grouped_cnn", n=6)

    def factors(f):
        return hk.categorical(f, kind="exact")

    def run(x, conv_groups="separate"):
        return hk.compute(
            net.model, None, x, factors, layers=net.layers, kfac="expand", conv_groups=conv_groups
        )

    whole = run(net.x)
    halves = run(net.x[:3]) + run(net.x[3:])

    for name in net.layers:
        torch.testing.assert_close(halves.kron[name].a, whole.kron[name].a, rtol=1e-12, atol=0)
        torch.testing.assert_close(halves.kron[name].g, whole.kron[name].g, rtol=1e-12, atol=0)

    with pytest.raises(hk.FactorError, match="0: a of shape"):
        run(net.x) + run(net.x, "average")


def test_front_door_and_plan_use_separate_factors():
    torch.manual_seed(0)
    model = make("grouped_cnn", n=8).model.eval()
    batch = (torch.randn(8, 2, 6, 6, dtype=DT), torch.randint(0, 3, (8,)))

    result = hk.kfac(model, [batch], hk.Categorical())
    plan = hk.plan(model, batch, hk.Categorical())

    for name, k in result.kron.items():
        info = plan.layers[name]
        shape_a = (info.a, info.a) if info.groups == 1 else (info.groups, info.a, info.a)
        shape_g = (info.g, info.g) if info.groups == 1 else (info.groups, info.g, info.g)

        assert (k.a.shape, k.g.shape) == (shape_a, shape_g)

    assert (plan.layers["0"].groups, plan.layers["0"].a, plan.layers["0"].g) == (2, 10, 2)
    assert plan.layers["4"].groups == 1

    nbytes = sum(k.a.numel() + k.g.numel() for k in result.kron.values()) * 8
    assert plan.memory == nbytes
    assert "10 x2" in str(plan)

    est = hk.estimate(model, [batch], hk.Categorical(), {"kron": hk.KFAC()})
    assert est.kron["0"].a.shape == (2, 10, 10)


def test_conv_groups_is_validated():
    with pytest.raises(ValueError, match="conv_groups"):
        hk.KFAC(conv_groups="per-group")

    net = make("grouped_cnn")

    with pytest.raises(ValueError, match="conv_groups"):
        hk.compute(
            net.model,
            None,
            net.x,
            lambda f: hk.categorical(f, kind="exact"),
            layers=net.layers,
            kfac="expand",
            conv_groups="mean",
        )


def test_report_trace_ratio_against_the_dense_block():
    # Not exact: several examples, positions and classes. Reported, not asserted.
    torch.manual_seed(0)
    net = make("grouped_cnn", n=8)
    model, x = net.model, net.x

    def factors(f):
        return hk.categorical(f, kind="exact")

    fac = factors(model(x).detach())
    hessian = torch.einsum("eni,enj->nij", fac.vectors, fac.vectors)

    for form in ("expand", "reduce"):
        sep = hk.compute(model, None, x, factors, layers=["0", "2"], kfac=form)
        avg = hk.compute(
            model, None, x, factors, layers=["0", "2"], kfac=form, conv_groups="average"
        )

        for name in ("0", "2"):
            dense = dense_rows(model, name, x, hessian)
            s, a = sep.kron[name], avg.kron[name]
            w = s.total_weight
            approx_s = (
                torch.block_diag(*[torch.kron(g, aa) for g, aa in zip(s.g, s.a, strict=True)]) / w
            )
            approx_a = torch.kron(a.g, a.a) / w

            def rel(m, dense=dense):
                return ((m - dense).norm() / dense.norm()).item()

            tr = dense.trace().item()
            print(
                f"layer {name} {form}: trace ratio separate {approx_s.trace().item() / tr:.3f}, "
                f"average {approx_a.trace().item() / tr:.3f}; rel. error separate "
                f"{rel(approx_s):.3f}, average {rel(approx_a):.3f}"
            )
