"""Reductions as a public protocol: the built-ins, a reduction of one's own, `hk.estimate`."""

from dataclasses import dataclass, field

import pytest
import torch
import use_cases
from nets import make
from torch import nn

import hessiankit as hk

DT = torch.float64


@dataclass(frozen=True)
class DenseBlock:
    """The dense GGN block of each layer: the outer products of per-example gradients."""

    requires = hk.Requirements()

    def init(self, layer):
        p = layer.num_parameters

        return torch.zeros(p, p, dtype=layer.dtype, device=layer.device)

    def update(self, state, c):
        d = c.d.unflatten(-1, (c.layer.groups, -1))
        g = torch.einsum("ntgo,ntgi->ngoi", d, c.x).flatten(1, 2)  # [N, D_out, D_in + 1]

        if c.layer.has_bias:
            g = torch.cat([g[..., :-1].flatten(1), g[..., -1]], 1)
        else:
            g = g.flatten(1)

        return state + torch.einsum("n,ni,nj->ij", c.weight * c.sign, g, g)

    def merge(self, a, b):
        return a + b


@dataclass(frozen=True)
class Recording:
    """Counts its updates and keeps every capture it sees."""

    seen: list = field(default_factory=list)
    requires = hk.Requirements()

    def init(self, layer):
        return 0

    def update(self, state, c):
        self.seen.append(c)

        return state + 1

    def merge(self, a, b):
        return a + b


def exact(f):
    if f.ndim == 2:
        return hk.categorical(f, kind="exact")

    return hk.gaussian(f, kind="exact")


def same(a, b):
    """Two results equal bit for bit, field by field."""

    assert list(a.diagonal) == list(b.diagonal)
    assert list(a.kron) == list(b.kron)

    for name, x in a.diagonal.items():
        y = b.diagonal[name]

        assert torch.equal(x.weight, y.weight), name
        assert (x.bias is None) == (y.bias is None), name
        assert x.bias is None or torch.equal(x.bias, y.bias), name
        assert torch.equal(x.total_weight, y.total_weight), name

    for name, x in a.kron.items():
        y = b.kron[name]

        assert torch.equal(x.a, y.a), name
        assert torch.equal(x.g, y.g), name
        assert torch.equal(x.total_weight, y.total_weight), name
        assert (x.form, x.coherence) == (y.form, y.coherence), name


# The built-ins through `reductions=` ---------------------------------------------------


@pytest.mark.parametrize("name", ["mlp", "cnn", "grouped_cnn", "seq"])
@pytest.mark.parametrize("form", ["expand", "reduce"])
@pytest.mark.parametrize("a", ["all", "support"])
def test_builtins_equal_the_shorthands_bit_for_bit(name, form, a):
    net = make(name)
    n = net.x.shape[0]
    w = torch.rand(n, dtype=DT)
    masks = {}

    if name == "seq":
        masks = {"fc1": torch.tensor([[1, 1, 0], [1, 0, 0], [0, 0, 0], [1, 1, 1], [1, 0, 1]])}

    kw = {"layers": net.layers, "weights": w, "masks": masks}
    short = hk.compute(
        net.model,
        None,
        net.x,
        exact,
        diagonal=True,
        kfac=form,
        a_positions=a,
        chunk_bytes=64,
        **kw,
    )
    long = hk.compute(
        net.model,
        None,
        net.x,
        exact,
        reductions={
            "diagonal": hk.Diagonal(chunk_bytes=64),
            "kron": hk.KFAC(form, a_positions=a),
        },
        **kw,
    )

    same(short, long)
    assert short.extra == {} and long.extra == {}


def test_builtins_under_other_names_land_in_extra():
    net = make("cnn")
    named = hk.compute(
        net.model,
        None,
        net.x,
        exact,
        layers=net.layers,
        reductions={"d": hk.Diagonal(), "k": hk.KFAC("reduce")},
    )
    short = hk.compute(
        net.model, None, net.x, exact, layers=net.layers, diagonal=True, kfac="reduce"
    )

    same(hk.Result(named.extra["d"], named.extra["k"]), short)
    assert (named.diagonal, named.kron) == ({}, {})


def test_kfac_takes_a_form_per_layer():
    net = make("seq")
    forms = {"fc1": "reduce", "fc2": "expand"}
    mixed = hk.compute(
        net.model, None, net.x, exact, layers=net.layers, reductions={"kron": hk.KFAC(forms)}
    )

    for layer, form in forms.items():
        alone = hk.compute(net.model, None, net.x, exact, layers=[layer], kfac=form)

        same(hk.Result(kron={layer: mixed.kron[layer]}), alone)

    with pytest.raises(ValueError, match=r"KFAC.*no form for layer 'fc2'"):
        hk.compute(
            net.model,
            None,
            net.x,
            exact,
            layers=net.layers,
            reductions={"kron": hk.KFAC({"fc1": "reduce"})},
        )


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"reductions": {"diagonal": hk.KFAC()}}, ValueError, r"reductions\['diagonal'\]"),
        ({"reductions": {"kron": hk.Diagonal()}}, ValueError, r"reductions\['kron'\]"),
        (
            {"reductions": {"diagonal": hk.Diagonal()}, "diagonal": True},
            ValueError,
            "diagonal=True",
        ),
        ({"reductions": {"kron": hk.KFAC()}, "kfac": "expand"}, ValueError, "kfac="),
        ({"reductions": {"mine": object()}}, TypeError, r"reductions\['mine'\].*init"),
        ({"reductions": {}}, ValueError, "nothing to compute"),
    ],
)
def test_reductions_are_checked(kwargs, error, match):
    net = make("mlp")

    with pytest.raises(error, match=match):
        hk.compute(net.model, None, net.x, exact, layers=net.layers, **kwargs)


def test_options_of_the_builtins_are_checked():
    with pytest.raises(ValueError, match="chunk_bytes must be at least 1"):
        hk.Diagonal(chunk_bytes=0)

    with pytest.raises(ValueError, match="form"):
        hk.KFAC("both")  # ty: ignore[invalid-argument-type]

    with pytest.raises(ValueError, match="a_positions"):
        hk.KFAC(a_positions="some")  # ty: ignore[invalid-argument-type]


def test_builtins_are_reductions():
    for r in (hk.Diagonal(), hk.KFAC(), DenseBlock()):
        assert isinstance(r, hk.Reduction)

    assert hk.KFAC().requires.signs_allowed is False
    assert hk.Diagonal().requires.signs_allowed is True


# The capture ---------------------------------------------------------------------------


def test_capture_holds_what_its_docstring_says():
    net = make("seq")  # fc1, fc2 on [N, 3, 4]: T = 3, with biases
    n, t = net.x.shape[:2]
    w = torch.tensor([1.0, 2.0, 0.5, 3.0, 1.0], dtype=DT)
    m = torch.tensor([[1, 1, 0], [1, 0, 0], [0, 0, 0], [1, 1, 1], [1, 0, 1]], dtype=torch.bool)
    rec = Recording()
    result = hk.compute(
        net.model,
        None,
        net.x,
        exact,
        layers=net.layers,
        weights=w,
        masks={"fc1": m},
        reductions={"rec": rec},
    )
    e = 3 * t  # exact Gaussian factors of [N, 3, 3]: one per output entry

    assert result.extra["rec"] == {"fc1": e, "fc2": e}
    assert result.reductions["rec"] is rec
    assert [c.layer.name for c in rec.seen[:2]] == ["fc1", "fc2"]

    for i, c in enumerate(rec.seen):
        assert (c.factor, c.num_factors, c.last) == (i // 2, e, i // 2 == e - 1)
        assert c.layer.module is net.model.get_submodule(c.layer.name)
        assert (c.layer.groups, c.layer.has_bias, c.layer.dtype) == (1, True, DT)
        assert c.x.shape == (n, t, 1, c.layer.d_in + 1)
        assert c.d.shape == (n, t, c.layer.d_out)
        assert torch.equal(c.sign, torch.ones(n, dtype=DT))

        if c.layer.name == "fc1":
            # Deleted positions: zero in x (bias column too) and in d, out of the count.
            keep = m.to(DT)

            assert torch.equal(c.x[..., -1], keep[:, :, None])
            assert not c.x[~m].any() and not c.d[~m].any()
            assert torch.equal(c.count_mask, keep)
            assert torch.equal(c.positions, keep.sum(1))
            assert torch.equal(c.weight, torch.where(keep.sum(1) > 0, w, 0.0))
        else:
            assert torch.equal(c.x[..., -1], torch.ones(n, t, 1, dtype=DT))
            assert torch.equal(c.count_mask, torch.ones(n, t, dtype=DT))
            assert torch.equal(c.weight, w)

        # The support so far: positions where d was nonzero for this factor or an earlier.
        assert c.support.dtype == torch.bool and c.support.shape == (n, t)

    for name in net.layers:
        caps = [c for c in rec.seen if c.layer.name == name]
        reached = torch.zeros(n, t, dtype=torch.bool)

        for c in caps:
            reached = reached | (c.d != 0).any(-1)

            assert torch.equal(c.support, reached)


def test_layer_counts_the_parameters():
    net = make("grouped_cnn")
    rec = Recording()
    hk.compute(net.model, None, net.x, exact, layers=net.layers, reductions={"rec": rec})
    layers = {c.layer.name: c.layer for c in rec.seen}

    for name, layer in layers.items():
        module = net.model.get_submodule(name)

        assert layer.weight_shape == tuple(module.weight.shape)
        assert layer.num_parameters == sum(p.numel() for p in module.parameters())
        assert layer.d_out * layer.d_in == module.weight.numel()

    assert layers["2"].groups == 2


def test_a_reduction_that_refuses_signs_raises_before_any_backward():
    net = make("mlp")
    torch.manual_seed(1)
    a = torch.randn(net.x.shape[0], 3, 3, dtype=DT)
    h = a + a.transpose(1, 2)

    class Boom(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.clone()

        @staticmethod
        def backward(ctx, g):
            raise RuntimeError("backward ran")

    def call(params, x):
        return Boom.apply(torch.func.functional_call(net.model, params, (x,)))

    @dataclass(frozen=True)
    class Positive(DenseBlock):
        requires = hk.Requirements(signs_allowed=False)

    with pytest.raises(hk.FactorError, match=r"reductions\['mine'\] \(Positive\).*signs"):
        hk.compute(
            net.model,
            None,
            net.x,
            lambda f: hk.from_dense(h, (3,)),
            layers=net.layers,
            reductions={"mine": Positive()},
            call=call,
        )

    # A reduction that takes signs gets them.
    result = hk.compute(
        net.model,
        None,
        net.x,
        lambda f: hk.from_dense(h, (3,)),
        layers=net.layers,
        reductions={"mine": DenseBlock()},
    )

    assert set(result.extra["mine"]) == set(net.layers)


# Results that add ------------------------------------------------------------------------


def test_results_with_extra_add_through_merge():
    net = make("cnn", n=6)
    kw = {"layers": net.layers, "reductions": {"block": DenseBlock()}}
    whole = hk.compute(net.model, None, net.x, exact, **kw)
    a = hk.compute(net.model, None, net.x[:2], exact, **kw)
    b = hk.compute(net.model, None, net.x[2:], exact, **kw)
    total = a + b

    for name in net.layers:
        torch.testing.assert_close(total.extra["block"][name], whole.extra["block"][name])

    assert (hk.Result() + a).extra["block"] is not None
    assert list((hk.Result() + a).extra["block"]) == net.layers
    assert set((a + hk.Result()).reductions) == {"block"}


def test_results_refuse_to_merge_different_reductions():
    net = make("mlp")
    a = hk.compute(net.model, None, net.x, exact, layers=["0"], reductions={"r": DenseBlock()})
    b = hk.compute(net.model, None, net.x, exact, layers=["0"], reductions={"r": Recording()})

    with pytest.raises(hk.FactorError, match=r"'r'.*DenseBlock.*Recording"):
        a + b

    bare = hk.Result(extra={"r": {"0": torch.zeros(1)}})

    with pytest.raises(hk.FactorError, match=r"'r'.*no reduction"):
        a + bare


# hk.estimate ------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["mlp", "cnn", "encoder", "lm", "segmentation"])
def test_estimate_with_the_diagonal_equals_hk_diagonal(name):
    case = use_cases.ALL[name]()
    kw = case.kwargs()
    want = hk.diagonal(case.model, case.batches, case.likelihood, **kw)
    got = hk.estimate(
        case.model,
        case.batches,
        case.likelihood,
        {"diagonal": hk.Diagonal(), "block": DenseBlock()},
        **kw,
    )

    same(hk.Result(got.diagonal), hk.Result(want.diagonal))
    assert got.uncovered == want.uncovered

    # The dense block's diagonal is the diagonal, masks and all.
    for layer, block in got.extra["block"].items():
        torch.testing.assert_close(block.diagonal(), got.diagonal[layer].flat())


@pytest.mark.parametrize("name", ["mlp", "lm"])
def test_estimate_equals_compute_with_the_front_doors_choices(name):
    # Layers from the plan, exact factors grouped "full", void labels as an output mask
    # that counts, padding as masks that delete.
    case = use_cases.ALL[name]()
    kw = case.kwargs()
    lik = case.likelihood
    plan = hk.plan(case.model, case.batches[0], lik, method="diagonal", **kw)
    got = hk.estimate(case.model, case.batches, lik, {"block": DenseBlock()}, fisher="exact", **kw)
    want = hk.Result()

    def call(p, x):
        args = (x,) if case.forward is None else (x["ids"], x["mask"])

        return torch.func.functional_call(case.model, p, args)

    for x, y in case.batches:
        f = case.run(x)
        om = lik.output_mask(f, y)
        masks = {}

        if case.position_mask is not None:
            pm = case.position_mask(x)
            om = om & pm[..., None]
            masks = dict.fromkeys(plan.layers, pm)

        want = want + hk.compute(
            case.model,
            None,
            x,
            lambda f, y=y: lik.factors(f, y, fisher="exact", grouping="full"),
            layers=list(plan.layers),
            call=call,
            masks=masks,
            output_mask=om,
            event_axes=lik.event_axes(f),
            reductions={"block": DenseBlock()},
        )

    assert list(got.extra["block"]) == list(plan.layers)

    for layer, block in want.extra["block"].items():
        torch.testing.assert_close(got.extra["block"][layer], block)


def test_estimate_refuses_what_compute_refuses():
    case = use_cases.mlp()

    with pytest.raises(TypeError, match=r"reductions\['mine'\]"):
        hk.estimate(case.model, case.batches, case.likelihood, {"mine": object()})

    with pytest.raises(TypeError, match="mapping"):
        hk.estimate(case.model, case.batches, case.likelihood, DenseBlock())


def test_estimate_takes_the_grouping_a_reduction_asks_for():
    @dataclass(frozen=True)
    class Columns(Recording):
        requires = hk.Requirements(grouping="columns")

    case = use_cases.lm()  # 4 tokens of 200 classes: MC under "full"
    rec = Columns()
    kw = case.kwargs()
    p = hk.plan(case.model, case.batches[0], case.likelihood, reductions={"c": rec}, **kw)

    assert (p.grouping, p.fisher, p.backward_passes) == ("columns", "mc", 32)

    p = hk.plan(
        case.model, case.batches[0], case.likelihood, reductions={"c": rec}, fisher="exact", **kw
    )

    assert p.backward_passes == 200  # one per class, every position at once

    @dataclass(frozen=True)
    class Full(Recording):
        requires = hk.Requirements(grouping="full")

    with pytest.raises(ValueError, match=r"grouping.*'c'.*'f'"):
        hk.plan(
            case.model,
            case.batches[0],
            case.likelihood,
            reductions={"c": rec, "f": Full()},
            **kw,
        )


def test_plan_reports_for_reductions():
    case = use_cases.mlp()
    p = hk.plan(case.model, case.batches[0], case.likelihood, reductions={"block": DenseBlock()})
    sizes = {"0": 6 * 16 + 16, "2": 16 * 10 + 10}

    assert p.method == "estimate"
    assert p.reductions == ("block",)
    assert p.form is None
    assert p.mc_samples is None and p.fisher == "exact"
    assert p.memory == sum(s * s for s in sizes.values()) * 8

    text = str(p)

    assert text.startswith("hk.plan: estimate (block)")

    with pytest.raises(ValueError, match="method"):
        hk.plan(
            case.model,
            case.batches[0],
            case.likelihood,
            method="kfac",
            reductions={"block": DenseBlock()},
        )


def test_front_door_runs_no_extra_pass_for_the_form():
    # The form is picked from the first batch's own backward passes: one call of the
    # likelihood's factors per batch, none for the plan's estimate of r.
    case = use_cases.pooled_cnn()
    calls = []

    class Counting(hk.Categorical):
        def factors(self, *args, **kw):
            calls.append(1)
            return super().factors(*args, **kw)

    hk.kfac(case.model, case.batches, Counting())

    assert len(calls) == len(case.batches)


def test_estimate_records_nothing_on_the_model():
    case = use_cases.cnn()
    before = {k: v.clone() for k, v in case.model.state_dict().items()}
    hooks = [len(m._forward_hooks) for m in case.model.modules()]

    hk.estimate(case.model, case.batches, case.likelihood, {"block": DenseBlock()})

    assert all(torch.equal(before[k], v) for k, v in case.model.state_dict().items())
    assert hooks == [len(m._forward_hooks) for m in case.model.modules()]


def test_public_names():
    for name in ["Capture", "Diagonal", "KFAC", "Layer", "Reduction", "Requirements", "estimate"]:
        assert name in hk.__all__

    assert hk.__all__ == sorted(hk.__all__)


def test_dense_block_on_a_model_without_bias():
    model = nn.Sequential(nn.Linear(3, 4, bias=False), nn.Tanh(), nn.Linear(4, 2)).to(DT)
    x = torch.randn(5, 3, dtype=DT)
    r = hk.compute(model, None, x, exact, layers=["0", "2"], reductions={"d": DenseBlock()})
    diag = hk.compute(model, None, x, exact, layers=["0", "2"], diagonal=True)

    for layer in ("0", "2"):
        torch.testing.assert_close(r.extra["d"][layer].diagonal(), diag.diagonal[layer].flat())


def test_docstring_examples_run():
    import doctest

    import hessiankit.reductions

    result = doctest.testmod(hessiankit.reductions)

    assert result.attempted >= 2
    assert result.failed == 0


@pytest.mark.parametrize("form", ["expand", "reduce", "mapping"])
def test_estimate_with_kfac_equals_compute(form):
    # The built-in KFAC through hk.estimate: the front door's layers and factors, KFAC as
    # given (no form rule, A over every counted position).
    case = use_cases.pooled_cnn()
    lik = case.likelihood
    plan = hk.plan(case.model, case.batches[0], lik, method="diagonal")
    layers = list(plan.layers)
    forms = {n: ("reduce" if i % 2 else "expand") for i, n in enumerate(layers)}
    kfac = hk.KFAC(forms if form == "mapping" else form)
    got = hk.estimate(
        case.model, case.batches, lik, {"kron": kfac, "diagonal": hk.Diagonal()}, fisher="exact"
    )
    want = hk.Result()

    for x, y in case.batches:
        want = want + hk.compute(
            case.model,
            None,
            x,
            lambda f, y=y: lik.factors(f, y, fisher="exact", grouping="full"),
            layers=layers,
            reductions={"kron": kfac, "diagonal": hk.Diagonal()},
        )

    assert list(got.kron) == layers and list(got.diagonal) == layers

    for name in layers:
        a, b = got.kron[name], want.kron[name]

        assert (a.form, a.coherence) == (b.form, None)
        torch.testing.assert_close(a.a, b.a)
        torch.testing.assert_close(a.g, b.g)
        torch.testing.assert_close(a.total_weight, b.total_weight)
        torch.testing.assert_close(got.diagonal[name].flat(), want.diagonal[name].flat())
