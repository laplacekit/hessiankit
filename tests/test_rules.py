from dataclasses import dataclass

import pytest
import torch
from torch import nn

import hessiankit as hk
from hessiankit.testing import dense_ggn

DT = torch.float64


def rebuilt_weight_grad(rule, module: nn.Module, x: torch.Tensor, g: torch.Tensor):
    """The weight gradient from the contract einsum on the rule's canonical tensors."""

    inputs = rule.inputs(module, x)
    grads = rule.grads(module, g)

    n, t, groups, _ = inputs.shape
    d = grads.reshape(n, t, groups, -1)

    return torch.einsum("ntgo,ntgi->goi", d, inputs).reshape(grads.shape[-1], -1)


def autograd_weight_grad(module: nn.Module, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    out = module(x)
    (grad,) = torch.autograd.grad(out, module.weight, g)

    return grad.reshape(grad.shape[0], -1)


# torch warns that an even "same" kernel copies the input; the case is meant.
@pytest.mark.filterwarnings("ignore:Using padding='same' with even kernel")
@pytest.mark.parametrize(
    "conv_kw",
    [
        dict(),
        dict(stride=2),
        dict(dilation=2, padding=2),
        dict(groups=2),
        dict(groups=4),
        dict(padding="same"),
        dict(padding="valid"),
        dict(padding=1, padding_mode="reflect"),
        dict(padding=1, padding_mode="circular"),
        dict(padding=(1, 2), padding_mode="replicate"),
        # Even kernel with "same": torch pads one less on the left than on the right.
        dict(padding="same", kernel_size=(2, 4), dilation=(1, 2)),
        dict(padding="same", padding_mode="reflect", groups=2),
        dict(stride=(2, 1), dilation=(1, 2), padding=(2, 1), groups=2, padding_mode="circular"),
    ],
)
def test_conv2d_rebuilds_weight_gradient(conv_kw):
    torch.manual_seed(0)
    kw = dict(kernel_size=3) | conv_kw
    module = nn.Conv2d(4, 8, **kw).to(DT)
    x = torch.randn(3, 4, 9, 10, dtype=DT)
    g = torch.randn_like(module(x))

    rule = hk.Conv2dRule()
    rule.check(module, x, "conv")
    inputs = rule.inputs(module, x)
    grads = rule.grads(module, g)

    groups = module.groups
    t = g.shape[2] * g.shape[3]
    d_in = (4 // groups) * module.kernel_size[0] * module.kernel_size[1]
    assert inputs.shape == (3, t, groups, d_in)
    assert grads.shape == (3, t, 8)

    expected = autograd_weight_grad(module, x, g)
    torch.testing.assert_close(
        rebuilt_weight_grad(rule, module, x, g), expected, atol=1e-12, rtol=0
    )


def test_conv2d_positions_are_row_major():
    torch.manual_seed(0)
    module = nn.Conv2d(2, 3, kernel_size=1).to(DT)
    x = torch.randn(2, 2, 4, 5, dtype=DT)
    g = torch.randn(2, 3, 4, 5, dtype=DT)

    rule = hk.Conv2dRule()

    # With a 1x1 kernel, position t = h * W + w holds the input pixel (h, w).
    expected_inputs = x.permute(0, 2, 3, 1).reshape(2, 20, 1, 2)
    expected_grads = g.permute(0, 2, 3, 1).reshape(2, 20, 3)
    torch.testing.assert_close(rule.inputs(module, x), expected_inputs, atol=0, rtol=0)
    torch.testing.assert_close(rule.grads(module, g), expected_grads, atol=0, rtol=0)


@pytest.mark.parametrize("x_shape", [(5, 4), (5, 7, 4), (5, 2, 3, 4)])
def test_linear_rebuilds_weight_gradient(x_shape):
    torch.manual_seed(0)
    module = nn.Linear(4, 6).to(DT)
    x = torch.randn(x_shape, dtype=DT)
    g = torch.randn_like(module(x))

    rule = hk.LinearRule()
    rule.check(module, x, "fc")
    inputs = rule.inputs(module, x)
    grads = rule.grads(module, g)

    t = 1
    for size in x_shape[1:-1]:
        t *= size

    assert inputs.shape == (5, t, 1, 4)
    assert grads.shape == (5, t, 6)

    expected = autograd_weight_grad(module, x, g)
    torch.testing.assert_close(
        rebuilt_weight_grad(rule, module, x, g), expected, atol=1e-12, rtol=0
    )


def test_refusals():
    linear = nn.Linear(4, 3)
    with pytest.raises(hk.UnsupportedLayerError, match="head"):
        hk.LinearRule().check(linear, torch.randn(4), "head")

    conv = nn.Conv2d(2, 3, 3)
    with pytest.raises(hk.UnsupportedLayerError, match="features.0"):
        hk.Conv2dRule().check(conv, torch.randn(2, 5, 5), "features.0")

    with pytest.raises(hk.UnsupportedLayerError, match="features.1"):
        hk.Conv2dRule().check(linear, torch.randn(2, 2, 5, 5), "features.1")

    with pytest.raises(hk.UnsupportedLayerError, match="head"):
        hk.LinearRule().check(conv, torch.randn(2, 4), "head")


def test_rules_satisfy_the_protocol():
    assert isinstance(hk.LinearRule(), hk.LayerRule)
    assert isinstance(hk.Conv2dRule(), hk.LayerRule)
    assert isinstance(hk.Conv1dRule(), hk.LayerRule)


def test_default_rules_is_read_only():
    assert set(hk.DEFAULT_RULES) == {
        nn.Linear,
        nn.Conv1d,
        nn.Conv2d,
        nn.LayerNorm,
        nn.RMSNorm,
        nn.GroupNorm,
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.Embedding,
    }
    assert isinstance(hk.DEFAULT_RULES[nn.Linear], hk.LinearRule)
    assert isinstance(hk.DEFAULT_RULES[nn.Embedding], hk.EmbeddingRule)
    assert isinstance(hk.DEFAULT_RULES[nn.Conv1d], hk.Conv1dRule)
    assert isinstance(hk.DEFAULT_RULES[nn.Conv2d], hk.Conv2dRule)

    with pytest.raises(TypeError):
        hk.DEFAULT_RULES[nn.Linear] = hk.Conv2dRule()  # ty: ignore[invalid-assignment]


class MyLinear(nn.Linear):
    """A subclass with its own `__init__` only."""

    def __init__(self, d_in: int, d_out: int) -> None:
        super().__init__(d_in, d_out)
        self.note = "mine"


class MyConv(nn.Conv2d):
    """A subclass with its own `__init__` only, as diffusers wraps convolutions."""

    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__(c_in, c_out, 3, padding=1)
        self.note = "mine"


class Shifted(nn.Linear):
    """A subclass whose forward adds a term that doesn't depend on the weight."""

    def forward(self, x):
        return super().forward(x) + x.sum(-1, keepdim=True)


class Scaled(nn.Linear):
    """A subclass whose forward isn't the parent's computation in the weight."""

    def forward(self, x):
        return 2 * super().forward(x)


def conv_net(linear=nn.Linear, conv=nn.Conv2d):
    torch.manual_seed(0)

    if conv is nn.Conv2d:
        first = conv(2, 3, 3, padding=1)
    else:
        first = conv(2, 3)

    return nn.Sequential(first, nn.Tanh(), nn.Flatten(), linear(3 * 4 * 4, 3)).to(DT).eval()


def conv_batch():
    torch.manual_seed(1)
    x = torch.randn(8, 2, 4, 4, dtype=DT)
    y = torch.randint(0, 3, (8,))

    return x, y


def tensors(result) -> dict:
    """Every tensor of a front-door result, by layer and field."""

    out = {}

    for name, d in result.diagonal.items():
        out[f"diagonal.{name}"] = (d.weight, d.bias, d.total_weight)

    for name, k in result.kron.items():
        out[f"kron.{name}"] = (k.a, k.g, k.total_weight)

    return out


@pytest.mark.parametrize("method", ["diagonal", "kfac"])
def test_a_subclass_takes_its_parents_rule(method):
    plain = conv_net()
    mine = conv_net(MyLinear, MyConv)
    mine.load_state_dict(plain.state_dict())
    batch = conv_batch()
    run = getattr(hk, method)

    want = tensors(run(plain, [batch], hk.Categorical()))
    got = tensors(run(mine, [batch], hk.Categorical()))

    assert (
        got.keys() == want.keys() == {f"{'kron' if method == 'kfac' else method}.{n}" for n in "03"}
    )

    for key, (a, b, c) in want.items():
        torch.testing.assert_close(got[key][0], a)
        torch.testing.assert_close(got[key][1], b)
        torch.testing.assert_close(got[key][2], c)

    p = hk.plan(mine, batch, hk.Categorical())

    assert list(p.layers) == ["0", "3"]
    assert dict(p.uncovered) == {}


def test_a_layers_list_takes_a_subclass():
    mine = conv_net(MyLinear, MyConv)
    batch = conv_batch()

    result = hk.diagonal(mine, [batch], hk.Categorical(), layers=["0", "3"])

    assert set(result.diagonal) == {"0", "3"}


def test_an_exact_entry_beats_the_parents_rule():
    seen = []

    @dataclass(frozen=True)
    class Counting:
        def check(self, module, x, name, /):
            seen.append(name)

        def inputs(self, module, x, /):
            return hk.LinearRule().inputs(module, x)

        def grads(self, module, g, /):
            return hk.LinearRule().grads(module, g)

    mine = conv_net(MyLinear, MyConv)
    rules = {**hk.DEFAULT_RULES, MyLinear: Counting()}

    hk.diagonal(mine, [conv_batch()], hk.Categorical(), rules=rules)

    assert "3" in seen


def test_the_first_listed_class_in_the_mro_wins():
    class A(nn.Linear):
        pass

    class B(nn.Linear):
        pass

    class Both(A, B):
        pass

    from hessiankit.rules import _rule_for

    ra, rb = hk.LinearRule(), hk.LinearRule()

    assert _rule_for(Both(2, 3), {B: rb, A: ra}) is ra
    assert _rule_for(Both(2, 3), {B: rb, nn.Linear: ra}) is rb
    assert _rule_for(Both(2, 3), {nn.Conv2d: ra}) is None


def test_a_forward_that_adds_a_weight_free_term_keeps_the_layers_numbers():
    torch.manual_seed(0)
    x = torch.randn(8, 4, dtype=DT)
    y = torch.randint(0, 3, (8,))
    layer = Shifted(4, 3).to(DT)
    model = nn.Sequential(layer).eval()

    got = hk.diagonal(model, [(x, y)], hk.Categorical()).diagonal["0"]

    # Reference: the GGN diagonal of the softmax loss in the weight, by jacrev.
    params = dict(layer.named_parameters())

    def f(w, b):
        return torch.func.functional_call(layer, {"weight": w, "bias": b}, (x,))

    jw, jb = torch.func.jacrev(f, argnums=(0, 1))(params["weight"], params["bias"])
    p = torch.softmax(f(params["weight"], params["bias"]), -1)
    h = torch.diag_embed(p) - p[:, :, None] * p[:, None, :]
    jw = jw.reshape(8, 3, -1)

    torch.testing.assert_close(got.weight.reshape(-1), torch.einsum("nop,noq,nqp->p", jw, h, jw))
    torch.testing.assert_close(got.bias, torch.einsum("nop,noq,nqp->p", jb, h, jb))


def test_a_forward_that_changes_the_weights_computation_raises():
    torch.manual_seed(0)
    x = torch.randn(8, 4, dtype=DT)
    y = torch.randint(0, 3, (8,))
    model = nn.Sequential(Scaled(4, 3)).to(DT).eval()

    with pytest.raises(
        hk.FunctionalReuseError, match=r"(?s)nn\.Linear.*Scaled.*Drop 0 from layers="
    ):
        hk.diagonal(model, [(x, y)], hk.Categorical(), layers=["0"])


def test_a_forward_that_changes_the_weights_computation_alone_says_what_to_pass():
    torch.manual_seed(0)
    x = torch.randn(8, 4, dtype=DT)
    y = torch.randint(0, 3, (8,))
    model = nn.Sequential(Scaled(4, 3)).to(DT).eval()

    with pytest.raises(hk.FactorError, match=r"0\.weight.*subclasses nn\.Linear.*rules= with"):
        hk.diagonal(model, [(x, y)], hk.Categorical())


def test_an_exact_rule_gets_no_parent_hint():
    torch.manual_seed(0)
    x = torch.randn(8, 4, dtype=DT)
    y = torch.randint(0, 3, (8,))
    model = nn.Sequential(Scaled(4, 3)).to(DT).eval()
    rules = {**hk.DEFAULT_RULES, Scaled: hk.LinearRule()}

    with pytest.raises(hk.FunctionalReuseError) as info:
        hk.diagonal(model, [(x, y)], hk.Categorical(), rules=rules)

    assert "parent" not in str(info.value)


# Conv1d -------------------------------------------------------------------------------------

CONV1D_CASES = [
    dict(),
    dict(padding=1),
    dict(padding=(2,)),
    dict(padding="valid", stride=3),
    # Even kernel with "same": torch pads one less on the left than on the right.
    dict(padding="same", kernel_size=4),
    dict(padding="same", kernel_size=4, padding_mode="reflect"),
    # Kernel 4 with dilation 2: "same" pads 3 on each side.
    dict(padding="same", kernel_size=4, dilation=2),
    dict(padding=2, padding_mode="reflect"),
    dict(padding=1, padding_mode="replicate"),
    dict(padding=2, padding_mode="circular", dilation=2),
    dict(groups=4),  # depthwise
    dict(padding="same", padding_mode="reflect", groups=2),
    # Stride 2 on length 10 with kernel 3: the last input sample is never used.
    dict(stride=2),
]


def conv1d_kw(case: dict) -> dict:
    return dict(kernel_size=3) | case


@pytest.mark.filterwarnings("ignore:Using padding='same' with even kernel")
@pytest.mark.parametrize("case", CONV1D_CASES)
def test_conv1d_rebuilds_weight_gradient(case):
    torch.manual_seed(0)
    module = nn.Conv1d(4, 8, **conv1d_kw(case)).to(DT)
    x = torch.randn(3, 4, 10, dtype=DT)
    g = torch.randn_like(module(x))

    rule = hk.Conv1dRule()
    rule.check(module, x, "conv")
    inputs = rule.inputs(module, x)
    grads = rule.grads(module, g)

    groups = module.groups
    t = g.shape[2]
    d_in = (4 // groups) * module.kernel_size[0]

    assert inputs.shape == (3, t, groups, d_in)
    assert grads.shape == (3, t, 8)

    expected = autograd_weight_grad(module, x, g)
    torch.testing.assert_close(
        rebuilt_weight_grad(rule, module, x, g), expected, atol=1e-12, rtol=0
    )


def test_conv1d_refusals():
    conv = nn.Conv1d(2, 3, 3)

    with pytest.raises(hk.UnsupportedLayerError, match="features.0"):
        hk.Conv1dRule().check(conv, torch.randn(2, 5), "features.0")  # unbatched [C, L]

    with pytest.raises(hk.UnsupportedLayerError, match="features.0"):
        hk.Conv1dRule().check(conv, torch.randn(2, 2, 5, 5), "features.0")

    with pytest.raises(hk.UnsupportedLayerError, match="features.1"):
        hk.Conv1dRule().check(nn.Conv2d(2, 3, 3), torch.randn(2, 2, 5), "features.1")

    with pytest.raises(hk.UnsupportedLayerError, match="features.2"):
        hk.Conv2dRule().check(conv, torch.randn(2, 2, 5, 5), "features.2")


def conv1d_net(case: dict) -> nn.Module:
    """Conv1d(4, 8) on `[N, 4, 10]`, tanh, then a linear head to 3 classes."""

    torch.manual_seed(0)
    conv = nn.Conv1d(4, 8, **conv1d_kw(case))
    l_out = conv(torch.randn(1, 4, 10)).shape[-1]

    return nn.Sequential(conv, nn.Tanh(), nn.Flatten(), nn.Linear(8 * l_out, 3)).to(DT).eval()


def conv1d_batch():
    torch.manual_seed(1)

    return torch.randn(5, 4, 10, dtype=DT), torch.randint(0, 3, (5,))


@pytest.mark.filterwarnings("ignore:Using padding='same' with even kernel")
@pytest.mark.parametrize("case", CONV1D_CASES)
def test_conv1d_diagonal_equals_dense_ggn(case):
    model = conv1d_net(case)
    x, y = conv1d_batch()

    got = hk.diagonal(model, [(x, y)], hk.Categorical(), fisher="exact").diagonal["0"]
    dense = dense_ggn(
        model,
        None,
        x,
        lambda f: hk.Categorical().factors(f, y, fisher="exact"),
        layers=["0"],
    )["0"]

    torch.testing.assert_close(got.flat(), dense.diagonal(), rtol=1e-10, atol=1e-14)


def dense_kfac(model: nn.Module, x: torch.Tensor, y: torch.Tensor, form: str):
    """KFAC of layer "0" by hand, one `A` and `G` per group, without the layer rule.

    The patches are rows of the Jacobian of the conv output in its weight (output channel
    `o` at position `t` has the patch of `o`'s group as its derivative in row `o`); the
    output gradients come from autograd through the rest of the model.
    """

    conv, rest = model[0], model[1:]
    out_ch, groups = conv.out_channels, conv.groups
    per = out_ch // groups

    jac = torch.func.jacrev(lambda w: torch.func.functional_call(conv, {"weight": w}, (x,)))(
        conv.weight.detach()
    )  # [N, O, T, O, C / G, k]
    n, _, t = jac.shape[:3]

    a, g = [], []

    for gi in range(groups):
        o = gi * per
        p = jac[:, o, :, o].flatten(2)  # [N, T, C / G * k]
        p = torch.cat([p, torch.ones(n, t, 1, dtype=DT)], -1)

        if form == "expand":
            a.append(torch.einsum("nti,ntj->ij", p, p) / t)
        else:
            a.append(torch.einsum("ni,nj->ij", p.mean(1), p.mean(1)))

    out = conv(x).detach().requires_grad_()
    f = rest(out)
    vectors = hk.Categorical().factors(f.detach(), y, fisher="exact").vectors  # [E, N, K]
    ds = [torch.autograd.grad(f, out, v, retain_graph=True)[0] for v in vectors]  # [N, O, T]

    for gi in range(groups):
        block = [d[:, gi * per : (gi + 1) * per] for d in ds]

        if form == "expand":
            g.append(sum(torch.einsum("not,npt->op", d, d) for d in block))
        else:
            g.append(sum(torch.einsum("no,np->op", d.sum(2), d.sum(2)) for d in block))

    if groups == 1:
        return a[0], g[0]

    return torch.stack(a), torch.stack(g)


@pytest.mark.filterwarnings("ignore:Using padding='same' with even kernel")
@pytest.mark.parametrize("form", ["expand", "reduce"])
@pytest.mark.parametrize("case", CONV1D_CASES)
def test_conv1d_kfac_equals_kfac_by_hand(case, form):
    model = conv1d_net(case)
    x, y = conv1d_batch()

    got = hk.kfac(model, [(x, y)], hk.Categorical(), fisher="exact", form=form).kron["0"]
    a, g = dense_kfac(model, x, y, form)

    torch.testing.assert_close(got.a, a, rtol=1e-10, atol=1e-14)
    torch.testing.assert_close(got.g, g, rtol=1e-10, atol=1e-14)
    assert got.total_weight.item() == x.shape[0]


@pytest.mark.parametrize("groups", [1, 4])
def test_conv1d_kfac_is_the_dense_block_with_one_example_and_position(groups):
    # One example, one output position: KFAC's G ⊗ A is the exact GGN block, per group.
    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv1d(4, 4, 3, groups=groups), nn.Flatten(), nn.Linear(4, 3))
    model = model.to(DT).eval()
    x = torch.randn(1, 4, 3, dtype=DT)
    y = torch.tensor([2])

    k = hk.kfac(model, [(x, y)], hk.Categorical(), fisher="exact", layers=["0"]).kron["0"]
    dense = dense_ggn(
        model,
        None,
        x,
        lambda f: hk.Categorical().factors(f, y, fisher="exact"),
        layers=["0"],
    )["0"]

    # dense_ggn orders the weight row-major, then the bias; KFAC's rows are per output
    # channel, its weights then its bias.
    d_in = 4 // groups * 3
    order = torch.cat(
        [
            torch.cat([torch.arange(o * d_in, (o + 1) * d_in), torch.tensor([4 * d_in + o])])
            for o in range(4)
        ]
    )
    dense = dense[order][:, order]

    if groups == 1:
        torch.testing.assert_close(torch.kron(k.g, k.a), dense, rtol=1e-10, atol=1e-14)
    else:
        size = d_in + 1
        for gi in range(groups):
            block = dense[gi * size : (gi + 1) * size, gi * size : (gi + 1) * size]
            torch.testing.assert_close(torch.kron(k.g[gi], k.a[gi]), block, rtol=1e-10, atol=1e-14)


def test_conv1d_is_covered_by_default():
    model = conv1d_net(dict(padding=1))
    p = hk.plan(model, conv1d_batch(), hk.Categorical())

    assert list(p.layers) == ["0", "3"]
    assert dict(p.uncovered) == {}
