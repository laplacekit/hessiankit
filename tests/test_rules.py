from dataclasses import dataclass

import pytest
import torch
from torch import nn

import hessiankit as hk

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


def test_default_rules_is_read_only():
    assert set(hk.DEFAULT_RULES) == {nn.Linear, nn.Conv2d}
    assert isinstance(hk.DEFAULT_RULES[nn.Linear], hk.LinearRule)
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

    with pytest.raises(hk.FunctionalReuseError, match=r"(?s)nn\.Linear.*Scaled.*layers="):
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
