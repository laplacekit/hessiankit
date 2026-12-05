import pytest
import torch
import torch.nn.functional as F
from nets import make
from torch import nn

import hessiankit as hk

DT = torch.float64


def exact(f):
    return hk.categorical(f, kind="exact")


def no_hooks(model: nn.Module) -> bool:
    return all(not m._forward_hooks for m in model.modules())


class Boom(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(4, 3)

    def forward(self, x):
        self.fc(x)
        raise RuntimeError("boom")


class Twice(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(4, 4)

    def forward(self, x):
        return self.fc(torch.tanh(self.fc(x)))


class Tied(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(4, 4)
        self.b = nn.Linear(4, 4)
        self.b.weight = self.a.weight

    def forward(self, x):
        return self.b(torch.tanh(self.a(x)))


class Reuse(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(4, 5)
        self.fc2 = nn.Linear(5, 5)

    def forward(self, x):
        h = torch.tanh(self.fc1(x))

        return self.fc2(h) + F.linear(h, self.fc2.weight.t())


class Aux(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Linear(4, 3)
        self.aux = nn.Linear(4, 2)

    def forward(self, x):
        self.aux(x)

        return self.body(x)


class Pair(nn.Module):
    def __init__(self, kind) -> None:
        super().__init__()
        self.fc = nn.Linear(4, 3)
        self.kind = kind

    def forward(self, x):
        out = self.fc(x)

        return (out, out) if self.kind is tuple else {"out": out}


X = torch.randn(5, 4, dtype=DT)


def test_hooks_removed_after_raise():
    model = Boom().to(DT)

    with pytest.raises(RuntimeError, match="boom"):
        hk.compute(model, None, X, exact, layers=["fc"], diagonal=True)

    assert no_hooks(model)


def test_hooks_removed_after_rule_raises():
    class Refuse(hk.LinearRule):
        def check(self, module, x, name, /):
            raise hk.UnsupportedLayerError(f"{name}: refused")

    net = make("mlp")

    with pytest.raises(hk.UnsupportedLayerError, match="0: refused"):
        hk.compute(
            net.model, None, net.x, exact, layers=["0"], diagonal=True, rules={nn.Linear: Refuse()}
        )

    assert no_hooks(net.model)


def test_hooks_removed_after_success():
    net = make("mlp")
    hk.compute(net.model, None, net.x, exact, layers=net.layers, diagonal=True)

    assert no_hooks(net.model)


def test_layer_run_twice_refused():
    with pytest.raises(hk.CaptureError, match="2 times"):
        hk.compute(Twice().to(DT), None, X, exact, layers=["fc"], diagonal=True)


def test_layer_not_run_refused():
    with pytest.raises(hk.CaptureError, match="0 times"):
        hk.compute(Aux().to(DT), None, X, exact, layers=["body"], diagonal=True, call=_skip)


def _skip(params, x):
    return torch.zeros(x.shape[0], 3, dtype=DT, requires_grad=True) * 1


def test_tied_layers_refused():
    with pytest.raises(hk.CaptureError, match="tied"):
        hk.compute(Tied().to(DT), None, X, exact, layers=["a", "b"], diagonal=True)


def test_functional_reuse_caught():
    with pytest.raises(hk.FunctionalReuseError, match="fc2"):
        hk.compute(Reuse().to(DT), None, X, exact, layers=["fc1", "fc2"], diagonal=True)


def test_functional_reuse_check_can_be_skipped():
    result = hk.compute(
        Reuse().to(DT), None, X, exact, layers=["fc2"], diagonal=True, check_reuse=False
    )

    assert set(result.diagonal) == {"fc2"}


def test_functional_reuse_in_float32():
    model = Reuse()

    with pytest.raises(hk.FunctionalReuseError, match="fc2"):
        hk.compute(model, None, X.float(), exact, layers=["fc2"], diagonal=True)

    # A clean float32 model passes the check at its float32 tolerance.
    net = make("cnn", dtype=torch.float32)
    hk.compute(net.model, None, net.x, exact, layers=net.layers, diagonal=True)


def test_unreached_layer_refused():
    with pytest.raises(hk.CaptureError, match="aux") as info:
        hk.compute(Aux().to(DT), None, X, exact, layers=["body", "aux"], diagonal=True)

    assert "body" not in str(info.value)


def test_only_unreached_layers_refused():
    with pytest.raises(hk.CaptureError, match="aux"):
        hk.compute(Aux().to(DT), None, X, exact, layers=["aux"], diagonal=True)


@pytest.mark.parametrize("kind", [tuple, dict])
def test_tuple_output_refused(kind):
    with pytest.raises(hk.CaptureError, match=kind.__name__):
        hk.compute(Pair(kind).to(DT), None, X, exact, layers=["fc"], diagonal=True)


def test_custom_call():
    model = Pair(tuple).to(DT)

    def call(params, x):
        return torch.func.functional_call(model, params, (x,))[0]

    result = hk.compute(model, None, X, exact, layers=["fc"], diagonal=True, call=call)
    plain = nn.Sequential(model.fc)
    expected = hk.compute(plain, None, X, exact, layers=["0"], diagonal=True)

    torch.testing.assert_close(result.diagonal["fc"].weight, expected.diagonal["0"].weight)


def test_unknown_layer_and_no_rule():
    with pytest.raises(hk.UnsupportedLayerError, match="nope"):
        hk.compute(Aux().to(DT), None, X, exact, layers=["nope"], diagonal=True)

    model = nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4), nn.Linear(4, 3)).to(DT)

    with pytest.raises(hk.UnsupportedLayerError, match="LayerNorm"):
        hk.compute(model, None, X, exact, layers=["1"], diagonal=True)

    assert no_hooks(model)


def test_layer_listed_twice_refused():
    with pytest.raises(ValueError, match="twice"):
        hk.compute(Aux().to(DT), None, X, exact, layers=["body", "body"], diagonal=True)


def test_batch_mismatch_refused():
    class Flat(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(4, 3)

        def forward(self, x):
            return self.fc(x.reshape(-1, 4)).reshape(x.shape[0], -1)

    x = torch.randn(5, 2, 4, dtype=DT)

    with pytest.raises(hk.CaptureError, match="fc"):
        hk.compute(Flat().to(DT), None, x, exact, layers=["fc"], diagonal=True)


def test_wrong_rule_is_named_in_the_reuse_error():
    class Flipped(hk.LinearRule):
        def grads(self, module, g, /):
            return super().grads(module, g).flip(1)

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 6), nn.Tanh(), nn.Linear(6, 3)).double()
    x = torch.randn(5, 7, 4, dtype=DT)

    with pytest.raises(hk.FunctionalReuseError, match="0.weight.*the layer's rule"):
        hk.compute(model, None, x, exact, layers=["0"], diagonal=True, rules={nn.Linear: Flipped()})


def test_reuse_check_takes_a_bias_whose_gradient_is_zero():
    # Softmax ignores a shift per query, so the key bias of attention has gradient zero, up
    # to rounding; the check compares against the layer's whole gradient, not the bias's.
    import use_cases  # noqa: I001

    case = use_cases.encoder()
    x, _ = case.batches[0]

    class Run(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.m = model

        def forward(self, x):
            return self.m(x["ids"], x["mask"])

    def factors(f):
        return hk.categorical(f, kind="exact")

    r = hk.compute(Run(case.model), None, x, factors, layers=["m.k"], diagonal=True)

    assert r.diagonal["m.k"].bias.abs().max() < 1e-20
