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
