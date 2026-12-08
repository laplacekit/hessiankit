"""Rules for layer classes outside torch, registered through `rules=`.

Pure-torch copies of the classes that matter (Hugging Face's `LlamaRMSNorm`, Gemma's
`1 + w` RMSNorm, GPT-2's `Conv1D`, whose weight is `[in, out]`) are compared with a twin
model built from torch's own `nn.RMSNorm` and `nn.Linear`, whose rules are checked against
the dense GGN elsewhere, and with the dense GGN from `torch.func` directly.
"""

import warnings

import pytest
import torch
from reference import dense_ggn as reference_ggn
from reference import softmax_hessian
from torch import Tensor, nn

import hessiankit as hk
from hessiankit.testing import check_reduction, matrix_order

DT = torch.float64
EPS = 1e-6
N, T, D, H, C = 6, 3, 4, 5, 3


class LlamaRMSNorm(nn.Module):
    """Hugging Face's Llama RMSNorm: its epsilon is `variance_epsilon`, the norm in float32."""

    def __init__(self, hidden: int, eps: float = EPS) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden))
        self.variance_epsilon = eps

    def forward(self, x: Tensor) -> Tensor:
        dtype = x.dtype
        h = x.to(torch.float32) if dtype in (torch.float16, torch.bfloat16) else x
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)

        return self.weight * h.to(dtype)


class GemmaRMSNorm(nn.Module):
    """Gemma's RMSNorm scales by `1 + w`: the same gradient in `w` as `w` itself."""

    def __init__(self, hidden: int, eps: float = EPS) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

        return h * (1 + self.weight)


class Conv1D(nn.Module):
    """GPT-2's `Conv1D`: a linear layer whose weight is stored `[in, out]`."""

    def __init__(self, nf: int, nx: int) -> None:
        super().__init__()
        self.nf = nf
        self.weight = nn.Parameter(torch.randn(nx, nf) * 0.5)
        self.bias = nn.Parameter(torch.randn(nf) * 0.1)

    def forward(self, x: Tensor) -> Tensor:
        out = torch.addmm(self.bias, x.reshape(-1, x.shape[-1]), self.weight)

        return out.reshape(*x.shape[:-1], self.nf)


RULES = {
    **hk.DEFAULT_RULES,
    LlamaRMSNorm: hk.RMSNormRule(eps=EPS),
    GemmaRMSNorm: hk.RMSNormRule(eps=EPS),
    Conv1D: hk.LinearRule(transposed=True),
}


def models(norm: type[nn.Module] = LlamaRMSNorm) -> tuple[nn.Sequential, nn.Sequential]:
    """A model of foreign layers and its twin of torch's own, with the same function."""

    torch.manual_seed(0)
    mine = nn.Sequential(Conv1D(H, D), norm(H), nn.Tanh(), Conv1D(C, H)).to(DT).eval()
    twin = nn.Sequential(nn.Linear(D, H), nn.RMSNorm(H, eps=EPS), nn.Tanh(), nn.Linear(H, C))
    twin = twin.to(DT).eval()

    with torch.no_grad():
        mine[1].weight.copy_(torch.randn(H))
        twin[0].weight.copy_(mine[0].weight.T)
        twin[0].bias.copy_(mine[0].bias)
        twin[1].weight.copy_(mine[1].weight + (1 if norm is GemmaRMSNorm else 0))
        twin[3].weight.copy_(mine[3].weight.T)
        twin[3].bias.copy_(mine[3].bias)

    return mine, twin


def batch(positions: bool = True) -> tuple[Tensor, Tensor]:
    gen = torch.Generator().manual_seed(1)
    shape = (N, T, D) if positions else (N, D)
    x = torch.randn(*shape, generator=gen, dtype=DT)
    y = torch.randint(0, C, shape[:-1], generator=gen)

    return x, y


LAYERS = ["0", "1", "3"]


def exact(f: Tensor) -> hk.OutputFactors:
    return hk.categorical(f, kind="exact")


# Against the twin of torch's own layers ------------------------------------------------------


@pytest.mark.parametrize("norm", [LlamaRMSNorm, GemmaRMSNorm])
@pytest.mark.parametrize("positions", [True, False], ids=["positions", "flat"])
def test_foreign_layers_equal_their_torch_twins(norm, positions):
    mine, twin = models(norm)
    data = [batch(positions)]
    lik = hk.Categorical()
    kw = {"layers": LAYERS, "fisher": "exact"}

    got = hk.dense(mine, data, lik, rules=RULES, **kw)
    want = hk.dense(twin, data, lik, **kw)

    for name in LAYERS:
        torch.testing.assert_close(got.dense[name].matrix, want.dense[name].matrix)

    got = hk.kfac(mine, data, lik, rules=RULES, form="expand", **kw)
    want = hk.kfac(twin, data, lik, form="expand", **kw)

    for name in LAYERS:
        torch.testing.assert_close(got.kron[name].a, want.kron[name].a)
        torch.testing.assert_close(got.kron[name].g, want.kron[name].g)

    got = hk.diagonal(mine, data, lik, rules=RULES, **kw)
    want = hk.diagonal(twin, data, lik, **kw)

    # The diagonal comes in the weight's own shape: [in, out] for Conv1D.
    for name in ["0", "3"]:
        assert got.diagonal[name].weight.shape == mine.get_submodule(name).weight.shape
        torch.testing.assert_close(got.diagonal[name].weight, want.diagonal[name].weight.T)
        torch.testing.assert_close(got.diagonal[name].bias, want.diagonal[name].bias)

    torch.testing.assert_close(got.diagonal["1"].weight, want.diagonal["1"].weight)


def test_diagonal_of_a_transposed_weight_is_the_dense_ggn_diagonal():
    mine, _ = models()
    x, _ = batch(positions=False)

    got = hk.compute(mine, None, x, exact, layers=LAYERS, diagonal=True, rules=RULES)
    want = reference_ggn(mine, None, x, softmax_hessian(mine(x)))

    for name in LAYERS:
        torch.testing.assert_close(got.diagonal[name].weight, want[f"{name}.weight"])

    for name in ["0", "3"]:
        torch.testing.assert_close(got.diagonal[name].bias, want[f"{name}.bias"])


def test_dense_block_of_a_transposed_weight_is_in_matrix_order():
    mine, _ = models()

    def reference(block, layer):
        p = matrix_order(layer)

        return block[p][:, p]

    check_reduction(
        hk.Dense(),
        mine,
        batch(),
        hk.Categorical(),
        reference=reference,
        view=lambda s: s.matrix,
        layers=LAYERS,
        rules=RULES,
        rtol=1e-10,
    )


def test_matrix_order_of_a_transposed_weight():
    layer = hk.Layer(
        "0",
        Conv1D(2, 3),
        (3, 2),
        d_in=3,
        d_out=2,
        groups=1,
        has_bias=True,
        dtype=DT,
        device=torch.device("cpu"),
        transposed=True,
    )

    # The weight [in=3, out=2] flattens as w[i, o] at 2 i + o; the bias follows at 6 + o.
    assert matrix_order(layer).tolist() == [0, 2, 4, 6, 1, 3, 5, 7]


def test_layer_records_that_its_weight_is_transposed():
    mine, _ = models()
    seen = {}

    class Record(hk.Diagonal):
        def init(self, layer):
            seen[layer.name] = layer.transposed

            return super().init(layer)

    hk.compute(
        mine,
        None,
        batch()[0],
        exact,
        layers=LAYERS,
        reductions={"mine": Record()},
        rules=RULES,
    )

    assert seen == {"0": True, "1": False, "3": True}


# The one-call functions and the plan ---------------------------------------------------------


def test_plan_with_the_rules_leaves_nothing_uncovered():
    mine, _ = models()

    p = hk.plan(mine, batch(), hk.Categorical(), rules=RULES)

    assert list(p.layers) == LAYERS
    assert dict(p.uncovered) == {}


def test_plan_without_the_rules_lists_them_as_uncovered():
    mine, _ = models()

    p = hk.plan(mine, batch(), hk.Categorical())

    assert list(p.layers) == []
    assert set(p.uncovered) == {"0.weight", "0.bias", "1.weight", "3.weight", "3.bias"}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_llama_norm_in_low_precision_passes_the_gradient_check(dtype):
    # LlamaRMSNorm normalizes in float32 and rounds back; the rule normalizes the captured
    # input itself. The gradient check must still accept it.
    mine, twin = models()
    mine, twin = mine.to(dtype), twin.to(dtype)
    data = [tuple(t.to(dtype) if t.is_floating_point() else t for t in batch())]

    with warnings.catch_warnings():
        warnings.simplefilter("error", hk.HessiankitWarning)
        got = hk.kfac(mine, data, hk.Categorical(), rules=RULES, form="expand")

    want = hk.kfac(twin, data, hk.Categorical(), form="expand", fisher=got.fisher)

    assert list(got.kron) == LAYERS
    torch.testing.assert_close(got.kron["1"].g, want.kron["1"].g, rtol=0.05, atol=1e-3)


# Refusals --------------------------------------------------------------------------------------


def test_rmsnorm_rule_on_a_foreign_class_needs_eps():
    mine, _ = models()

    with pytest.raises(hk.UnsupportedLayerError, match=r"1: .*LlamaRMSNorm.*RMSNormRule\(eps="):
        hk.compute(
            mine,
            None,
            batch()[0],
            exact,
            layers=["1"],
            diagonal=True,
            rules={**RULES, LlamaRMSNorm: hk.RMSNormRule()},
        )


def test_rmsnorm_rule_refuses_a_weight_that_isnt_the_trailing_shape():
    norm = LlamaRMSNorm(H)
    rule = hk.RMSNormRule(eps=EPS)

    with pytest.raises(hk.UnsupportedLayerError, match="n: "):
        rule.check(norm, torch.randn(N, H + 1), "n")


def test_transposed_linear_rule_refuses_a_wrong_input_width():
    rule = hk.LinearRule(transposed=True)

    with pytest.raises(hk.UnsupportedLayerError, match=r"c: .*\[in, out\] = \[4, 5\]"):
        rule.check(Conv1D(5, 4), torch.randn(N, 5), "c")


def test_linear_rule_on_a_transposed_class_names_the_option():
    with pytest.raises(hk.UnsupportedLayerError, match=r"LinearRule\(transposed=True\)"):
        hk.LinearRule().check(Conv1D(5, 4), torch.randn(N, 4), "c")


def test_a_wrong_layout_is_caught_by_the_gradient_check():
    # A square Conv1D registered without `transposed` fits the shapes but not the gradient.
    torch.manual_seed(0)
    model = nn.Sequential(Conv1D(D, D), nn.Tanh(), nn.Linear(D, C)).to(DT).eval()

    class Untransposed(hk.LinearRule):
        def check(self, module, x, name):
            pass

    with pytest.raises(hk.FunctionalReuseError, match="0.weight"):
        hk.compute(
            model,
            None,
            batch(positions=False)[0],
            exact,
            layers=["0"],
            diagonal=True,
            rules={**hk.DEFAULT_RULES, Conv1D: Untransposed()},
        )
