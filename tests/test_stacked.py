"""`stacked=`: a layer that sees each example `k` times, stacked on dim 0 as `torch.cat`.

The reference is the same model with the copies run as positions of one example
(`[N, k T, D]`), which `compute` already handles, and the dense GGN diagonal from
`torch.func`.
"""

import warnings

import pytest
import torch
from reference import dense_ggn, softmax_hessian
from torch import Tensor, nn

import hessiankit as hk

DT = torch.float64
N, K, T, D, H, C = 5, 2, 3, 4, 6, 3


class Pair(nn.Module):
    """A shared encoder on each side of a pair `[N, K, T, D]`, mean-pooled, then a head on
    the difference of the first two sides. `stacked` runs the sides as `torch.cat` on dim 0;
    otherwise they are positions of one example."""

    def __init__(self, stacked: bool) -> None:
        super().__init__()
        self.enc = nn.Linear(D, H)
        self.head = nn.Linear(H, C)
        self.stacked = stacked

    def forward(self, x: Tensor) -> Tensor:
        n, k, t, _ = x.shape

        if self.stacked:
            h = torch.tanh(self.enc(torch.cat(x.unbind(1))))  # [k N, T, H]
            h = h.reshape(k, n, t, -1).movedim(0, 1)  # [N, k, T, H]
        else:
            h = torch.tanh(self.enc(x.reshape(n, k * t, -1))).reshape(n, k, t, -1)

        pooled = h.mean(2)

        return self.head(pooled[:, 0] - pooled[:, 1] + pooled[:, 2:].sum(1))


def models(k: int = K) -> tuple[Pair, Pair, Tensor]:
    torch.manual_seed(0)
    stacked = Pair(stacked=True).to(DT).eval()
    positions = Pair(stacked=False).to(DT).eval()
    positions.load_state_dict(stacked.state_dict())

    return stacked, positions, torch.randn(N, k, T, D, dtype=DT)


def exact(f: Tensor) -> hk.OutputFactors:
    return hk.categorical(f, kind="exact")


def sums(r: hk.Result) -> dict:
    out = {f"d.{k}": (v.weight, v.bias, v.total_weight) for k, v in r.diagonal.items()}
    out |= {f"k.{k}": (v.a, v.g, v.total_weight) for k, v in r.kron.items()}

    return out


def assert_same(got: hk.Result, want: hk.Result) -> None:
    a, b = sums(got), sums(want)

    assert set(a) == set(b) and a

    for name in b:
        for g, w in zip(a[name], b[name], strict=True):
            torch.testing.assert_close(g, w, rtol=1e-10, atol=1e-13, msg=name)


# compute -----------------------------------------------------------------------------------


@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("kfac", ["expand", "reduce"])
def test_stacked_equals_the_copies_as_positions(kfac, k):
    stacked, positions, x = models(k)
    kw = {"layers": ["enc", "head"], "diagonal": True, "kfac": kfac}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", hk.HessiankitWarning)  # reduce cancels on a pair
        got = hk.compute(stacked, None, x, exact, stacked={"enc": k}, **kw)
        want = hk.compute(positions, None, x, exact, **kw)

    assert_same(got, want)


def test_stacked_diagonal_is_the_exact_ggn_diagonal():
    stacked, _, x = models()
    got = hk.compute(stacked, None, x, exact, layers=["enc"], diagonal=True, stacked={"enc": K})

    f = stacked(x)
    want = dense_ggn(stacked, None, x, softmax_hessian(f))

    torch.testing.assert_close(got.diagonal["enc"].weight, want["enc.weight"], rtol=1e-10, atol=0)
    torch.testing.assert_close(got.diagonal["enc"].bias, want["enc.bias"], rtol=1e-10, atol=0)


def test_stacked_takes_weights_and_masks_per_example():
    # Weights are per example; the layer's mask is [N, k T], copy-major (position j T + t).
    stacked, positions, x = models()
    w = torch.tensor([1.0, 0.0, 2.0, 0.5, 3.0], dtype=DT)
    mask = torch.rand(N, K * T, generator=torch.Generator().manual_seed(1)) > 0.3
    mask[1] = False
    kw = {
        "layers": ["enc", "head"],
        "diagonal": True,
        "kfac": "expand",
        "weights": w,
        "masks": {"enc": mask},
    }

    got = hk.compute(stacked, None, x, exact, stacked={"enc": K}, **kw)
    want = hk.compute(positions, None, x, exact, **kw)

    assert_same(got, want)


def test_stacked_is_differentiable_with_create_graph():
    stacked, positions, x = models()
    kw = {"layers": ["enc"], "kfac": "expand", "create_graph": True}

    got = hk.compute(stacked, None, x, exact, stacked={"enc": K}, **kw).kron["enc"].g.sum()
    want = hk.compute(positions, None, x, exact, **kw).kron["enc"].g.sum()

    g = torch.autograd.grad(got, stacked.enc.weight)[0]
    w = torch.autograd.grad(want, positions.enc.weight)[0]

    torch.testing.assert_close(g, w, rtol=1e-10, atol=1e-13)


def test_more_rows_without_stacked_names_the_option():
    stacked, _, x = models()

    with pytest.raises(hk.CaptureError, match=r"stacked=\{'enc': 2\}"):
        hk.compute(stacked, None, x, exact, layers=["enc"], diagonal=True)


def test_stacked_with_the_wrong_count_raises():
    stacked, _, x = models()

    with pytest.raises(hk.CaptureError, match=r"enc: its input has 10 rows.*stacked\['enc'\] = 3"):
        hk.compute(stacked, None, x, exact, layers=["enc"], diagonal=True, stacked={"enc": 3})


@pytest.mark.parametrize(
    "stacked,error",
    [
        ({"head": 2, "enc": 2}, hk.ConfigurationError),
        ({"enc": 0}, hk.ConfigurationError),
        ({"enc": True}, hk.ConfigurationError),
        ({"enc": 2.0}, hk.ConfigurationError),
        ([("enc", 2)], hk.ArgumentTypeError),
    ],
    ids=["not requested", "zero", "bool", "float", "not a mapping"],
)
def test_stacked_refuses_bad_values(stacked, error):
    model, _, x = models()

    with pytest.raises(error, match="stacked"):
        hk.compute(model, None, x, exact, layers=["enc"], diagonal=True, stacked=stacked)


# The one-call functions ---------------------------------------------------------------------


def batches(x: Tensor) -> list[tuple[Tensor, Tensor]]:
    y = torch.randint(0, C, (N,), generator=torch.Generator().manual_seed(2))

    return [(x[:3], y[:3]), (x[3:], y[3:])]


@pytest.mark.parametrize("method", ["kfac", "diagonal", "ekfac", "dense"])
def test_one_call_functions_take_stacked(method):
    stacked, positions, x = models()
    fn = getattr(hk, method)
    lik = hk.Categorical()
    kw = {"fisher": "exact"}

    got = fn(stacked, batches(x), lik, stacked={"enc": K}, **kw)
    want = fn(positions, batches(x), lik, **kw)

    if method != "dense":
        assert_same(got, want)

    assert set(got.dense) == set(want.dense) and set(got.ekfac) == set(want.ekfac)

    for name in want.ekfac:
        torch.testing.assert_close(got.ekfac[name].scale, want.ekfac[name].scale)

    for name in want.dense:
        torch.testing.assert_close(got.dense[name].matrix, want.dense[name].matrix)

    if method == "kfac":
        assert {k: v.form for k, v in got.kron.items()} == {k: v.form for k, v in want.kron.items()}


def test_estimate_takes_stacked():
    stacked, positions, x = models()
    reds = {"kron": hk.KFAC("expand")}
    lik = hk.Categorical()

    got = hk.estimate(stacked, batches(x), lik, reds, fisher="exact", stacked={"enc": K})
    want = hk.estimate(positions, batches(x), lik, reds, fisher="exact")

    assert_same(got, want)


def test_plan_counts_the_copies_as_positions():
    stacked, positions, x = models()
    batch = batches(x)[0]

    got = hk.plan(stacked, batch, hk.Categorical(), stacked={"enc": K})
    want = hk.plan(positions, batch, hk.Categorical())

    assert got.layers["enc"].positions == K * T == want.layers["enc"].positions
    assert got.layers["enc"].coherence == pytest.approx(want.layers["enc"].coherence)


def test_plan_without_stacked_names_the_option():
    # Under layers=None the layer is left out, with the option in the reason.
    stacked, _, x = models()

    p = hk.plan(stacked, batches(x)[0], hk.Categorical())

    assert "enc" not in p.layers
    assert "pass stacked={'enc': 2}" in p.uncovered["enc.weight"]


def test_one_call_stacked_on_an_uncomputed_layer_raises():
    stacked, _, x = models()
    stacked.head.requires_grad_(False)

    with pytest.raises(hk.ConfigurationError, match="stacked"):
        hk.kfac(stacked, batches(x), hk.Categorical(), stacked={"enc": K, "head": 2})
