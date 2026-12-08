"""Exact factors grouped `"full"` are built one at a time, not held all at once.

With `P` positions and `K` columns, `"full"` gives `P K` factors, each the size of the whole
output. Held at once they take `P K` outputs (14.8 GB for float32 logits `[8, 21, 32, 32]`);
the factors keep the per-position square roots and build factor `e` when it is asked for.
The references are the dense Hessian of the loss (`nll_hessian`) and the same factors held
at once (`OutputFactors(fac.vectors, fac.signs)`).
"""

import pytest
import torch
from reference import nll_hessian, softmax_hessian
from torch import nn

import hessiankit as hk

DT = torch.float64


def logits(*shape: int, dtype: torch.dtype = DT) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(0), dtype=dtype)


def held(fac: hk.OutputFactors) -> hk.OutputFactors:
    """The same factors, held at once."""

    return hk.OutputFactors(fac.vectors, fac.signs)


def cauchy_hessian(f: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The Cauchy loss's Hessian at each position `[N, *pos, 1, 1]`: negative for `|r| > 1`."""

    r2 = (y - f) ** 2

    return (2 * (1 - r2) / (1 + r2) ** 2)[..., None]


# Factors of each likelihood ------------------------------------------------------------------


@pytest.mark.parametrize(
    "lik,shape,kw",
    [
        ("categorical", (3, 4, 5), {}),
        ("categorical", (3, 4, 2, 5), {"class_dim": 1}),
        ("bernoulli", (3, 4, 2), {}),
        ("gaussian", (3, 4, 2), {"sigma": 0.7}),
    ],
    ids=["categorical", "categorical-class-dim-1", "bernoulli", "gaussian"],
)
def test_each_factor_is_the_held_one_and_they_give_the_hessian(lik, shape, kw):
    f = logits(*shape)
    fac = getattr(hk, lik)(f, kind="exact", grouping="full", **kw)
    want = held(fac)

    assert fac.num == want.num
    assert fac.shape == tuple(want.vectors.shape)

    for e in range(fac.num):
        torch.testing.assert_close(fac.vector(e), want.vectors[e], rtol=0, atol=0)

    torch.testing.assert_close(fac.dense(), nll_hessian(lik, f, **kw), atol=1e-12, rtol=1e-10)


def targets(*shape: int) -> torch.Tensor:
    return torch.randint(0, 5, shape, generator=torch.Generator().manual_seed(1))


CASES = {
    "categorical": (hk.Categorical(class_dim=1), (3, 5, 4), targets(3, 4)),
    "bernoulli": (hk.Bernoulli(), (3, 4, 5), None),
    "gaussian": (hk.Gaussian(sigma=0.5, event_dim=1), (3, 5, 4), None),
    "from-hessian": (hk.FromHessian(lambda f, y: softmax_hessian(f)), (3, 4, 5), None),
    "signed": (
        hk.FromHessian(lambda f, y: cauchy_hessian(f, y)),
        (3, 4, 1),
        3 * logits(3, 4, 1),
    ),
    "from-loss": (hk.FromLoss(nn.CrossEntropyLoss(reduction="sum")), (3, 4, 5), targets(3, 4)),
}


@pytest.mark.parametrize("name", list(CASES))
def test_likelihood_factors_match_the_held_ones(name):
    lik, shape, y = CASES[name]
    f = logits(*shape)

    fac = lik.factors(f, y, fisher="exact", grouping="full")
    want = held(fac)

    assert fac.num == want.num

    if name == "signed":
        assert fac.signs is not None and bool((fac.signs < 0).any())

    for e in range(fac.num):
        torch.testing.assert_close(fac.vector(e), want.vectors[e], rtol=0, atol=0)


def test_masked_factors_equal_the_masked_held_ones():
    f = logits(3, 6, 4)
    fac = hk.categorical(f, kind="exact", grouping="full")
    mask = torch.rand(3, 6, 1, generator=torch.Generator().manual_seed(2)) > 0.4

    got = fac.masked(mask)
    want = held(fac).masked(mask)

    for e in range(fac.num):
        torch.testing.assert_close(got.vector(e), want.vectors[e], rtol=0, atol=0)


def test_factors_of_a_large_output_are_not_held_at_once():
    # 2 x 2048 x 2048 positions and 2 classes: 8.4M factors of 8.4M entries each, 280 TB
    # held at once. The square roots are 34 MB.
    f = logits(1, 2, 2048, 2048, dtype=torch.float32)
    fac = hk.categorical(f, kind="exact", grouping="full", class_dim=1)

    assert fac.num == 2048 * 2048 * 2
    assert fac.shape == (fac.num, 1, 2, 2048, 2048)

    p = f[0, :, 5, 7].softmax(0)
    e = (5 * 2048 + 7) * 2 + 1  # position (5, 7), column 1
    v = fac.vector(e)
    col = p[1].sqrt() * (torch.eye(2)[1] - p)

    torch.testing.assert_close(v[0, :, 5, 7], col)
    assert int((v != 0).sum()) == 2


# The engine ----------------------------------------------------------------------------------


class Seg(nn.Module):
    """A tiny segmentation net: logits `[N, C, H, W]`."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 3, 3, padding=1)
        self.head = nn.Conv2d(3, 4, 1)

    def forward(self, x):
        return self.head(torch.tanh(self.conv(x)))


def test_compute_gives_the_same_with_factors_built_one_at_a_time():
    torch.manual_seed(0)
    model = Seg().to(DT).eval()
    x = torch.randn(3, 2, 4, 5, dtype=DT)
    lik = hk.Categorical(class_dim=1)
    kw = {"layers": ["conv", "head"], "diagonal": True, "kfac": "expand"}

    got = hk.compute(model, None, x, lambda f: lik.factors(f, None, fisher="exact"), **kw)
    want = hk.compute(model, None, x, lambda f: held(lik.factors(f, None, fisher="exact")), **kw)

    for name in kw["layers"]:
        torch.testing.assert_close(got.diagonal[name].weight, want.diagonal[name].weight)
        torch.testing.assert_close(got.kron[name].g, want.kron[name].g)
        torch.testing.assert_close(got.kron[name].a, want.kron[name].a)


def test_combine_equals_the_sum_over_held_factors():
    f = logits(3, 4, 5)
    fac = hk.categorical(f, kind="exact", grouping="full")
    w = torch.randn(fac.num, 3, generator=torch.Generator().manual_seed(3), dtype=DT)

    got = fac.combine(w)
    want = torch.einsum("en,en...->n...", w, held(fac).vectors)

    torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-14)
