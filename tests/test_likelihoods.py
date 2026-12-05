import doctest
import math

import pytest
import torch
import torch.nn.functional as F

import hessiankit as hk
import hessiankit.factors
import hessiankit.likelihoods
import hessiankit.results

DT = torch.float64
KINDS = ["exact", "mc", "empirical"]


def per_example_hessian(loss, f, y):
    """`[N, K, K]`: the Hessian of `loss(f_n, y_n)` in `f_n`, one example at a time."""

    k = math.prod(f.shape[1:])
    out = []

    for i in range(f.shape[0]):
        yi = None if y is None else y[i : i + 1]

        def one(fi, yi=yi):
            return loss(fi.unsqueeze(0), yi)

        out.append(torch.func.hessian(one)(f[i].detach()).reshape(k, k))

    return torch.stack(out)


def per_example_score(loss, f, y):
    """`[N, K]`: the gradient of `loss(f_n, y_n)` in `f_n`."""

    g = f.detach().clone().requires_grad_(True)
    (score,) = torch.autograd.grad(loss(g, y), g)

    return score.reshape(f.shape[0], -1)


def ce_loss(class_dim, ignore=-100):
    def loss(f, y):
        return F.cross_entropy(f.movedim(class_dim, 1), y, ignore_index=ignore, reduction="sum")

    return loss


def bce_loss(ignore=None):
    def loss(f, y):
        keep = torch.ones_like(y, dtype=torch.bool) if ignore is None else y != ignore
        y = y.where(keep, 0.0)
        per = F.binary_cross_entropy_with_logits(f, y, reduction="none")

        return (per * keep).sum()

    return loss


def gauss_loss(sigma):
    def loss(f, y):
        return (0.5 * (y - f) ** 2 / sigma**2).sum()

    return loss


# Bradley-Terry on pairs: f = [r_a, r_b], y = 1 when a is preferred.
def bt_loss(f, y):
    d = f[:, 0] - f[:, 1]

    return F.binary_cross_entropy_with_logits(d, y.to(f.dtype), reduction="sum")


def bt_hessian(f, y):
    p = torch.sigmoid(f[:, 0] - f[:, 1])
    a = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=f.dtype)

    return (p * (1 - p))[:, None, None] * a


# Heteroscedastic Gaussian: f = [mu, s] with s the log variance. Its Hessian is indefinite
# for large residuals.
def het_loss(f, y):
    mu, s = f[..., 0], f[..., 1]

    return (0.5 * (y - mu) ** 2 * torch.exp(-s) + 0.5 * s).sum()


def het_hessian(f, y):
    mu, s = f[..., 0], f[..., 1]
    r, e = y - mu, torch.exp(-s)
    row0 = torch.stack([e, r * e], -1)
    row1 = torch.stack([r * e, 0.5 * r**2 * e], -1)

    return torch.stack([row0, row1], -2)


# (name, likelihood, f shape, target maker, reference loss)
def categorical_case(shape, class_dim):
    c = shape[class_dim]
    tshape = shape[:class_dim] + shape[class_dim + 1 :] if class_dim >= 0 else shape[:-1]

    return (
        hk.Categorical(class_dim=class_dim),
        shape,
        lambda: torch.randint(0, c, tshape),
        ce_loss(class_dim),
    )


CASES = {
    "cat-NC": categorical_case((5, 4), -1),
    "cat-NTC": categorical_case((3, 4, 5), -1),
    "cat-NCHW": categorical_case((2, 3, 2, 3), 1),
    "bern-N1": (
        hk.Bernoulli(),
        (6, 1),
        lambda: torch.randint(0, 2, (6, 1)).to(DT),
        bce_loss(),
    ),
    "bern-NHW": (
        hk.Bernoulli(),
        (3, 2, 3),
        lambda: torch.rand(3, 2, 3, dtype=DT),
        bce_loss(),
    ),
    "gauss-last": (
        hk.Gaussian(sigma=0.7),
        (4, 3, 2),
        lambda: torch.randn(4, 3, 2, dtype=DT),
        gauss_loss(0.7),
    ),
    "gauss-channels": (
        hk.Gaussian(sigma=torch.tensor([0.5, 1.0, 2.0], dtype=DT)[:, None, None], event_dim=1),
        (2, 3, 2, 2),
        lambda: torch.randn(2, 3, 2, 2, dtype=DT),
        gauss_loss(torch.tensor([0.5, 1.0, 2.0], dtype=DT)[:, None, None]),
    ),
}


def setup(case):
    torch.manual_seed(0)
    lik, shape, make_targets, loss = CASES[case]
    f = torch.randn(*shape, dtype=DT)

    return lik, f, make_targets(), loss


@pytest.mark.parametrize("case", list(CASES))
def test_exact_is_the_hessian(case):
    lik, f, y, loss = setup(case)
    fac = lik.factors(f, y, fisher="exact")

    torch.testing.assert_close(fac.dense(), per_example_hessian(loss, f, y))


@pytest.mark.parametrize("case", list(CASES))
def test_exact_columns_has_one_factor_per_event_entry(case):
    # "columns" puts each event entry of every position in one factor.
    lik, f, y, loss = setup(case)
    fac = lik.factors(f, y, fisher="exact", grouping="columns")
    axes = lik.event_axes(f)
    event = math.prod(f.shape[a] for a in axes)

    assert fac.num == event


@pytest.mark.parametrize("case", list(CASES))
def test_mc_mean_is_the_hessian(case):
    lik, f, y, loss = setup(case)
    gen = torch.Generator().manual_seed(0)
    fac = lik.factors(f, y, fisher="mc", mc_samples=20_000, generator=gen)

    exact = per_example_hessian(loss, f, y)
    err = torch.linalg.norm(fac.dense() - exact) / torch.linalg.norm(exact)

    assert fac.num == 20_000
    assert err < 0.03


@pytest.mark.parametrize("case", list(CASES))
def test_empirical_is_the_score_outer_product(case):
    lik, f, y, loss = setup(case)
    fac = lik.factors(f, y, fisher="empirical")
    g = per_example_score(loss, f, y)

    torch.testing.assert_close(fac.dense(), g[:, :, None] * g[:, None, :])


@pytest.mark.parametrize(
    ("lik", "shape", "axes"),
    [
        (hk.Categorical(), (5, 4), (1,)),
        (hk.Categorical(), (5, 6, 4), (2,)),
        (hk.Categorical(class_dim=1), (5, 4, 3, 3), (1,)),
        (hk.Categorical(class_dim=-3), (5, 4, 3, 3), (1,)),
        (hk.Bernoulli(), (5, 1), ()),
        (hk.Bernoulli(), (5, 3, 3), ()),
        (hk.Gaussian(), (5, 2), (1,)),
        (hk.Gaussian(event_dim=1), (5, 3, 4, 4), (1,)),
        (hk.FromHessian(het_hessian), (5, 2), (1,)),
        (hk.FromHessian(het_hessian), (5, 7, 2), (2,)),
        (hk.FromHessian(het_hessian, event_dims=2), (5, 7, 2), (1, 2)),
    ],
)
def test_event_axes(lik, shape, axes):
    assert lik.event_axes(torch.zeros(shape)) == axes


@pytest.mark.parametrize("lik", [hk.Categorical(class_dim=0), hk.Gaussian(event_dim=-2)])
def test_event_axis_on_the_batch_raises(lik):
    with pytest.raises(hk.FactorError, match="batch"):
        lik.event_axes(torch.zeros(5, 3))


def test_event_axis_out_of_range_raises():
    with pytest.raises(hk.FactorError, match="out of range"):
        hk.Categorical(class_dim=3).event_axes(torch.zeros(5, 3))

    with pytest.raises(hk.FactorError, match="event_dims"):
        hk.FromHessian(bt_hessian, event_dims=2).event_axes(torch.zeros(5, 3))


def void_targets(shape, c, void):
    """Class targets with void labels on a fixed pattern, and the keep mask."""

    torch.manual_seed(1)
    y = torch.randint(0, c, shape)
    keep = torch.rand(shape) > 0.4
    keep.view(-1)[0] = True
    keep.view(-1)[-1] = False

    return y.where(keep, void), keep


@pytest.mark.parametrize(
    ("shape", "class_dim", "void"),
    [((6, 4), -1, -100), ((3, 5, 4), -1, -100), ((2, 3, 4, 5), 1, 255)],
)
def test_categorical_void_mask_and_factors(shape, class_dim, void):
    torch.manual_seed(0)
    f = torch.randn(*shape, dtype=DT)
    cd = class_dim % f.ndim
    c = shape[cd]
    y, keep = void_targets(shape[:cd] + shape[cd + 1 :], c, void)
    lik = hk.Categorical(class_dim=class_dim, ignore_index=void)

    mask = lik.output_mask(f, y)

    assert mask is not None
    assert mask.dtype == torch.bool
    assert mask.shape == tuple(1 if a == cd else s for a, s in enumerate(shape))
    assert torch.equal(mask.squeeze(cd), keep)

    loss = ce_loss(class_dim, void)
    exact = per_example_hessian(loss, f, y)
    torch.testing.assert_close(lik.factors(f, y, fisher="exact").dense(), exact)

    g = per_example_score(loss, f, y)
    emp = lik.factors(f, y, fisher="empirical")
    torch.testing.assert_close(emp.dense(), g[:, :, None] * g[:, None, :])

    mc = lik.factors(f, y, fisher="mc", generator=torch.Generator().manual_seed(0))
    assert not (mc.vectors * ~mask).any()


@pytest.mark.parametrize("shape", [(6, 1), (3, 4, 5)])
def test_bernoulli_void_mask_and_factors(shape):
    torch.manual_seed(0)
    f = torch.randn(*shape, dtype=DT)
    y, keep = void_targets(shape, 2, -100)
    y = y.to(DT)
    lik = hk.Bernoulli(ignore_index=-100)

    mask = lik.output_mask(f, y)

    assert mask is not None
    assert mask.shape == shape
    assert torch.equal(mask, keep)

    loss = bce_loss(-100)
    torch.testing.assert_close(
        lik.factors(f, y, fisher="exact").dense(), per_example_hessian(loss, f, y)
    )

    g = per_example_score(loss, f, y)
    emp = lik.factors(f, y, fisher="empirical")
    torch.testing.assert_close(emp.dense(), g[:, :, None] * g[:, None, :])

    mc = lik.factors(f, y, fisher="mc", generator=torch.Generator().manual_seed(0))
    assert not (mc.vectors * ~mask).any()


def test_no_mask_without_ignore_index_or_targets():
    f = torch.randn(4, 3)
    y = torch.tensor([0, 1, 2, 1])

    assert hk.Categorical().output_mask(f, y) is None
    assert hk.Categorical(ignore_index=-100).output_mask(f, None) is None
    assert hk.Bernoulli().output_mask(f, torch.zeros(4, 3)) is None
    assert hk.Gaussian().output_mask(f, f) is None
    assert hk.FromHessian(bt_hessian).output_mask(f[:, :2], None) is None


def test_categorical_mask_bad_targets_raises():
    with pytest.raises(hk.FactorError, match="targets"):
        hk.Categorical(ignore_index=-100).output_mask(torch.randn(4, 3), torch.zeros(4, 3))


@pytest.mark.parametrize(
    ("hessian", "loss", "shape", "targets"),
    [
        (bt_hessian, bt_loss, (6, 2), lambda: torch.randint(0, 2, (6,))),
        (het_hessian, het_loss, (6, 2), lambda: 3 * torch.randn(6, dtype=DT)),
    ],
)
def test_from_hessian_exact(hessian, loss, shape, targets):
    torch.manual_seed(0)
    f = torch.randn(*shape, dtype=DT)
    y = targets()
    lik = hk.FromHessian(hessian)

    fac = lik.factors(f, y, fisher="exact")

    assert lik.fishers() == frozenset({"exact"})
    torch.testing.assert_close(fac.dense(), per_example_hessian(loss, f, y))


def test_from_hessian_heteroscedastic_is_indefinite():
    torch.manual_seed(0)
    f = torch.randn(6, 2, dtype=DT)
    fac = hk.FromHessian(het_hessian).factors(f, 3 * torch.randn(6, dtype=DT), fisher="exact")

    assert fac.signs is not None
    assert (fac.signs < 0).any()


@pytest.mark.parametrize("grouping", ["full", "columns"])
def test_from_hessian_with_positions(grouping):
    # Per-token heteroscedastic outputs [N, T, 2]; the hessian is [N, T, 2, 2].
    torch.manual_seed(0)
    f = torch.randn(3, 4, 2, dtype=DT)
    y = 3 * torch.randn(3, 4, dtype=DT)
    fac = hk.FromHessian(het_hessian).factors(f, y, fisher="exact", grouping=grouping)

    if grouping == "full":
        torch.testing.assert_close(fac.dense(), per_example_hessian(het_loss, f, y))

    # Each position's slices of the factors give that position's Hessian.
    signs = fac.signs if fac.signs is not None else torch.ones(fac.vectors.shape[:2], dtype=DT)
    per_pos = torch.einsum("en,entk,entl->ntkl", signs, fac.vectors, fac.vectors)
    torch.testing.assert_close(per_pos, het_hessian(f, y))


@pytest.mark.parametrize("kind", ["mc", "empirical"])
def test_from_hessian_other_kinds_raise(kind):
    lik = hk.FromHessian(bt_hessian)

    with pytest.raises(hk.FactorError, match="exact"):
        lik.factors(torch.randn(3, 2), torch.ones(3), fisher=kind)


def test_from_hessian_bad_shape_raises():
    lik = hk.FromHessian(lambda f, y: torch.zeros(3, 3, 3))

    with pytest.raises(hk.FactorError, match=r"\[3, 2, 2\]"):
        lik.factors(torch.randn(3, 2), None, fisher="exact")


def test_fishers():
    for lik in [hk.Categorical(), hk.Bernoulli(), hk.Gaussian()]:
        assert lik.fishers() == frozenset({"exact", "mc", "empirical"})


@pytest.mark.parametrize(
    "lik", [hk.Categorical(), hk.Bernoulli(), hk.Gaussian(), hk.FromHessian(bt_hessian)]
)
def test_is_a_likelihood(lik):
    assert isinstance(lik, hk.Likelihood)


def test_bernoulli_one_column():
    # No event axes: every entry is a position, so "columns" leaves one factor.
    f = torch.randn(3, 4, 5, dtype=DT)
    fac = hk.Bernoulli().factors(f, None, fisher="exact", grouping="columns")

    assert fac.num == 1
    assert fac.vectors.shape == (1, 3, 4, 5)


def test_gaussian_event_dim_keeps_the_graph_in_sigma():
    sigma = torch.tensor([0.5, 1.0, 2.0], dtype=DT)[:, None].requires_grad_(True)
    f = torch.randn(2, 3, 4, dtype=DT)
    fac = hk.Gaussian(sigma=sigma, event_dim=1).factors(f, None, fisher="exact")
    (g,) = torch.autograd.grad(fac.dense().diagonal(dim1=1, dim2=2).sum(), sigma)

    # d/dsigma sum(1/sigma^2) over 2 examples and 4 positions per channel.
    torch.testing.assert_close(g, -2 * 2 * 4 / sigma.detach() ** 3)


def test_gaussian_bad_sigma_raises():
    with pytest.raises(hk.FactorError, match="sigma"):
        hk.Gaussian(sigma=torch.ones(5), event_dim=1).factors(
            torch.randn(2, 3, 4), None, fisher="exact"
        )


def test_kind_is_fisher():
    assert hk.Kind == hk.Fisher


@pytest.mark.parametrize("signed", [False, True])
def test_dense_matches_hand_einsum(signed):
    torch.manual_seed(0)
    v = torch.randn(4, 3, 2, 5, dtype=DT)
    signs = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=DT)[:, None].expand(4, 3)
    fac = hk.OutputFactors(v, signs.contiguous() if signed else None)

    flat = v.reshape(4, 3, 10)
    s = signs if signed else torch.ones(4, 3, dtype=DT)
    want = torch.einsum("en,enk,enl->nkl", s, flat, flat)

    assert fac.dense().shape == (3, 10, 10)
    torch.testing.assert_close(fac.dense(), want)


def test_public_names():
    for name in ["Bernoulli", "Categorical", "FromHessian", "Fisher", "Gaussian", "Likelihood"]:
        assert name in hk.__all__

    assert hk.__all__ == sorted(hk.__all__)


@pytest.mark.parametrize(
    ("module", "least"),
    [(hessiankit.likelihoods, 4), (hessiankit.factors, 1), (hessiankit.results, 2)],
)
def test_docstring_examples_run(module, least):
    result = doctest.testmod(module)

    assert result.attempted >= least
    assert result.failed == 0


def test_categorical_mask_and_factors_feed_compute():
    # Segmentation with void pixels: the likelihood's mask and factors give what the hand
    # mask and the helper on cleaned targets give.
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(2, 3, 3, padding=1), torch.nn.Tanh(), torch.nn.Conv2d(3, 4, 1)
    ).to(DT)
    x = torch.randn(3, 2, 4, 4, dtype=DT)
    y, keep = void_targets((3, 4, 4), 4, 255)
    lik = hk.Categorical(class_dim=1, ignore_index=255)
    f = model(x)

    def ours(f):
        return lik.factors(f, y, fisher="empirical")

    def by_hand(f):
        return hk.categorical(f, kind="empirical", targets=y.where(keep, 0), class_dim=1)

    kw = {"layers": ["0", "2"], "diagonal": True, "kfac": "expand"}
    got = hk.compute(model, None, x, ours, output_mask=lik.output_mask(f, y), **kw)
    want = hk.compute(model, None, x, by_hand, output_mask=keep[:, None], **kw)

    for name in kw["layers"]:
        torch.testing.assert_close(got.diagonal[name].flat(), want.diagonal[name].flat())
        torch.testing.assert_close(got.kron[name].g, want.kron[name].g)
        torch.testing.assert_close(got.kron[name].total_weight, want.kron[name].total_weight)
