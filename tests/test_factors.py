import types

import pytest
import torch
from curvlinops import KFACLinearOperator
from reference import nll, nll_hessian, outer_sum

import hessiankit as hk

DT = torch.float64


def setup(lik: str, shape: tuple[int, ...]) -> tuple[torch.Tensor, dict]:
    """Logits of `shape` and the likelihood's keyword arguments.

    Categorical with several positions takes `[N, C, T]`, so `class_dim=1`.
    """

    torch.manual_seed(0)
    f = torch.randn(shape, dtype=DT)
    kw: dict = {}

    if lik == "categorical" and len(shape) > 2:
        kw["class_dim"] = 1

    if lik == "gaussian":
        kw["sigma"] = 0.7

    return f, kw


def targets_for(lik: str, f: torch.Tensor, kw: dict) -> torch.Tensor:
    torch.manual_seed(1)

    if lik == "categorical":
        cd = kw.get("class_dim", -1) % f.ndim
        shape = f.shape[:cd] + f.shape[cd + 1 :]

        return torch.randint(f.shape[cd], shape)

    if lik == "bernoulli":
        return torch.rand(f.shape, dtype=DT)  # soft labels

    return torch.randn(f.shape, dtype=DT)


LIKS = ["categorical", "bernoulli", "gaussian"]


@pytest.mark.parametrize("lik", LIKS)
@pytest.mark.parametrize("shape", [(5, 3), (4, 3, 6)])
def test_exact_full_reproduces_hessian(lik, shape):
    f, kw = setup(lik, shape)
    fac = getattr(hk, lik)(f, kind="exact", grouping="full", **kw)

    torch.testing.assert_close(outer_sum(fac), nll_hessian(lik, f, **kw), atol=1e-12, rtol=1e-10)
    assert fac.signs is None
    assert fac.vectors.shape[1:] == f.shape
    assert fac.num == fac.vectors.shape[0]


@pytest.mark.parametrize("lik", LIKS)
def test_exact_full_has_one_position_per_factor(lik):
    f, kw = setup(lik, (4, 3, 6))
    fac = getattr(hk, lik)(f, kind="exact", grouping="full", **kw)

    cd = kw.get("class_dim", -1) % f.ndim
    v = fac.vectors.movedim(cd + 1, -1)  # [E, N, *pos, C]
    nonzero_positions = (v != 0).any(-1).any(1).sum(-1)  # per factor

    assert fac.num == 3 * 6
    assert (nonzero_positions <= 1).all()


@pytest.mark.parametrize("lik", LIKS)
def test_columns_grouping_equals_full_summed_per_column(lik):
    f, kw = setup(lik, (4, 3, 6))
    full = getattr(hk, lik)(f, kind="exact", grouping="full", **kw)
    cols = getattr(hk, lik)(f, kind="exact", grouping="columns", **kw)

    cd = kw.get("class_dim", -1) % f.ndim
    c = f.shape[cd]
    positions = f[0].numel() // c

    assert cols.num == c
    torch.testing.assert_close(
        full.vectors.reshape(positions, c, *f.shape).sum(0), cols.vectors, atol=0, rtol=0
    )


def test_columns_grouping_one_position_is_full():
    f, _ = setup("categorical", (5, 3))
    full = hk.categorical(f, kind="exact", grouping="full")
    cols = hk.categorical(f, kind="exact", grouping="columns")

    torch.testing.assert_close(full.vectors, cols.vectors, atol=0, rtol=0)


def test_gaussian_per_output_sigma():
    f, _ = setup("gaussian", (5, 3))
    sigma = torch.tensor([0.5, 1.0, 2.0], dtype=DT)
    y = targets_for("gaussian", f, {})

    exact = hk.gaussian(f, kind="exact", sigma=sigma)
    torch.testing.assert_close(outer_sum(exact), nll_hessian("gaussian", f, sigma=sigma))
    torch.testing.assert_close(
        outer_sum(exact), torch.diag(sigma**-2).expand(5, 3, 3), atol=1e-12, rtol=1e-12
    )

    emp = hk.gaussian(f, kind="empirical", sigma=sigma, targets=y)
    torch.testing.assert_close(emp.vectors[0], (y - f) / sigma**2)

    gen = torch.Generator().manual_seed(3)
    mc = hk.gaussian(f, kind="mc", sigma=sigma, generator=gen, mc_samples=20_000)
    fisher = outer_sum(mc)
    ref = torch.diag(sigma**-2).expand(5, 3, 3)
    assert (torch.linalg.norm(fisher - ref) / torch.linalg.norm(ref)) < 0.03


def test_from_dense_indefinite():
    torch.manual_seed(0)
    a = torch.randn(3, 4, 4, dtype=DT)
    h = a + a.mT
    h[1] = torch.diag(torch.tensor([2.0, 0.0, -1.0, 3.0], dtype=DT))  # one zero eigenvalue

    fac = hk.from_dense(h, (4,))

    assert (torch.linalg.eigvalsh(h) < 0).any()
    assert fac.num == 4
    assert fac.vectors.shape == (4, 3, 4)
    assert fac.signs is not None and fac.signs.shape == (4, 3)
    assert set(fac.signs.unique().tolist()) == {-1.0, 1.0}
    torch.testing.assert_close(outer_sum(fac), h)


def test_from_dense_output_shape():
    torch.manual_seed(0)
    a = torch.randn(2, 6, 6, dtype=DT)
    h = a @ a.mT

    fac = hk.from_dense(h, (2, 3))

    assert fac.vectors.shape == (6, 2, 2, 3)
    torch.testing.assert_close(outer_sum(fac), h)


@pytest.mark.parametrize("lik", LIKS)
@pytest.mark.parametrize("shape", [(5, 3), (4, 3, 2)])
def test_mc_mean_is_fisher(lik, shape):
    f, kw = setup(lik, shape)
    gen = torch.Generator().manual_seed(0)
    fac = getattr(hk, lik)(f, kind="mc", generator=gen, mc_samples=20_000, **kw)

    exact = nll_hessian(lik, f, **kw)
    err = torch.linalg.norm(outer_sum(fac) - exact) / torch.linalg.norm(exact)

    assert fac.num == 20_000
    assert err < 0.03


@pytest.mark.parametrize("lik", LIKS)
def test_mc_reproducible_with_generator(lik):
    f, kw = setup(lik, (5, 3))
    a = getattr(hk, lik)(f, kind="mc", generator=torch.Generator().manual_seed(7), **kw)
    b = getattr(hk, lik)(f, kind="mc", generator=torch.Generator().manual_seed(7), **kw)
    c = getattr(hk, lik)(f, kind="mc", generator=torch.Generator().manual_seed(8), **kw)

    torch.testing.assert_close(a.vectors, b.vectors, atol=0, rtol=0)
    assert not torch.equal(a.vectors, c.vectors)


def test_mc_matches_curvlinops_labels():
    torch.manual_seed(0)
    f = torch.randn(6, 4, 5, dtype=DT)  # [N, C, T]

    # Curvlinops 3.0.1's own path: flatten [N, C, T] to [(N T), C], then draw_label.
    stub = types.SimpleNamespace(
        _loss_func=torch.nn.CrossEntropyLoss(),
        _generator=torch.Generator().manual_seed(11),
    )
    out, _ = KFACLinearOperator._rearrange_for_larger_than_2d_output(
        stub, f, torch.zeros(6, 5, dtype=torch.long)
    )
    theirs = [KFACLinearOperator.draw_label(stub, out) for _ in range(3)]

    gen = torch.Generator().manual_seed(11)
    fac = hk.categorical(f, kind="mc", class_dim=1, generator=gen, mc_samples=3)
    ours = fac.vectors.argmax(2)  # only the drawn class is positive: [S, N, T]

    for s in range(3):
        torch.testing.assert_close(ours[s].reshape(-1), theirs[s], atol=0, rtol=0)


@pytest.mark.parametrize("lik", LIKS)
@pytest.mark.parametrize("shape", [(5, 3), (4, 3, 6)])
def test_empirical_is_score(lik, shape):
    f, kw = setup(lik, shape)
    y = targets_for(lik, f, kw)
    fac = getattr(hk, lik)(f, kind="empirical", targets=y, **kw)

    g = f.clone().requires_grad_(True)
    (score,) = torch.autograd.grad(nll(lik, g, targets=y, **kw).sum(), g)

    assert fac.num == 1
    torch.testing.assert_close(fac.vectors[0], -score, atol=1e-12, rtol=1e-10)


@pytest.mark.parametrize("lik", LIKS)
@pytest.mark.parametrize("kind", ["exact", "mc", "empirical"])
def test_factors_follow_the_input_graph(lik, kind):
    """Factors keep the graph of `f`; a detached `f` gives detached factors."""

    f, kw = setup(lik, (4, 3))
    y = targets_for(lik, f, kw)
    make = getattr(hk, lik)

    assert not make(f, kind=kind, targets=y, **kw).vectors.requires_grad

    g = f.clone().requires_grad_(True)
    want = lik != "gaussian" or kind == "empirical"

    assert make(g, kind=kind, targets=y, **kw).vectors.requires_grad == want


@pytest.mark.parametrize("lik", LIKS)
@pytest.mark.parametrize("shape", [(5, 3), (4, 3, 6)])
def test_exact_factor_gradient_matches_hessian_gradient(lik, shape):
    """d/df of the factors' outer products equals d/df of the Hessian from `torch.func`."""

    f, kw = setup(lik, shape)
    f.requires_grad_(True)
    fac = getattr(hk, lik)(f, kind="exact", **kw)
    k = f[0].numel()
    r = torch.randn(f.shape[0], k, k, dtype=DT)

    got = grad_or_zero((r * outer_sum(fac)).sum(), f)
    want = grad_or_zero((r * nll_hessian(lik, f, keep_graph=True, **kw)).sum(), f)

    torch.testing.assert_close(got, want, atol=1e-12, rtol=1e-10)


def grad_or_zero(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """`dy/dx`, zero when `y` doesn't depend on `x` (the Gaussian Hessian is constant)."""

    if not y.requires_grad:
        return torch.zeros_like(x)

    (g,) = torch.autograd.grad(y, x, allow_unused=True)

    return torch.zeros_like(x) if g is None else g


def test_gaussian_factors_differentiable_in_sigma():
    f = torch.randn(4, 3, dtype=DT)
    sigma = torch.tensor(0.7, dtype=DT, requires_grad=True)
    fac = hk.gaussian(f, kind="exact", sigma=sigma)

    (got,) = torch.autograd.grad(outer_sum(fac).sum(), sigma)

    # The Hessians sum to 4 * 3 / sigma^2, whose derivative is -24 / sigma^3.
    torch.testing.assert_close(got, -24 / sigma.detach() ** 3, atol=0, rtol=1e-12)


def test_from_dense_keeps_the_graph():
    torch.manual_seed(0)
    a = torch.randn(3, 4, 4, dtype=DT)
    h = (a + a.mT).requires_grad_(True)
    fac = hk.from_dense(h, (4,))
    r = torch.randn(3, 4, 4, dtype=DT)

    (got,) = torch.autograd.grad((r * outer_sum(fac)).sum(), h)

    # The factors' signed outer products are `h` itself; eigh's gradient is symmetric.
    torch.testing.assert_close(got, (r + r.mT) / 2, atol=1e-10, rtol=1e-8)
    assert not hk.from_dense(h.detach(), (4,)).vectors.requires_grad


def test_masked_zeroes_positions():
    f, kw = setup("categorical", (4, 3, 6))
    fac = hk.categorical(f, kind="exact", **kw)
    mask = torch.rand(4, 1, 6) > 0.5

    out = fac.masked(mask)

    assert out.num == fac.num
    torch.testing.assert_close(out.vectors, fac.vectors * mask)
    assert (out.vectors.movedim(2, -1)[:, ~mask[:, 0]] == 0).all()

    # Masked positions drop out of the Hessian; the kept ones stay.
    h = outer_sum(out).reshape(4, 3, 6, 3, 6)
    ref = nll_hessian("categorical", f, **kw).reshape(4, 3, 6, 3, 6)
    keep = mask[:, 0].to(DT)
    torch.testing.assert_close(h, ref * keep[:, None, :, None, None] * keep[:, None, None, None])


def test_masked_keeps_signs():
    torch.manual_seed(0)
    a = torch.randn(2, 3, 3, dtype=DT)
    fac = hk.from_dense(a + a.mT, (3,))
    keep = torch.tensor([True, False, True])

    out = fac.masked(keep)

    torch.testing.assert_close(out.vectors, fac.vectors * keep)
    assert out.signs is fac.signs


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.long])
def test_masked_non_boolean_raises(dtype):
    fac = hk.categorical(torch.randn(4, 3, dtype=DT), kind="exact")

    with pytest.raises(hk.FactorError, match="boolean"):
        fac.masked(torch.ones(4, 1, dtype=dtype))


def test_masked_bad_shape_raises():
    fac = hk.categorical(torch.randn(4, 3, 6, dtype=DT), kind="exact", class_dim=1)

    with pytest.raises(hk.FactorError, match="mask"):
        fac.masked(torch.ones(4, 6))


def test_bad_kind_and_missing_targets_raise():
    f = torch.randn(4, 3, dtype=DT)

    for fn in (hk.categorical, hk.bernoulli, hk.gaussian):
        with pytest.raises(ValueError, match="kind"):
            fn(f, kind="fisher")

        with pytest.raises(ValueError, match="grouping"):
            fn(f, kind="exact", grouping="rows")

        with pytest.raises(ValueError, match="mc_samples"):
            fn(f, kind="mc", mc_samples=0)

        with pytest.raises(hk.FactorError, match="targets"):
            fn(f, kind="empirical")

        with pytest.raises(hk.FactorError, match="targets"):
            fn(f, kind="empirical", targets=torch.zeros(5, 3))

        with pytest.raises(hk.FactorError, match=r"\[N, \.\.\."):
            fn(torch.randn(4, dtype=DT), kind="exact")


def test_categorical_bad_targets_raise():
    f = torch.randn(4, 3, dtype=DT)

    with pytest.raises(hk.FactorError, match="class indices"):
        hk.categorical(f, kind="empirical", targets=torch.zeros(4, 3, dtype=torch.long))

    with pytest.raises(hk.FactorError, match="class indices"):
        hk.categorical(f, kind="empirical", targets=torch.zeros(4))

    with pytest.raises(hk.FactorError, match=r"in \[0, 3\); got 0\.\.3"):
        hk.categorical(f, kind="empirical", targets=torch.tensor([0, 1, 2, 3]))


@pytest.mark.parametrize("class_dim", [3, 5, -4, -6])
def test_categorical_out_of_range_class_dim_raises(class_dim):
    f = torch.randn(4, 3, 6, dtype=DT)

    with pytest.raises(hk.FactorError, match="class_dim"):
        hk.categorical(f, kind="exact", class_dim=class_dim)


@pytest.mark.parametrize("class_dim", [0, -3])
def test_categorical_batch_class_dim_raises(class_dim):
    with pytest.raises(hk.FactorError, match="batch axis"):
        hk.categorical(torch.randn(4, 3, 6, dtype=DT), kind="exact", class_dim=class_dim)


def test_gaussian_bad_sigma_raises():
    f = torch.randn(4, 3, dtype=DT)

    with pytest.raises(hk.FactorError, match="sigma"):
        hk.gaussian(f, kind="exact", sigma=torch.ones(2))

    with pytest.raises(hk.FactorError, match="sigma"):
        hk.gaussian(f, kind="exact", sigma=0.0)


def test_from_dense_bad_shape_raises():
    with pytest.raises(hk.FactorError, match="output_shape"):
        hk.from_dense(torch.eye(4, dtype=DT).expand(2, 4, 4), (5,))

    with pytest.raises(hk.FactorError, match=r"\[N, K, K\]"):
        hk.from_dense(torch.eye(4, dtype=DT), (4,))


def test_public_names():
    for name in [
        "Grouping",
        "Kind",
        "OutputFactors",
        "categorical",
        "bernoulli",
        "gaussian",
        "from_dense",
    ]:
        assert name in hk.__all__

    assert hk.__all__ == sorted(hk.__all__)


def test_output_factors_bad_shapes_raise():
    with pytest.raises(hk.FactorError, match="vectors"):
        hk.OutputFactors(torch.ones(3))

    with pytest.raises(hk.FactorError, match="signs"):
        hk.OutputFactors(torch.ones(2, 4, 3), signs=torch.ones(4, 2))
