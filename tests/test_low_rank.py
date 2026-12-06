"""Low rank: `hk.low_rank` and `LayerLowRank`, from EKFAC or dense blocks."""

import pytest
import torch
from torch import nn

import hessiankit as hk
from hessiankit.testing import dense_ggn, matrix_order

DT = torch.float64


# Cases -------------------------------------------------------------------------------------


def mlp() -> tuple[nn.Module, list[tuple], hk.Likelihood]:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(6, 5), nn.Tanh(), nn.Linear(5, 4), nn.Tanh(), nn.Linear(4, 3))
    batches = [(torch.randn(8, 6, dtype=DT), torch.randint(0, 3, (8,))) for _ in range(2)]

    return model.to(DT).eval(), batches, hk.Categorical()


def conv() -> tuple[nn.Module, list[tuple], hk.Likelihood]:
    """A conv net with a grouped convolution (2 groups), pooled into a head."""

    torch.manual_seed(1)
    model = nn.Sequential(
        nn.Conv2d(2, 4, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(4, 6, 3, padding=1, groups=2),
        nn.Tanh(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(6, 3),
    )
    batches = [(torch.randn(6, 2, 5, 5, dtype=DT), torch.randint(0, 3, (6,))) for _ in range(2)]

    return model.to(DT).eval(), batches, hk.Categorical()


def dominated() -> tuple[nn.Module, list[tuple], hk.Likelihood]:
    """An MLP whose first layer's block is about 1e3 times the head's.

    The first layer's weights are scaled by 1e-2, so its outputs, the head's inputs, are
    small, and the head has no bias; the first layer's gradients stay of order 1. The
    first layer's block has rank 10 (two output-gradient directions times five inputs).
    """

    torch.manual_seed(3)
    model = nn.Sequential(nn.Linear(4, 5), nn.Tanh(), nn.Linear(5, 3, bias=False))
    model = model.to(DT).eval()

    with torch.no_grad():
        model[0].weight.mul_(1e-2)
        model[0].bias.mul_(1e-2)

    batches = [(torch.randn(64, 4, dtype=DT), torch.randint(0, 3, (64,)))]

    return model, batches, hk.Categorical()


# References --------------------------------------------------------------------------------


def top(values: dict[str, torch.Tensor], k: int, by_abs: bool = False) -> dict[str, list[float]]:
    """The `k` largest values pooled over the layers, by layer, largest first."""

    pooled = [(float(v), name) for name, vs in values.items() for v in vs]
    pooled.sort(key=lambda p: abs(p[0]) if by_abs else p[0], reverse=True)
    out: dict[str, list[float]] = {name: [] for name in values}

    for v, name in pooled[:k]:
        out[name].append(v)

    return out


def basis(qa: torch.Tensor, qg: torch.Tensor) -> torch.Tensor:
    """`Q_G ⊗ Q_A`, block-diagonal over the groups for stacked bases, in matrix order."""

    if qa.dim() == 2:
        return torch.kron(qg, qa)

    return torch.block_diag(*[torch.kron(g, a) for g, a in zip(qg, qa, strict=True)])


def ekfac_matrix(e: hk.LayerEKFAC) -> torch.Tensor:
    """EKFAC's summed block `Q diag(scale) Q^T`, in matrix order."""

    q = basis(e.qa, e.qg)

    return q @ torch.diag(e.scale.reshape(-1)) @ q.T


def check_pairs(lr: hk.LayerLowRank, block: torch.Tensor, want: list[float], rtol: float) -> None:
    """`lr` holds eigenpairs of `block` with the values `want`, and orthonormal vectors."""

    k = len(want)
    scale = block.abs().max()

    assert lr.vectors.shape == (block.shape[0], k)
    assert lr.values.shape == (k,)
    torch.testing.assert_close(
        lr.values, torch.tensor(want, dtype=lr.values.dtype), rtol=rtol, atol=rtol * scale
    )

    v = lr.vectors.to(block)
    torch.testing.assert_close(v.T @ v, torch.eye(k, dtype=block.dtype), rtol=0, atol=rtol * 10)

    # Eigenvectors whatever the sign and the basis within a repeated value.
    torch.testing.assert_close(block @ v, v * lr.values.to(block), rtol=0, atol=rtol * 10 * scale)


def reconstruct(lr: hk.LayerLowRank) -> torch.Tensor:
    return lr.vectors @ torch.diag(lr.values) @ lr.vectors.T


# From dense blocks -------------------------------------------------------------------------


@pytest.mark.parametrize("k", [1, 7, 30])
def test_dense_gives_the_top_eigenpairs_across_layers(k):
    model, batches, lik = mlp()
    result = hk.dense(model, batches, lik, fisher="exact")
    blocks = {name: d.matrix for name, d in result.dense.items()}
    want = top({name: torch.linalg.eigvalsh(b) for name, b in blocks.items()}, k)

    low = hk.low_rank(result.dense, k)

    assert list(low) == list(result.dense)
    assert sum(lr.values.numel() for lr in low.values()) == k

    for name, lr in low.items():
        check_pairs(lr, blocks[name], want[name], rtol=1e-10)
        assert lr.total_weight is result.dense[name].total_weight


def test_dense_with_all_pairs_is_the_block():
    model, batches, lik = mlp()
    result = hk.dense(model, batches, lik, fisher="exact")

    low = hk.low_rank(result.dense, 10**6)

    for name, d in result.dense.items():
        assert low[name].values.numel() == d.matrix.shape[0]
        torch.testing.assert_close(reconstruct(low[name]), d.matrix, rtol=0, atol=1e-10)


def test_dense_against_the_dense_ggn():
    """Independent of `hk.dense`: the blocks of `testing.dense_ggn`, in matrix order."""

    model, batches, lik = mlp()
    x, y = batches[0]
    blocks = dense_ggn(
        model, None, x, lambda f: lik.factors(f, y, fisher="exact"), layers=["0", "2", "4"]
    )
    result = hk.dense(model, [batches[0]], lik, fisher="exact")
    low = hk.low_rank(result.dense, 12)
    ordered = {}

    for name, b in blocks.items():
        p = matrix_order(_layer(model, name, groups=1))
        ordered[name] = b[p][:, p]

    want = top({name: torch.linalg.eigvalsh(b) for name, b in ordered.items()}, 12)

    for name, lr in low.items():
        check_pairs(lr, ordered[name], want[name], rtol=1e-9)


def test_signed_blocks_rank_by_absolute_value_and_keep_signs():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 6), nn.Tanh(), nn.Linear(6, 3)).to(DT).eval()
    x = torch.randn(8, 4, dtype=DT)
    y = model(x).detach() + 3 * torch.randn(8, 3, dtype=DT)
    lik = hk.FromLoss(lambda f, t: torch.log1p((t - f) ** 2).sum())
    result = hk.dense(model, [(x, y)], lik, fisher="exact")
    blocks = {name: d.matrix for name, d in result.dense.items()}
    eigs = {name: torch.linalg.eigvalsh(b) for name, b in blocks.items()}
    k = 20
    want = top(eigs, k, by_abs=True)

    assert want != top(eigs, k)  # ranking by value would pick other pairs
    assert any(v < 0 for vs in want.values() for v in vs)

    low = hk.low_rank(result.dense, k)

    for name, lr in low.items():
        check_pairs(lr, blocks[name], want[name], rtol=1e-10)
        assert torch.equal(lr.values.abs(), lr.values.abs().sort(descending=True).values)


def test_global_k_picks_the_dominant_layer():
    model, batches, lik = dominated()
    result = hk.dense(model, batches, lik, fisher="exact")
    blocks = {name: d.matrix for name, d in result.dense.items()}
    eigs = {name: torch.linalg.eigvalsh(b).flip(0) for name, b in blocks.items()}

    # The first layer's 10 nonzero eigenvalues are above 500 times the head's largest.
    assert eigs["0"][9] > 500 * eigs["2"][0] > eigs["0"][10]

    low = hk.low_rank(result.dense, 10)

    assert low["0"].values.numel() == 10
    assert low["2"].values.numel() == 0
    assert low["2"].vectors.shape == (blocks["2"].shape[0], 0)
    assert low["2"].total_weight is result.dense["2"].total_weight
    check_pairs(low["0"], blocks["0"], eigs["0"][:10].tolist(), rtol=1e-10)

    # Past the first layer's rank, the head's eigenvalues come next.
    low = hk.low_rank(result.dense, 13)

    assert [lr.values.numel() for lr in low.values()] == [10, 3]
    check_pairs(low["2"], blocks["2"], eigs["2"][:3].tolist(), rtol=1e-10)


def test_ties_go_to_the_earlier_layer():
    block = torch.diag(torch.tensor([3.0, 1.0, 2.0], dtype=DT))
    w = torch.tensor(1.0, dtype=DT)
    blocks = {"a": hk.LayerDense(block, w), "b": hk.LayerDense(block.clone(), w)}

    low = hk.low_rank(blocks, 3)

    torch.testing.assert_close(low["a"].values, torch.tensor([3.0, 2.0], dtype=DT))
    torch.testing.assert_close(low["b"].values, torch.tensor([3.0], dtype=DT))


def test_dense_from_bfloat16_and_float32_runs_eigh_in_float32():
    model, batches, lik = mlp()
    result = hk.dense(model, batches, lik, fisher="exact")

    for dtype in (torch.float32, torch.bfloat16):
        blocks = {
            name: hk.LayerDense(d.matrix.to(dtype), d.total_weight.to(dtype))
            for name, d in result.dense.items()
        }
        rounded = {name: d.matrix.to(DT) for name, d in blocks.items()}
        want = top({name: torch.linalg.eigvalsh(b) for name, b in rounded.items()}, 9)

        low = hk.low_rank(blocks, 9)

        for name, lr in low.items():
            assert lr.vectors.dtype == lr.values.dtype == torch.float32
            check_pairs(lr, rounded[name], want[name], rtol=1e-4)


# From EKFAC --------------------------------------------------------------------------------


def ekfac_of(case, conv_groups: hk.ConvGroups = "separate") -> dict[str, hk.LayerEKFAC]:
    model, batches, lik = case()

    if conv_groups == "separate":
        return dict(hk.ekfac(model, batches, lik, fisher="exact").ekfac)

    kron = hk.estimate(model, batches, lik, {"kron": hk.KFAC(conv_groups=conv_groups)}).kron
    ekfac = hk.EKFAC.from_kfac(kron)

    return dict(hk.estimate(model, batches, lik, {"ekfac": ekfac}, layers=list(kron)).ekfac)


EKFAC_CASES = [(mlp, "separate"), (conv, "separate"), (conv, "average")]


@pytest.mark.parametrize("k", [1, 9, 40])
@pytest.mark.parametrize("case,conv_groups", EKFAC_CASES)
def test_ekfac_gives_the_top_eigenpairs_of_its_reconstruction(case, conv_groups, k):
    ekfac = ekfac_of(case, conv_groups)
    blocks = {name: ekfac_matrix(e) for name, e in ekfac.items()}
    want = top({name: torch.linalg.eigvalsh(b) for name, b in blocks.items()}, k)

    low = hk.low_rank(ekfac, k)

    assert list(low) == list(ekfac)
    assert sum(lr.values.numel() for lr in low.values()) == k

    for name, lr in low.items():
        check_pairs(lr, blocks[name], want[name], rtol=1e-10)
        assert lr.total_weight is ekfac[name].total_weight


@pytest.mark.parametrize("case,conv_groups", EKFAC_CASES)
def test_ekfac_with_all_pairs_is_its_reconstruction(case, conv_groups):
    ekfac = ekfac_of(case, conv_groups)

    low = hk.low_rank(ekfac, 10**6)

    for name, e in ekfac.items():
        assert low[name].values.numel() == e.scale.numel()
        torch.testing.assert_close(reconstruct(low[name]), ekfac_matrix(e), rtol=0, atol=1e-10)


def test_stacked_ekfac_vectors_are_zero_outside_their_group():
    ekfac = ekfac_of(conv)
    e = ekfac["2"]
    groups, rows, d_in = e.scale.shape

    assert groups == 2

    low = hk.low_rank({"2": e}, 10**6)["2"]
    per_group = rows * d_in
    v = low.vectors.reshape(groups, per_group, -1)

    # Every vector lives in one group's rows of D_out, and each group gets per_group vectors.
    inside = v.abs().amax(dim=1) > 0
    assert torch.equal(inside.sum(dim=0), torch.ones(v.shape[-1], dtype=torch.long))
    assert inside.sum(dim=1).tolist() == [per_group, per_group]


def test_ekfac_from_float32_and_bfloat16_works_in_float32():
    ekfac = ekfac_of(mlp)

    for dtype in (torch.float32, torch.bfloat16):
        cast = {
            name: hk.LayerEKFAC(e.qa.to(dtype), e.qg.to(dtype), e.scale.to(dtype), e.total_weight)
            for name, e in ekfac.items()
        }
        blocks = {
            name: ekfac_matrix(
                hk.LayerEKFAC(e.qa.to(DT), e.qg.to(DT), e.scale.to(DT), e.total_weight)
            )
            for name, e in cast.items()
        }
        want = top({name: e.scale.to(DT).reshape(-1) for name, e in cast.items()}, 9)

        low = hk.low_rank(cast, 9)

        for name, lr in low.items():
            assert lr.vectors.dtype == lr.values.dtype == torch.float32
            torch.testing.assert_close(
                lr.values, torch.tensor(want[name], dtype=torch.float32), rtol=0, atol=0
            )
            # The bases rounded to bfloat16 are orthonormal only up to bfloat16's precision.
            check_pairs(lr, blocks[name], want[name], rtol=1e-5 if dtype == torch.float32 else 3e-2)


def norms() -> tuple[nn.Module, list[tuple], hk.Likelihood]:
    """A grouped conv net with GroupNorm, BatchNorm and LayerNorm, in eval mode."""

    torch.manual_seed(4)
    model = nn.Sequential(
        nn.Conv2d(2, 4, 3, padding=1),
        nn.GroupNorm(2, 4),
        nn.ReLU(),
        nn.Conv2d(4, 6, 3, padding=1, groups=2),
        nn.BatchNorm2d(6),
        nn.Tanh(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.LayerNorm(6),
        nn.Linear(6, 3),
    )
    batches = [(torch.randn(6, 2, 5, 5, dtype=DT), torch.randint(0, 3, (6,))) for _ in range(2)]

    return model.to(DT).eval(), batches, hk.Categorical()


@pytest.mark.parametrize(
    "case,conv_groups", [*EKFAC_CASES, (norms, "separate"), (norms, "average")]
)
def test_ekfac_vectors_are_in_the_order_of_the_dense_blocks(case, conv_groups):
    """`scale` is the diagonal of the block in EKFAC's basis, so `V^T B V` has it on its diagonal.

    `B` comes from `hk.dense`, not from EKFAC's own layout, so a transposed or permuted
    vector would fail here.
    """

    ekfac = ekfac_of(case, conv_groups)
    model, batches, lik = case()
    dense = hk.dense(model, batches, lik, fisher="exact", layers=list(ekfac)).dense

    low = hk.low_rank(ekfac, 10**6)

    assert len(ekfac) >= 3

    for name, lr in low.items():
        b = dense[name].matrix
        projected = (lr.vectors.T @ b @ lr.vectors).diagonal()
        torch.testing.assert_close(projected, lr.values, rtol=0, atol=1e-12 * b.abs().max())


def test_ties_within_a_layer_go_to_the_earlier_entry():
    eye = torch.eye(2, dtype=DT)
    w = torch.tensor(1.0, dtype=DT)
    block = hk.LayerEKFAC(eye, eye, torch.ones(2, 2, dtype=DT), w)

    low = hk.low_rank({"a": block}, 3)["a"]

    torch.testing.assert_close(low.vectors, torch.eye(4, 3, dtype=DT), rtol=0, atol=0)


def test_selection_sorts_only_each_layers_candidates_in_the_blocks_dtype(monkeypatch):
    """The pool is at most `k` values per layer, not every parameter, and stays float32."""

    ekfac = ekfac_of(conv)
    cast = {
        name: hk.LayerEKFAC(e.qa.float(), e.qg.float(), e.scale.float(), e.total_weight.float())
        for name, e in ekfac.items()
    }
    k = 5
    want = hk.low_rank(cast, k)
    sorted_sizes, sorted_dtypes = [], []
    sort = torch.sort

    def spy(input, *args, **kwargs):
        sorted_sizes.append(input.numel())
        sorted_dtypes.append(input.dtype)
        return sort(input, *args, **kwargs)

    monkeypatch.setattr(torch, "sort", spy)
    low = hk.low_rank(cast, k)

    assert sorted_sizes and max(sorted_sizes) <= len(cast) * k
    assert set(sorted_dtypes) <= {torch.float32, torch.int64}

    for name, lr in low.items():
        assert torch.equal(lr.values, want[name].values)
        assert torch.equal(lr.vectors, want[name].vectors)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("kind", ["dense", "ekfac"])
def test_values_that_are_not_finite_raise_naming_the_layer(kind, bad):
    w = torch.tensor(1.0, dtype=DT)

    if kind == "dense":
        broken = torch.diag(torch.tensor([bad, 1.0], dtype=DT))
        healthy = torch.diag(torch.tensor([5.0, 1.0], dtype=DT))
        blocks = {"a": hk.LayerDense(healthy, w), "b": hk.LayerDense(broken, w)}
    else:
        eye = torch.eye(2, dtype=DT)
        scale = torch.ones(2, 2, dtype=DT)
        blocks = {
            "a": hk.LayerEKFAC(eye, eye, scale, w),
            "b": hk.LayerEKFAC(
                eye, eye, scale.index_put((torch.tensor([0]),), torch.tensor(bad, dtype=DT)), w
            ),
        }

    with pytest.raises(hk.FactorError, match="'b'"):
        hk.low_rank(blocks, 2)


# Arguments ---------------------------------------------------------------------------------


def test_mixed_blocks_raise():
    model, batches, lik = mlp()
    dense = hk.dense(model, batches, lik, fisher="exact").dense
    ekfac = ekfac_of(mlp)

    with pytest.raises(
        hk.ConfigurationError, match="LayerEKFAC.*LayerDense|LayerDense.*LayerEKFAC"
    ):
        hk.low_rank({"0": ekfac["0"], "2": dense["2"]}, 3)


def test_a_result_raises_naming_its_fields():
    model, batches, lik = mlp()
    result = hk.dense(model, batches, lik, fisher="exact")

    with pytest.raises(hk.ArgumentTypeError, match=r"result\.ekfac.*result\.dense"):
        hk.low_rank(result, 3)  # ty: ignore[invalid-argument-type]


def test_other_blocks_raise():
    model, batches, lik = mlp()
    kron = hk.kfac(model, batches, lik).kron

    with pytest.raises(hk.ArgumentTypeError, match="LayerKron"):
        hk.low_rank(kron, 3)  # ty: ignore[invalid-argument-type]


def test_empty_blocks_raise():
    model, batches, lik = mlp()
    result = hk.kfac(model, batches, lik)

    with pytest.raises(hk.ConfigurationError, match="no blocks"):
        hk.low_rank(result.ekfac, 3)


@pytest.mark.parametrize("k", [0, -1])
def test_k_must_be_positive(k):
    ekfac = ekfac_of(mlp)

    with pytest.raises(hk.ConfigurationError, match="k"):
        hk.low_rank(ekfac, k)


@pytest.mark.parametrize("k", [2.0, True])
def test_k_must_be_an_int(k):
    ekfac = ekfac_of(mlp)

    with pytest.raises(hk.ArgumentTypeError, match="k"):
        hk.low_rank(ekfac, k)  # ty: ignore[invalid-argument-type]


def test_layer_low_rank_does_not_add():
    lr = hk.LayerLowRank(torch.eye(3, 1), torch.ones(1), torch.tensor(1.0))

    with pytest.raises(TypeError):
        lr + lr  # ty: ignore[unsupported-operator]


def _layer(model: nn.Module, name: str, groups: int) -> hk.Layer:
    module = model.get_submodule(name)

    return hk.Layer(
        name=name,
        module=module,
        weight_shape=tuple(module.weight.shape),
        d_in=module.weight[0].numel(),
        d_out=module.weight.shape[0],
        groups=groups,
        has_bias=module.bias is not None,
        dtype=DT,
        device=torch.device("cpu"),
    )
