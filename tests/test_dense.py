"""Dense blocks: `hk.Dense`, `LayerDense`, `Result.dense` and the front door `hk.dense`."""

from dataclasses import dataclass, field

import pytest
import torch
from torch import nn

import hessiankit as hk
import hessiankit.defaults
from hessiankit.testing import check_reduction, dense_ggn, matrix_order

DT = torch.float64


# Models ----------------------------------------------------------------------------------


@dataclass
class Case:
    model: nn.Module
    batches: list[tuple]
    likelihood: hk.Likelihood
    kwargs: dict = field(default_factory=dict)


def mlp() -> Case:
    """An MLP with example weights, two of them 0."""

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(6, 5), nn.Tanh(), nn.Linear(5, 4), nn.Tanh(), nn.Linear(4, 3))
    batches = []

    for _ in range(3):
        w = torch.rand(8, dtype=DT) * 2
        w[:2] = 0
        batches.append((torch.randn(8, 6, dtype=DT), torch.randint(0, 3, (8,)), w))

    return Case(model.to(DT).eval(), batches, hk.Categorical())


def batchnorm(c: int) -> nn.BatchNorm2d:
    """A BatchNorm with random running statistics and affine parameters."""

    module = nn.BatchNorm2d(c)
    module.running_mean.copy_(torch.randn(c))
    module.running_var.copy_(torch.rand(c) + 0.5)
    nn.init.normal_(module.weight)
    nn.init.normal_(module.bias)

    return module


def conv() -> Case:
    """A conv net with norms and a grouped convolution (2 groups), pooled into a head."""

    torch.manual_seed(1)
    model = nn.Sequential(
        nn.Conv2d(2, 4, 3, padding=1),
        nn.GroupNorm(2, 4),
        nn.ReLU(),
        nn.Conv2d(4, 6, 3, padding=1, groups=2),
        batchnorm(6),
        nn.Tanh(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(6, 3),
    )
    batches = [(torch.randn(6, 2, 5, 5, dtype=DT), torch.randint(0, 3, (6,))) for _ in range(3)]

    return Case(model.to(DT).eval(), batches, hk.Categorical())


def tokens() -> Case:
    """A token-wise MLP over 5 positions with padding, void labels and example weights.

    One example is fully padded. Positions don't interact, so deleting a padded position
    and making its label void give the same GGN.
    """

    torch.manual_seed(2)
    model = nn.Sequential(nn.Linear(4, 6), nn.Tanh(), nn.Linear(6, 3))
    batches = []

    for _ in range(3):
        n, t = 6, 5
        lengths = torch.tensor([5, 3, 1, 4, 0, 2])
        mask = torch.arange(t)[None] < lengths[:, None]
        y = torch.randint(0, 3, (n, t))
        y[~mask] = -100
        y[0, 1] = y[3, 0] = -100  # void labels at kept positions
        w = torch.rand(n, dtype=DT) + 0.5
        batches.append(({"x": torch.randn(n, t, 4, dtype=DT), "mask": mask}, y, w))

    kwargs = {"forward": lambda m, b: m(b["x"]), "position_mask": lambda b: b["mask"]}

    return Case(model.to(DT).eval(), batches, hk.Categorical(ignore_index=-100), kwargs)


CASES = {"mlp": mlp, "conv": conv, "tokens": tokens}


def layer_of(model: nn.Module, name: str) -> hk.Layer:
    """The `Layer` of a module, enough for `matrix_order`."""

    module = model.get_submodule(name)

    return hk.Layer(
        name=name,
        module=module,
        weight_shape=tuple(module.weight.shape),
        d_in=module.weight[0].numel(),
        d_out=module.weight.shape[0],
        groups=1,
        has_bias=module.bias is not None,
        dtype=DT,
        device=torch.device("cpu"),
    )


def in_matrix_order(block: torch.Tensor, layer: hk.Layer) -> torch.Tensor:
    p = matrix_order(layer)

    return block[p][:, p]


def dense_blocks(case: Case, fisher: str = "exact") -> dict[str, torch.Tensor]:
    """The dense GGN block of each layer summed over the batches, in matrix order."""

    lik = case.likelihood
    forward = case.kwargs.get("forward")
    layers = list(hk.plan(case.model, case.batches[0], lik, **case.kwargs).layers)
    total: dict[str, torch.Tensor] = {}

    for batch in case.batches:
        x, y, w = (*batch, None)[:3]

        def factors(f, y=y):
            return lik.factors(f, y, fisher=fisher)

        blocks = dense_ggn(case.model, None, x, factors, layers=layers, forward=forward, weights=w)

        for name, b in blocks.items():
            total[name] = total.get(name, 0) + in_matrix_order(b, layer_of(case.model, name))

    return total


# The reduction against the dense GGN --------------------------------------------------------


@pytest.mark.parametrize("name", list(CASES))
def test_dense_is_the_ggn_block(name):
    case = CASES[name]()

    def reference(block, layer):
        return in_matrix_order(block, layer)

    check_reduction(
        hk.Dense(),
        case.model,
        case.batches[0],
        case.likelihood,
        reference=reference,
        view=lambda s: s.matrix,
        rtol=1e-10,
        **case.kwargs,
    )


@pytest.mark.parametrize("name", list(CASES))
def test_chunks_give_the_same_blocks(name):
    case = CASES[name]()
    whole = hk.estimate(case.model, case.batches, case.likelihood, {"d": hk.Dense()}, **case.kwargs)
    chunked = hk.estimate(
        case.model, case.batches, case.likelihood, {"d": hk.Dense(chunk_bytes=1)}, **case.kwargs
    )

    for layer, state in whole.extra["d"].items():
        torch.testing.assert_close(
            chunked.extra["d"][layer].matrix, state.matrix, rtol=1e-12, atol=0
        )


def test_chunk_bytes_must_be_positive():
    with pytest.raises(hk.ConfigurationError, match="chunk_bytes"):
        hk.Dense(chunk_bytes=0)


@dataclass(frozen=True)
class FirstGroupOnly:
    """Dense blocks that use group 0's inputs for every group, as a slip would."""

    requires = hk.Requirements(signs_allowed=True)
    inner: "hk.Dense" = field(default_factory=lambda: hk.Dense())

    def init(self, layer):
        return self.inner.init(layer)

    def update(self, state, c):
        x = c.x[:, :, :1].expand_as(c.x)

        return self.inner.update(state, hk.Capture(**{**vars(c), "x": x}))

    def merge(self, a, b):
        return a + b


def test_the_reference_catches_a_reduction_that_uses_one_group():
    case = conv()

    with pytest.raises(AssertionError, match="reference.*layer '3'"):
        check_reduction(
            FirstGroupOnly(),
            case.model,
            case.batches[0],
            case.likelihood,
            reference=in_matrix_order,
            view=lambda s: s.matrix,
            layers=["3"],
        )


# The front door ----------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(CASES))
def test_dense_equals_the_dense_ggn_blocks(name):
    case = CASES[name]()
    result = hk.dense(case.model, case.batches, case.likelihood, fisher="exact", **case.kwargs)
    blocks = dense_blocks(case)
    diagonal = hk.diagonal(case.model, case.batches, case.likelihood, fisher="exact", **case.kwargs)

    assert set(result.dense) == set(blocks) == set(diagonal.diagonal)
    assert (result.fisher, result.mc_samples, result.form) == ("exact", None, None)
    assert result.diagonal == {} and result.kron == {} and result.extra == {}

    for layer, block in blocks.items():
        d = result.dense[layer]
        p = matrix_order(layer_of(case.model, layer))

        assert d.matrix.dtype == DT
        assert d.matrix.shape == (p.numel(), p.numel())
        torch.testing.assert_close(d.matrix, block, rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(
            d.matrix.diagonal(), diagonal.diagonal[layer].flat()[p], rtol=1e-10, atol=1e-12
        )
        torch.testing.assert_close(d.total_weight, diagonal.diagonal[layer].total_weight)


def test_a_grouped_conv_keeps_the_blocks_between_groups():
    case = conv()
    result = hk.dense(case.model, case.batches, case.likelihood, fisher="exact")
    matrix = result.dense["3"].matrix
    half = matrix.shape[0] // 2

    # Group 0 holds the first 3 output channels, group 1 the last 3.
    between = matrix[:half, half:]

    assert between.abs().max() > 1e-3 * matrix.abs().max()


@pytest.mark.parametrize("fisher", ["mc", "empirical"])
@pytest.mark.parametrize("name", list(CASES))
def test_mc_and_empirical_diagonals_are_the_diagonals(name, fisher):
    case = CASES[name]()
    result = hk.dense(case.model, case.batches, case.likelihood, fisher=fisher, **case.kwargs)
    diagonal = hk.diagonal(case.model, case.batches, case.likelihood, fisher=fisher, **case.kwargs)

    assert result.fisher == fisher
    assert result.mc_samples == (32 if fisher == "mc" else None)
    assert hk.MC_SAMPLES["dense"] == hk.MC_SAMPLES["diagonal"] == 32

    for layer, d in result.dense.items():
        p = matrix_order(layer_of(case.model, layer))
        torch.testing.assert_close(
            d.matrix.diagonal(), diagonal.diagonal[layer].flat()[p], rtol=1e-10, atol=1e-12
        )


def test_empirical_is_the_outer_product_of_the_gradients():
    case = mlp()
    result = hk.dense(case.model, case.batches, case.likelihood, fisher="empirical")
    blocks = dense_blocks(case, fisher="empirical")

    for layer, block in blocks.items():
        torch.testing.assert_close(result.dense[layer].matrix, block, rtol=1e-10, atol=1e-12)


def test_mc_with_a_given_generator_and_samples():
    case = mlp()
    result = hk.dense(
        case.model,
        case.batches,
        case.likelihood,
        fisher="mc",
        mc_samples=3,
        generator=torch.Generator().manual_seed(4),
    )
    diagonal = hk.diagonal(
        case.model,
        case.batches,
        case.likelihood,
        fisher="mc",
        mc_samples=3,
        generator=torch.Generator().manual_seed(4),
    )

    assert result.mc_samples == 3

    for layer, d in result.dense.items():
        p = matrix_order(layer_of(case.model, layer))
        torch.testing.assert_close(d.matrix.diagonal(), diagonal.diagonal[layer].flat()[p])


def cauchy(f, y):
    return torch.log1p((y - f) ** 2).sum()


def test_signed_factors_of_a_loss_that_isnt_convex():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 6), nn.Tanh(), nn.Linear(6, 3)).to(DT).eval()
    x = torch.randn(8, 4, dtype=DT)
    y = model(x).detach() + 3 * torch.randn(8, 3, dtype=DT)
    lik = hk.FromLoss(cauchy)

    assert bool((lik.factors(model(x).detach(), y, fisher="exact").signs < 0).any())

    result = hk.dense(model, [(x, y)], lik, fisher="exact")
    blocks = dense_ggn(
        model, None, x, lambda f: lik.factors(f, y, fisher="exact"), layers=["0", "2"]
    )

    for layer, block in blocks.items():
        want = in_matrix_order(block, layer_of(model, layer))
        torch.testing.assert_close(result.dense[layer].matrix, want, rtol=1e-10, atol=1e-12)

    # Indefinite: some eigenvalue of the output layer's block is negative.
    assert torch.linalg.eigvalsh(result.dense["2"].matrix).min() < -1e-6


def test_layers_picks_the_blocks():
    case = mlp()
    result = hk.dense(case.model, case.batches, case.likelihood, layers=["4"])

    assert list(result.dense) == ["4"]
    assert "0.weight" in result.uncovered


def test_a_float32_model_with_float64_sums():
    case = mlp()
    want = hk.dense(case.model, case.batches, case.likelihood, fisher="exact")
    model32 = case.model.to(torch.float32)
    batches = [(x.float(), y, w.float()) for x, y, w in case.batches]
    got = hk.dense(model32, batches, case.likelihood, fisher="exact")

    for name, d in want.dense.items():
        assert got.dense[name].matrix.dtype == DT
        torch.testing.assert_close(got.dense[name].matrix, d.matrix, rtol=1e-4, atol=1e-6)


def test_compute_sums_a_bfloat16_model_in_float32():
    case = mlp()
    model = case.model.to(torch.bfloat16)
    x = case.batches[0][0].to(torch.bfloat16)
    result = hk.compute(
        model,
        None,
        x,
        lambda f: hk.categorical(f, kind="exact"),
        layers=["0", "2", "4"],
        reductions={"dense": hk.Dense()},
    )

    for d in result.dense.values():
        assert d.matrix.dtype == torch.float32
        assert d.total_weight.dtype == torch.float32


def test_create_graph_gives_a_differentiable_block():
    case = mlp()
    x, y, w = case.batches[0]
    result = hk.dense(case.model, [(x, y, w)], case.likelihood, create_graph=True)
    matrix = result.dense["4"].matrix

    assert matrix.requires_grad

    (grad,) = torch.autograd.grad(matrix.trace(), [case.model[4].weight])
    assert grad.abs().sum() > 0


def test_dense_warns_in_training_mode():
    case = mlp()
    case.model.train()

    with pytest.warns(hk.HessiankitWarning, match="training mode"):
        hk.dense(case.model, case.batches, case.likelihood)


def test_dense_takes_no_form():
    case = mlp()

    with pytest.raises(TypeError):
        hk.dense(case.model, case.batches, case.likelihood, form="expand")


# The size guard ----------------------------------------------------------------------------


def big() -> nn.Module:
    return nn.Sequential(nn.Linear(10, 3000), nn.ReLU(), nn.Linear(3000, 4)).to(DT).eval()


def test_the_guard_raises_before_any_forward_naming_each_layers_size():
    model = big()
    calls = []
    handle = model.register_forward_hook(lambda *a: calls.append(1))
    batches = [(torch.randn(4, 10, dtype=DT), torch.randint(0, 4, (4,)))]

    assert hessiankit.defaults.DENSE_MAX_ENTRIES == hk.DENSE_MAX_ENTRIES == 2**27

    try:
        with pytest.raises(hk.ConfigurationError) as info:
            hk.dense(model, batches, hk.Categorical())
    finally:
        handle.remove()

    message = str(info.value)

    assert calls == []
    assert "'0': 33000" in message and "'2': 12004" in message
    assert "DENSE_MAX_ENTRIES" in message
    assert "layers=" in message and "hk.estimate" in message and "hk.Dense" in message


def test_the_guard_counts_given_layers_only(monkeypatch):
    case = mlp()
    # Layer "4" has 15 parameters, so 225 entries; layer "0" has 35, so 1225.
    monkeypatch.setattr(hessiankit.defaults, "DENSE_MAX_ENTRIES", 1000)

    with pytest.raises(hk.ConfigurationError, match="'0': 35"):
        hk.dense(case.model, case.batches, case.likelihood)

    assert list(hk.dense(case.model, case.batches, case.likelihood, layers=["4"]).dense) == ["4"]

    # hk.estimate with hk.Dense goes past the limit.
    result = hk.estimate(case.model, case.batches, case.likelihood, {"dense": hk.Dense()})
    assert set(result.dense) == {"0", "2", "4"}


def test_the_guard_names_the_total_and_the_largest_layers_only(monkeypatch):
    # Seven layers of 4 to 36 parameters; the message shows the three largest.
    widths = [1, 2, 3, 4, 5, 6, 5, 4]
    model = (
        nn.Sequential(*[nn.Linear(a, b) for a, b in zip(widths, widths[1:], strict=False)])
        .to(DT)
        .eval()
    )
    batches = [(torch.randn(4, 1, dtype=DT), torch.randn(4, 4, dtype=DT))]
    sizes = {str(i): m.weight.numel() + m.bias.numel() for i, m in enumerate(model)}
    monkeypatch.setattr(hessiankit.defaults, "DENSE_MAX_ENTRIES", 10)

    for layers in (None, list(sizes)):
        with pytest.raises(hk.ConfigurationError) as info:
            hk.dense(model, batches, hk.Gaussian(), layers=layers)

        message = str(info.value)
        largest = sorted(sizes.items(), key=lambda kv: -kv[1])
        shown = ", ".join(f"{name!r}: {p}" for name, p in largest[:3])

        assert f"{sum(p**2 for p in sizes.values()):,} entries" in message
        assert shown in message
        assert f"and {len(sizes) - 3} more" in message
        assert all(f"{name!r}: {p}" not in message for name, p in largest[3:])

    assert "the default's layers" not in message


def test_the_guard_says_the_default_may_take_fewer_layers():
    model = big()
    batches = [(torch.randn(4, 10, dtype=DT), torch.randint(0, 4, (4,)))]

    with pytest.raises(hk.ConfigurationError) as info:
        hk.dense(model, batches, hk.Categorical())

    message = str(info.value)

    assert "the default's layers" not in message
    assert "without a forward pass" in message


def test_the_guard_leaves_out_frozen_layers(monkeypatch):
    case = mlp()
    monkeypatch.setattr(hessiankit.defaults, "DENSE_MAX_ENTRIES", 1000)

    for p in case.model[0].parameters():
        p.requires_grad_(False)

    assert set(hk.dense(case.model, case.batches, case.likelihood).dense) == {"2", "4"}


# Plan --------------------------------------------------------------------------------------


def test_plan_dense_prints_the_memory():
    case = conv()
    p = hk.plan(case.model, case.batches[0], case.likelihood, method="dense")
    result = hk.dense(case.model, case.batches[:1], case.likelihood)
    text = str(p)

    assert p.method == "dense" and p.form is None
    assert p.mc_samples is None and p.fisher == "exact"
    assert p.memory == sum(
        d.matrix.numel() * d.matrix.element_size() for d in result.dense.values()
    )
    assert "memory:" in text and "DENSE_MAX_ENTRIES" in text
    assert "A " not in text.splitlines()[1]


def test_plan_dense_takes_the_diagonals_samples():
    case = tokens()
    p = hk.plan(
        case.model, case.batches[0], case.likelihood, method="dense", fisher="mc", **case.kwargs
    )

    assert p.mc_samples == 32


def test_plan_dense_notes_a_model_too_big():
    model = big()
    batch = (torch.randn(4, 10, dtype=DT), torch.randint(0, 4, (4,)))
    text = str(hk.plan(model, batch, hk.Categorical(), method="dense"))

    assert "hk.dense refuses" in text


def test_plan_dense_takes_no_form():
    case = mlp()

    with pytest.raises(hk.ConfigurationError, match="form"):
        hk.plan(case.model, case.batches[0], case.likelihood, method="dense", form="expand")


# The result types --------------------------------------------------------------------------


def test_layer_dense_adds():
    a = hk.LayerDense(torch.ones(3, 3, dtype=DT), torch.tensor(2.0, dtype=DT))
    b = hk.LayerDense(2 * torch.ones(3, 3, dtype=DT), torch.tensor(1.0, dtype=DT))

    s = a + b

    torch.testing.assert_close(s.matrix, 3 * torch.ones(3, 3, dtype=DT))
    assert s.total_weight.item() == 3.0


def test_layer_dense_of_another_size_raises():
    a = hk.LayerDense(torch.ones(3, 3, dtype=DT), torch.tensor(1.0, dtype=DT))
    b = hk.LayerDense(torch.ones(4, 4, dtype=DT), torch.tensor(1.0, dtype=DT))

    with pytest.raises(hk.FactorError, match="matrix"):
        a + b


def test_results_add_their_dense_blocks():
    case = mlp()

    def one(batch):
        x, _, w = batch

        return hk.compute(
            case.model,
            None,
            x,
            lambda f: hk.categorical(f, kind="exact"),
            layers=["0", "2", "4"],
            weights=w,
            reductions={"dense": hk.Dense()},
        )

    parts = [one(b) for b in case.batches]
    total = parts[0] + parts[1] + parts[2]

    assert set(total.dense) == {"0", "2", "4"} and total.extra == {}

    for name in total.dense:
        torch.testing.assert_close(
            total.dense[name].matrix, sum(p.dense[name].matrix for p in parts)
        )

    assert (hk.Result() + parts[0]).dense.keys() == parts[0].dense.keys()


def test_the_name_dense_takes_a_dense():
    case = mlp()
    x, _, _ = case.batches[0]

    with pytest.raises(hk.ConfigurationError, match=r"reductions\['dense'\] must be hk.Dense"):
        hk.compute(
            case.model,
            None,
            x,
            lambda f: hk.categorical(f, kind="exact"),
            layers=["0"],
            reductions={"dense": hk.Diagonal()},
        )
