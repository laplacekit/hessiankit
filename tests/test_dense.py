"""Dense blocks: `hk.Dense`, `LayerDense`, `Result.dense` and the front door `hk.dense`."""

from dataclasses import dataclass, field

import nets
import pytest
import torch
from reference import cauchy
from torch import nn
from use_cases import UseCase

import hessiankit as hk
import hessiankit.defaults
from hessiankit.testing import check_reduction, dense_ggn, matrix_order

DT = torch.float64


CASES = {**nets.CASES, "conv": lambda: nets.conv(norms=True)}


def in_matrix_order(block: torch.Tensor, layer: hk.Layer) -> torch.Tensor:
    p = matrix_order(layer)

    return block[p][:, p]


def dense_blocks(case: UseCase, fisher: str = "exact") -> dict[str, torch.Tensor]:
    """The dense GGN block of each layer summed over the batches, in matrix order."""

    lik = case.likelihood
    forward = case.forward
    layers = list(hk.plan(case.model, case.batches[0], lik, **case.kwargs()).layers)
    total: dict[str, torch.Tensor] = {}

    for batch in case.batches:
        x, y, w = (*batch, None)[:3]

        def factors(f, y=y):
            return lik.factors(f, y, fisher=fisher)

        blocks = dense_ggn(case.model, None, x, factors, layers=layers, forward=forward, weights=w)

        for name, b in blocks.items():
            total[name] = total.get(name, 0) + in_matrix_order(b, nets.layer_of(case.model, name))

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
        **case.kwargs(),
    )


@pytest.mark.parametrize("name", list(CASES))
def test_chunks_give_the_same_blocks(name):
    case = CASES[name]()
    whole = hk.estimate(
        case.model, case.batches, case.likelihood, {"d": hk.Dense()}, **case.kwargs()
    )
    chunked = hk.estimate(
        case.model, case.batches, case.likelihood, {"d": hk.Dense(chunk_bytes=1)}, **case.kwargs()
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
    case = CASES["conv"]()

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
    result = hk.dense(case.model, case.batches, case.likelihood, fisher="exact", **case.kwargs())
    blocks = dense_blocks(case)
    diagonal = hk.diagonal(
        case.model, case.batches, case.likelihood, fisher="exact", **case.kwargs()
    )

    assert set(result.dense) == set(blocks) == set(diagonal.diagonal)
    assert (result.fisher, result.mc_samples, result.form) == ("exact", None, None)
    assert result.diagonal == {} and result.kron == {} and result.extra == {}

    for layer, block in blocks.items():
        d = result.dense[layer]
        p = matrix_order(nets.layer_of(case.model, layer))

        assert d.matrix.dtype == DT
        assert d.matrix.shape == (p.numel(), p.numel())
        torch.testing.assert_close(d.matrix, block, rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(
            d.matrix.diagonal(), diagonal.diagonal[layer].flat()[p], rtol=1e-10, atol=1e-12
        )
        torch.testing.assert_close(d.total_weight, diagonal.diagonal[layer].total_weight)


def test_a_grouped_conv_keeps_the_blocks_between_groups():
    case = CASES["conv"]()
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
    result = hk.dense(case.model, case.batches, case.likelihood, fisher=fisher, **case.kwargs())
    diagonal = hk.diagonal(
        case.model, case.batches, case.likelihood, fisher=fisher, **case.kwargs()
    )

    assert result.fisher == fisher
    assert result.mc_samples == (32 if fisher == "mc" else None)
    assert hk.MC_SAMPLES["dense"] == hk.MC_SAMPLES["diagonal"] == 32

    for layer, d in result.dense.items():
        p = matrix_order(nets.layer_of(case.model, layer))
        torch.testing.assert_close(
            d.matrix.diagonal(), diagonal.diagonal[layer].flat()[p], rtol=1e-10, atol=1e-12
        )


def test_empirical_is_the_outer_product_of_the_gradients():
    case = nets.mlp()
    result = hk.dense(case.model, case.batches, case.likelihood, fisher="empirical")
    blocks = dense_blocks(case, fisher="empirical")

    for layer, block in blocks.items():
        torch.testing.assert_close(result.dense[layer].matrix, block, rtol=1e-10, atol=1e-12)


def test_mc_with_a_given_generator_and_samples():
    case = nets.mlp()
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
        p = matrix_order(nets.layer_of(case.model, layer))
        torch.testing.assert_close(d.matrix.diagonal(), diagonal.diagonal[layer].flat()[p])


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
        want = in_matrix_order(block, nets.layer_of(model, layer))
        torch.testing.assert_close(result.dense[layer].matrix, want, rtol=1e-10, atol=1e-12)

    # Indefinite: some eigenvalue of the output layer's block is negative.
    assert torch.linalg.eigvalsh(result.dense["2"].matrix).min() < -1e-6


def test_layers_picks_the_blocks():
    case = nets.mlp()
    result = hk.dense(case.model, case.batches, case.likelihood, layers=["4"])

    assert list(result.dense) == ["4"]
    assert "0.weight" in result.uncovered


def test_create_graph_gives_a_differentiable_block():
    case = nets.mlp()
    x, y, w = case.batches[0]
    result = hk.dense(case.model, [(x, y, w)], case.likelihood, create_graph=True)
    matrix = result.dense["4"].matrix

    assert matrix.requires_grad

    (grad,) = torch.autograd.grad(matrix.trace(), [case.model[4].weight])
    assert grad.abs().sum() > 0


def test_dense_takes_no_form():
    case = nets.mlp()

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
    case = nets.mlp()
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
    case = nets.mlp()
    monkeypatch.setattr(hessiankit.defaults, "DENSE_MAX_ENTRIES", 1000)

    for p in case.model[0].parameters():
        p.requires_grad_(False)

    assert set(hk.dense(case.model, case.batches, case.likelihood).dense) == {"2", "4"}


# Plan --------------------------------------------------------------------------------------


def test_plan_dense_prints_the_memory():
    case = CASES["conv"]()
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
    case = nets.tokens()
    p = hk.plan(
        case.model, case.batches[0], case.likelihood, method="dense", fisher="mc", **case.kwargs()
    )

    assert p.mc_samples == 32


def test_plan_dense_notes_a_model_too_big():
    model = big()
    batch = (torch.randn(4, 10, dtype=DT), torch.randint(0, 4, (4,)))
    text = str(hk.plan(model, batch, hk.Categorical(), method="dense"))

    assert "hk.dense refuses" in text


def test_plan_dense_takes_no_form():
    case = nets.mlp()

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
    case = nets.mlp()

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
    case = nets.mlp()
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
