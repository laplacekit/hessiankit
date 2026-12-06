"""EKFAC: `hk.EKFAC`, `LayerEKFAC`, `Result.ekfac` and the two-pass front door `hk.ekfac`."""

import warnings
from dataclasses import dataclass, field

import pytest
import torch
from curvlinops import EKFACLinearOperator
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import hessiankit as hk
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


def conv() -> Case:
    """A conv net with a grouped convolution (2 groups), average-pooled into a head."""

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


def kron_of(case: Case, batches=None, conv_groups: hk.ConvGroups = "separate"):
    """KFAC's factors on the batches, for the bases."""

    batches = case.batches if batches is None else batches

    if conv_groups == "separate":
        return hk.kfac(case.model, batches, case.likelihood, **case.kwargs).kron

    kfac = hk.KFAC(conv_groups=conv_groups)

    return hk.estimate(case.model, batches, case.likelihood, {"kron": kfac}, **case.kwargs).kron


def basis(qa: torch.Tensor, qg: torch.Tensor) -> torch.Tensor:
    """`Q_G ⊗ Q_A`, block-diagonal over the groups for stacked bases, in matrix order."""

    if qa.dim() == 2:
        return torch.kron(qg, qa)

    return torch.block_diag(*[torch.kron(g, a) for g, a in zip(qg, qa, strict=True)])


def eigenbasis_diagonal(ekfac: hk.EKFAC):
    """`reference(block, layer)`: the diagonal of `Q^T B Q`, `B` in matrix order."""

    def reference(block, layer):
        p = matrix_order(layer)
        q = basis(ekfac.qa[layer.name], ekfac.qg[layer.name]).to(block)

        return (q.T @ block[p][:, p] @ q).diagonal()

    return reference


def flat_scale(state: hk.LayerEKFAC) -> torch.Tensor:
    return state.scale.reshape(-1)


# The reduction against the dense GGN --------------------------------------------------------


CHECKS = [("mlp", "separate"), ("conv", "separate"), ("conv", "average"), ("tokens", "separate")]


@pytest.mark.parametrize("name,conv_groups", CHECKS)
def test_scale_is_the_ggn_diagonal_in_the_kfac_eigenbasis(name, conv_groups):
    case = CASES[name]()
    batch = case.batches[0]
    reduction = hk.EKFAC.from_kfac(kron_of(case, [batch], conv_groups))

    if name == "conv":
        grouped = reduction.qa["2"]
        assert grouped.dim() == (3 if conv_groups == "separate" else 2)

    check_reduction(
        reduction,
        case.model,
        batch,
        case.likelihood,
        reference=eigenbasis_diagonal(reduction),
        view=flat_scale,
        rtol=1e-10,
        **case.kwargs,
    )


@pytest.mark.parametrize("name,conv_groups", CHECKS)
def test_trace_is_exact(name, conv_groups):
    case = CASES[name]()
    batch = case.batches[1]
    reduction = hk.EKFAC.from_kfac(kron_of(case, [case.batches[0]], conv_groups))

    check_reduction(
        reduction,
        case.model,
        batch,
        case.likelihood,
        reference=lambda block, layer: block.trace(),
        view=lambda s: s.scale.sum(),
        rtol=1e-10,
        **case.kwargs,
    )


@dataclass(frozen=True)
class FirstGroupOnly:
    """EKFAC that uses group 0's inputs for every group, as a slip would."""

    inner: hk.EKFAC
    requires = hk.Requirements(signs_allowed=True)

    def init(self, layer):
        return self.inner.init(layer)

    def update(self, state, c):
        x = c.x[:, :, :1].expand_as(c.x)

        return self.inner.update(state, hk.Capture(**{**vars(c), "x": x}))

    def merge(self, a, b):
        return a + b


def test_the_reference_catches_a_reduction_that_uses_one_group():
    case = conv()
    batch = case.batches[0]
    reduction = hk.EKFAC.from_kfac(kron_of(case, [batch]))

    with pytest.raises(AssertionError, match="reference.*layer '2'"):
        check_reduction(
            FirstGroupOnly(reduction),
            case.model,
            batch,
            case.likelihood,
            reference=eigenbasis_diagonal(reduction),
            view=flat_scale,
            layers=["2"],
        )


def test_scale_is_the_diagonal_in_any_orthonormal_basis():
    case = mlp()
    torch.manual_seed(5)
    qa = {n: torch.linalg.qr(torch.randn(k, k, dtype=DT))[0] for n, k in (("0", 7), ("4", 5))}
    qg = {n: torch.linalg.qr(torch.randn(k, k, dtype=DT))[0] for n, k in (("0", 5), ("4", 3))}
    reduction = hk.EKFAC(qa, qg)

    check_reduction(
        reduction,
        case.model,
        case.batches[0],
        case.likelihood,
        reference=eigenbasis_diagonal(reduction),
        view=flat_scale,
        layers=["0", "4"],
        rtol=1e-10,
    )


# The front door ----------------------------------------------------------------------------


def dense_blocks(case: Case) -> dict[str, torch.Tensor]:
    """The dense GGN block of each layer summed over the batches, in matrix order."""

    lik = case.likelihood
    forward = case.kwargs.get("forward")
    layers = list(hk.plan(case.model, case.batches[0], lik, **case.kwargs).layers)
    total: dict[str, torch.Tensor] = {}

    for batch in case.batches:
        x, y, w = (*batch, None)[:3]

        def factors(f, y=y):
            return lik.factors(f, y, fisher="exact")

        blocks = dense_ggn(case.model, None, x, factors, layers=layers, forward=forward, weights=w)

        for name, b in blocks.items():
            total[name] = total.get(name, 0) + b

    return total


def layer_of(model: nn.Module, name: str, groups: int) -> hk.Layer:
    module = model.get_submodule(name)
    d_out = module.weight.shape[0]

    return hk.Layer(
        name=name,
        module=module,
        weight_shape=tuple(module.weight.shape),
        d_in=module.weight[0].numel(),
        d_out=d_out,
        groups=groups,
        has_bias=module.bias is not None,
        dtype=DT,
        device=torch.device("cpu"),
    )


def kfac_matrix(k: hk.LayerKron) -> torch.Tensor:
    """KFAC's approximation of the summed block, `(G ⊗ A) / W`, in matrix order."""

    if k.a.dim() == 2:
        return torch.kron(k.g, k.a) / k.total_weight

    return torch.block_diag(*[torch.kron(g, a) for g, a in zip(k.g, k.a, strict=True)]) / (
        k.total_weight
    )


def ekfac_matrix(e: hk.LayerEKFAC) -> torch.Tensor:
    q = basis(e.qa, e.qg)

    return q @ torch.diag(e.scale.reshape(-1)) @ q.T


def relative(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.linalg.norm(a - b) / torch.linalg.norm(b))


@pytest.mark.parametrize("name", ["mlp", "conv", "tokens"])
def test_ekfac_fits_the_dense_block_at_least_as_well_as_kfac(name):
    case = CASES[name]()
    result = hk.ekfac(case.model, case.batches, case.likelihood, fisher="exact", **case.kwargs)
    blocks = dense_blocks(case)

    assert set(result.ekfac) == set(result.kron) == set(blocks)

    for layer, block in blocks.items():
        e, k = result.ekfac[layer], result.kron[layer]
        groups = 1 if e.qa.dim() == 2 else e.qa.shape[0]
        p = matrix_order(layer_of(case.model, layer, groups))
        b = block[p][:, p]
        q = basis(e.qa, e.qg)

        torch.testing.assert_close(
            e.scale.reshape(-1), (q.T @ b @ q).diagonal(), rtol=1e-10, atol=1e-12
        )
        torch.testing.assert_close(e.scale.sum(), b.trace(), rtol=1e-10, atol=0)
        torch.testing.assert_close(e.total_weight, k.total_weight)

        err_ekfac, err_kfac = relative(ekfac_matrix(e), b), relative(kfac_matrix(k), b)
        trace_kfac = float(kfac_matrix(k).trace() / b.trace())
        print(
            f"{name} {layer} ({k.form}): trace KFAC/exact {trace_kfac:.3f}, EKFAC 1.000; "
            f"error KFAC {err_kfac:.3f}, EKFAC {err_ekfac:.3f}"
        )

        assert err_ekfac <= err_kfac + 1e-12


def by_hand(case: Case, generator=None, mc_samples=None, fisher="auto"):
    """The two passes, run by hand with the same choices."""

    mc = 32 if mc_samples is None and fisher not in ("exact", "empirical") else mc_samples
    state = None if generator is None else generator.get_state()
    first = hk.kfac(
        case.model,
        case.batches,
        case.likelihood,
        fisher=fisher,
        mc_samples=mc,
        generator=generator,
        **case.kwargs,
    )

    if generator is not None:
        generator.set_state(state)

    second = hk.estimate(
        case.model,
        case.batches,
        case.likelihood,
        {"ekfac": hk.EKFAC.from_kfac(first.kron)},
        layers=list(first.kron),
        fisher=first.fisher,
        mc_samples=first.mc_samples,
        generator=generator,
        **case.kwargs,
    )

    return first, second


def same_ekfac(a: hk.LayerEKFAC, b: hk.LayerEKFAC) -> None:
    for got, want in (
        (a.qa, b.qa),
        (a.qg, b.qg),
        (a.scale, b.scale),
        (a.total_weight, b.total_weight),
    ):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("fisher", ["exact", "mc"])
def test_ekfac_equals_the_two_passes_by_hand(fisher):
    case = conv()
    first, second = by_hand(case, fisher=fisher)
    result = hk.ekfac(case.model, case.batches, case.likelihood, fisher=fisher)

    assert (result.fisher, result.mc_samples, result.form) == (
        first.fisher,
        first.mc_samples,
        first.form,
    )
    assert result.mc_samples == (32 if fisher == "mc" else None)
    assert dict(result.uncovered) == dict(first.uncovered)
    assert result.extra == {} and result.diagonal == {}

    for name, k in first.kron.items():
        torch.testing.assert_close(result.kron[name].a, k.a, rtol=0, atol=0)
        torch.testing.assert_close(result.kron[name].g, k.g, rtol=0, atol=0)
        assert result.kron[name].form == k.form
        same_ekfac(result.ekfac[name], second.ekfac[name])


def test_ekfac_takes_kfac_forms_and_the_mc_default():
    case = tokens()
    lik = case.likelihood
    form = {"0": "reduce"}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", hk.HessiankitWarning)
        result = hk.ekfac(case.model, case.batches, lik, fisher="mc", form=form, **case.kwargs)
        want = hk.kfac(
            case.model, case.batches, lik, fisher="mc", mc_samples=32, form=form, **case.kwargs
        )

    assert hk.MC_SAMPLES["ekfac"] == 32
    assert result.mc_samples == 32
    assert result.kron["0"].form == "reduce" and result.kron["2"].form == "expand"

    for name, k in want.kron.items():
        torch.testing.assert_close(result.kron[name].g, k.g, rtol=0, atol=0)


@dataclass(frozen=True)
class Recording:
    """A likelihood that records the output factors it gives."""

    inner: hk.Likelihood
    seen: list = field(default_factory=list)

    def event_axes(self, f, /):
        return self.inner.event_axes(f)

    def output_mask(self, f, targets, /):
        return self.inner.output_mask(f, targets)

    def factors(self, f, targets, /, **kw):
        fac = self.inner.factors(f, targets, **kw)
        self.seen.append(fac.vectors.clone())

        return fac

    def fishers(self):
        return self.inner.fishers()


@pytest.mark.parametrize("given", [False, True])
def test_both_passes_see_the_same_draws(given):
    case = mlp()
    lik = Recording(case.likelihood)
    generator = torch.Generator().manual_seed(7) if given else None

    hk.ekfac(case.model, case.batches, lik, fisher="mc", generator=generator)

    assert len(lik.seen) == 2 * len(case.batches)
    first, second = lik.seen[: len(case.batches)], lik.seen[len(case.batches) :]

    for a, b in zip(first, second, strict=True):
        assert torch.equal(a, b)

    # The draws are those of kfac with the same generator: seeded 0, or the one given.
    lik.seen.clear()
    again = None if generator is None else torch.Generator().manual_seed(7)
    hk.kfac(case.model, case.batches, lik, fisher="mc", mc_samples=32, generator=again)

    for a, b in zip(first, lik.seen, strict=True):
        assert torch.equal(a, b)


def test_mc_trace_is_that_of_the_mc_diagonal():
    case = mlp()
    result = hk.ekfac(case.model, case.batches, case.likelihood, fisher="mc")
    diagonal = hk.diagonal(case.model, case.batches, case.likelihood, fisher="mc", mc_samples=32)

    for name, e in result.ekfac.items():
        torch.testing.assert_close(
            e.scale.sum(), diagonal.diagonal[name].flat().sum(), rtol=1e-10, atol=0
        )


def test_given_generator_matches_by_hand():
    case = tokens()
    result = hk.ekfac(
        case.model,
        case.batches,
        case.likelihood,
        fisher="mc",
        generator=torch.Generator().manual_seed(3),
        **case.kwargs,
    )
    _, second = by_hand(case, generator=torch.Generator().manual_seed(3), fisher="mc")

    for name, e in second.ekfac.items():
        same_ekfac(result.ekfac[name], e)


def test_a_shuffling_loader_gives_the_same_exact_result():
    case = mlp()
    xs = torch.cat([b[0] for b in case.batches])
    ys = torch.cat([b[1] for b in case.batches])
    ordered = DataLoader(TensorDataset(xs, ys), batch_size=5)
    shuffled = DataLoader(TensorDataset(xs, ys), batch_size=5, shuffle=True)

    want = hk.ekfac(case.model, ordered, case.likelihood, fisher="exact")
    torch.manual_seed(0)
    got = hk.ekfac(case.model, shuffled, case.likelihood, fisher="exact")

    for name, e in want.ekfac.items():
        torch.testing.assert_close(got.ekfac[name].scale, e.scale, rtol=1e-10, atol=1e-12)


def test_a_float32_model_with_float64_sums():
    case = mlp()
    want = hk.ekfac(case.model, case.batches, case.likelihood, fisher="exact")
    model32 = case.model.to(torch.float32)
    batches = [(x.float(), y, w.float()) for x, y, w in case.batches]
    got = hk.ekfac(model32, batches, case.likelihood, fisher="exact")

    for name, e in want.ekfac.items():
        assert got.ekfac[name].scale.dtype == DT
        assert got.ekfac[name].qa.dtype == DT
        torch.testing.assert_close(got.ekfac[name].scale, e.scale, rtol=1e-4, atol=1e-6)


def test_iterator_batches_raise_before_any_forward():
    case = mlp()
    calls = []
    handle = case.model.register_forward_hook(lambda *a: calls.append(1))

    try:
        with pytest.raises(hk.ConfigurationError, match="list or a DataLoader"):
            hk.ekfac(case.model, iter(case.batches), case.likelihood)

        with pytest.raises(hk.ConfigurationError, match="two passes"):
            hk.ekfac(case.model, (b for b in case.batches), case.likelihood)
    finally:
        handle.remove()

    assert calls == []


def test_a_reiterable_is_iterated_once_per_pass():
    case = mlp()

    class Counting:
        def __init__(self, batches):
            self.batches = batches
            self.calls = 0

        def __iter__(self):
            self.calls += 1
            return iter(self.batches)

    batches = Counting(case.batches)
    hk.ekfac(case.model, batches, case.likelihood)

    assert batches.calls == 2


def test_ekfac_takes_no_create_graph():
    case = mlp()

    with pytest.raises(TypeError):
        hk.ekfac(case.model, case.batches, case.likelihood, create_graph=True)


def test_ekfac_warns_once_in_training_mode():
    case = mlp()
    case.model.train()

    with pytest.warns(hk.HessiankitWarning, match="training mode") as record:
        hk.ekfac(case.model, case.batches, case.likelihood)

    assert sum("training mode" in str(w.message) for w in record) == 1


# The result types --------------------------------------------------------------------------


def test_layer_ekfac_adds_scale_and_weight():
    q = torch.linalg.qr(torch.randn(3, 3, dtype=DT))[0]
    a = hk.LayerEKFAC(q, q.clone(), torch.ones(3, 3, dtype=DT), torch.tensor(2.0, dtype=DT))
    b = hk.LayerEKFAC(q, q, 2 * torch.ones(3, 3, dtype=DT), torch.tensor(1.0, dtype=DT))

    s = a + b

    torch.testing.assert_close(s.scale, 3 * torch.ones(3, 3, dtype=DT))
    assert s.total_weight.item() == 3.0
    assert torch.equal(s.qa, q)


@pytest.mark.parametrize("which", ["qa", "qg"])
def test_layer_ekfac_with_other_bases_raises(which):
    q = torch.eye(3, dtype=DT)
    a = hk.LayerEKFAC(q, q, torch.ones(3, 3, dtype=DT), torch.tensor(1.0, dtype=DT))
    other = {"qa": q, "qg": q, which: -q}
    b = hk.LayerEKFAC(
        other["qa"], other["qg"], torch.ones(3, 3, dtype=DT), torch.tensor(1.0, dtype=DT)
    )

    with pytest.raises(hk.FactorError, match=which):
        a + b


def test_results_add_their_ekfac():
    case = mlp()
    reduction = hk.EKFAC.from_kfac(kron_of(case))

    def one(batch):
        x, y, w = batch

        return hk.compute(
            case.model,
            None,
            x,
            lambda f: hk.categorical(f, kind="exact"),
            layers=["0", "2", "4"],
            weights=w,
            reductions={"ekfac": reduction},
        )

    parts = [one(b) for b in case.batches]
    total = parts[0] + parts[1] + parts[2]

    assert set(total.ekfac) == {"0", "2", "4"} and total.extra == {}

    for name in total.ekfac:
        want = sum(p.ekfac[name].scale for p in parts)
        torch.testing.assert_close(total.ekfac[name].scale, want)

    assert (hk.Result() + parts[0]).ekfac.keys() == parts[0].ekfac.keys()


def test_the_name_ekfac_takes_an_ekfac():
    case = mlp()
    x, y, _ = case.batches[0]

    with pytest.raises(hk.ConfigurationError, match=r"reductions\['ekfac'\] must be hk.EKFAC"):
        hk.compute(
            case.model,
            None,
            x,
            lambda f: hk.categorical(f, kind="exact"),
            layers=["0"],
            reductions={"ekfac": hk.Diagonal()},
        )


def test_a_layer_without_bases_raises_naming_it():
    case = mlp()
    reduction = hk.EKFAC.from_kfac({k: v for k, v in kron_of(case).items() if k != "2"})

    with pytest.raises(hk.ConfigurationError, match="'2'"):
        hk.estimate(case.model, case.batches, case.likelihood, {"e": reduction})


def test_bases_of_the_wrong_size_raise():
    case = mlp()
    kron = kron_of(case)
    reduction = hk.EKFAC.from_kfac(kron)
    swapped = hk.EKFAC({**reduction.qa, "0": reduction.qa["2"]}, reduction.qg)

    with pytest.raises(hk.ConfigurationError, match="'0'"):
        hk.estimate(case.model, case.batches, case.likelihood, {"e": swapped}, layers=["0"])


def test_from_kfac_takes_the_eigenvectors():
    case = conv()
    kron = kron_of(case)
    reduction = hk.EKFAC.from_kfac(kron)

    for name, k in kron.items():
        for q, factor in ((reduction.qa[name], k.a), (reduction.qg[name], k.g)):
            values = torch.linalg.eigvalsh(factor)
            rotated = q.mT @ factor @ q
            torch.testing.assert_close(rotated, torch.diag_embed(values), rtol=1e-10, atol=1e-10)


def test_create_graph_differentiates_the_scale_in_fixed_bases():
    case = mlp()
    x, _, w = case.batches[0]
    reduction = hk.EKFAC.from_kfac(kron_of(case))
    params = {k: v.detach().clone().requires_grad_(True) for k, v in case.model.named_parameters()}

    def probe(scale):
        return torch.linspace(0.5, 1.5, scale.numel(), dtype=DT).reshape(scale.shape)

    def total(p, create_graph):
        result = hk.compute(
            case.model,
            p,
            x,
            lambda f: hk.categorical(f, kind="exact"),
            layers=["0", "2", "4"],
            weights=w,
            reductions={"ekfac": reduction},
            create_graph=create_graph,
        )

        return sum((e.scale * probe(e.scale)).sum() for e in result.ekfac.values())

    grads = torch.autograd.grad(total(params, True), list(params.values()))
    eps = 1e-6

    for (n, p), g in zip(params.items(), grads, strict=True):
        fd = torch.zeros_like(p)

        for i in range(p.numel()):
            step = torch.zeros_like(p).reshape(-1)
            step[i] = eps
            step = step.reshape(p.shape)
            up = total({**params, n: p.detach() + step}, False)
            down = total({**params, n: p.detach() - step}, False)
            fd.reshape(-1)[i] = (up - down) / (2 * eps)

        torch.testing.assert_close(g, fd, rtol=1e-6, atol=1e-7, msg=n)


def test_from_kfac_bases_carry_no_graph_under_create_graph():
    case = mlp()
    x, _, w = case.batches[0]
    params = {k: v.detach().clone().requires_grad_(True) for k, v in case.model.named_parameters()}

    def run(p, reductions, create_graph):
        return hk.compute(
            case.model,
            p,
            x,
            lambda f: hk.categorical(f, kind="exact"),
            layers=["0", "2", "4"],
            weights=w,
            reductions=reductions,
            create_graph=create_graph,
        )

    kron = run(params, {"kron": hk.KFAC()}, True).kron
    assert kron["4"].g.requires_grad

    reduction = hk.EKFAC.from_kfac(kron)

    for name in kron:
        assert not reduction.qa[name].requires_grad
        assert not reduction.qg[name].requires_grad

    # The bases, built from detached factors, as fixed tensors.
    fixed = hk.EKFAC(
        {n: torch.linalg.eigh(k.a.detach()).eigenvectors for n, k in kron.items()},
        {n: torch.linalg.eigh(k.g.detach()).eigenvectors for n, k in kron.items()},
    )

    def grads(ekfac):
        result = run(params, {"ekfac": ekfac}, True)
        total = 0.0

        for e in result.ekfac.values():
            probe = torch.linspace(0.5, 1.5, e.scale.numel(), dtype=DT).reshape(e.scale.shape)
            total = total + (e.scale * probe).sum()

        return torch.autograd.grad(total, list(params.values()))

    for got, want in zip(grads(reduction), grads(fixed), strict=True):
        torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-12)


# Plan --------------------------------------------------------------------------------------


def test_plan_ekfac_reports_kfac_choices_two_passes_and_samples():
    case = tokens()
    batch = case.batches[0]

    p = hk.plan(case.model, batch, case.likelihood, method="ekfac", fisher="mc", **case.kwargs)
    k = hk.plan(case.model, batch, case.likelihood, method="kfac", fisher="mc", **case.kwargs)
    text = str(p)

    assert p.method == "ekfac" and p.mc_samples == 32 and k.mc_samples == 4
    assert {n: i.form for n, i in p.layers.items()} == {n: i.form for n, i in k.layers.items()}
    assert "two passes" in text
    assert "32 samples" in text
    assert p.memory is not None and k.memory is not None and p.memory > k.memory


def test_plan_ekfac_memory_counts_the_bases_and_the_scale():
    case = conv()
    p = hk.plan(case.model, case.batches[0], case.likelihood, method="ekfac")
    result = hk.ekfac(case.model, case.batches[:1], case.likelihood)
    tensors = [t for k in result.kron.values() for t in (k.a, k.g)]
    tensors += [t for e in result.ekfac.values() for t in (e.qa, e.qg, e.scale)]

    assert p.memory == sum(t.numel() * t.element_size() for t in tensors)


# Curvlinops ----------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["mlp", "cnn"])
@pytest.mark.parametrize("fisher", ["exact", "empirical"])
def test_scale_matches_curvlinops_in_its_bases(name, fisher):
    torch.manual_seed(0)

    if name == "mlp":
        model = nn.Sequential(nn.Linear(6, 5), nn.ReLU(), nn.Linear(5, 3))
        x = torch.randn(8, 6, dtype=DT)
    else:
        model = nn.Sequential(
            nn.Conv2d(2, 3, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(48, 3)
        )
        x = torch.randn(8, 2, 4, 4, dtype=DT)

    model = model.to(DT).eval()
    y = torch.randint(0, 3, (8,))
    loss = nn.CrossEntropyLoss(reduction="sum")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        op = EKFACLinearOperator(
            model,
            loss,
            list(model.parameters()),
            [(x, y)],
            check_deterministic=False,
            fisher_type={"exact": "type-2", "empirical": "empirical"}[fisher],
            separate_weight_and_bias=False,
            num_data=x.shape[0],
        )
        op.compute_kronecker_factors()
        op.compute_eigenvalue_correction()

    qa = dict(op._input_covariances_eigenvectors)
    qg = dict(op._gradient_covariances_eigenvectors)
    layers = list(qa)
    result = hk.compute(
        model,
        None,
        x,
        lambda f: hk.categorical(f, kind=fisher, targets=y),
        layers=layers,
        reductions={"ekfac": hk.EKFAC(qa, qg)},
    )

    for layer in layers:
        torch.testing.assert_close(
            result.ekfac[layer].scale, op._corrected_eigenvalues[layer], rtol=1e-10, atol=1e-12
        )
