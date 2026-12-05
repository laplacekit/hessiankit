import pytest
import torch
import use_cases
from torch import Tensor, nn
from use_cases import concat

import hessiankit as hk

DT = torch.float64


class Wrap(nn.Module):
    """Runs `forward(model, x)`; the model's layers are under `m.`."""

    def __init__(self, model, forward) -> None:
        super().__init__()
        self.m = model
        self.forward_fn = forward or (lambda m, x: m(x))

    def forward(self, x):
        return self.forward_fn(self.m, x)


def kept(keep: Tensor, t: int) -> Tensor:
    """`[N, t]`: every position of an example with some kept output."""

    return keep.reshape(keep.shape[0], -1).any(1, keepdim=True).expand(-1, t)


def hand_masks(name: str, x, y) -> dict:
    """`masks` and `output_mask` by hand for each stand-in, with the wrapper's prefix."""

    if name == "encoder":
        return {"masks": {f"m.{a}": x["mask"] for a in "qkvo"}}

    if name in ("lm", "lm_tied"):
        return {"output_mask": (x["mask"] & (y != -100))[:, :, None]}

    if name == "segmentation":
        keep = y != 255
        return {"output_mask": keep[:, None], "masks": {"m.2": kept(keep, 16)}}

    return {}


def by_hand(name, case, plan, batch, method, fisher, generator=None, weights=None):
    """`compute` with the plan's layers and form, the masks written out by hand."""

    x, y = batch
    model = Wrap(case.model, case.forward)
    grouping = "full"

    def factors(f):
        return case.likelihood.factors(
            f,
            y,
            fisher=fisher,
            mc_samples=plan.mc_samples or 1,
            generator=generator,
            grouping=grouping,
        )

    r = hk.compute(
        model,
        None,
        x,
        factors,
        layers=[f"m.{n}" for n in plan.layers],
        diagonal=method == "diagonal",
        kfac=plan.form if method == "kfac" else None,
        weights=weights,
        dtype=DT,
        **hand_masks(name, x, y),
    )

    strip = lambda d: {k.removeprefix("m."): v for k, v in d.items()}  # noqa: E731

    return hk.Result(strip(r.diagonal), strip(r.kron))


def assert_same(got: hk.Result, want: hk.Result):
    assert list(got.kron) == list(want.kron)
    assert list(got.diagonal) == list(want.diagonal)

    for k, v in want.kron.items():
        torch.testing.assert_close(got.kron[k].a, v.a)
        torch.testing.assert_close(got.kron[k].g, v.g)
        torch.testing.assert_close(got.kron[k].total_weight, v.total_weight)

    for k, v in want.diagonal.items():
        torch.testing.assert_close(got.diagonal[k].flat(), v.flat())
        torch.testing.assert_close(got.diagonal[k].total_weight, v.total_weight)


FAST = ["mlp", "cnn", "lora", "encoder", "segmentation", "diffusion", "reward", "lm", "lm_tied"]


@pytest.mark.parametrize("method", ["kfac", "diagonal"])
@pytest.mark.parametrize("name", FAST)
def test_two_batches_equal_compute_on_the_concatenated_batch(name, method):
    # Exact factors, so the sum over batches is the sum over the concatenated batch: the
    # monoid, with void labels and padding.
    case = use_cases.ALL[name]()
    run = hk.kfac if method == "kfac" else hk.diagonal
    got = run(case.model, case.batches, case.likelihood, fisher="exact", **case.kwargs())
    plan = hk.plan(
        case.model,
        case.batches[0],
        case.likelihood,
        method=method,
        fisher="exact",
        **case.kwargs(),
    )
    want = by_hand(name, case, plan, concat(case.batches), method, "exact")

    assert_same(got, want)
    assert got.uncovered == plan.uncovered


@pytest.mark.parametrize("method", ["kfac", "diagonal"])
def test_default_mc_matches_by_hand_with_a_generator_seeded_0(method):
    case = use_cases.lm()
    run = hk.kfac if method == "kfac" else hk.diagonal
    got = run(case.model, case.batches, case.likelihood, **case.kwargs())
    plan = hk.plan(case.model, case.batches[0], case.likelihood, method=method, **case.kwargs())

    assert plan.fisher == "mc"

    gen = torch.Generator().manual_seed(0)
    want = hk.Result()

    for batch in case.batches:
        want = want + by_hand("lm", case, plan, batch, method, "mc", generator=gen)

    assert_same(got, want)


def test_mc_is_reproducible():
    case = use_cases.lm()
    kw = case.kwargs()
    a = hk.kfac(case.model, case.batches, case.likelihood, **kw)
    b = hk.kfac(case.model, case.batches, case.likelihood, **kw)
    gen = torch.Generator().manual_seed(1)
    c = hk.kfac(case.model, case.batches, case.likelihood, generator=gen, **kw)

    assert torch.equal(a.kron["lm_head"].g, b.kron["lm_head"].g)
    assert not torch.equal(a.kron["lm_head"].g, c.kron["lm_head"].g)


@pytest.mark.parametrize("name", ["encoder", "lm"])
@pytest.mark.parametrize("method", ["kfac", "diagonal"])
def test_padding_equals_deletion(name, method):
    # A padded token is one that was never there: each example alone, cut to its length.
    case = use_cases.ALL[name]()
    x, y = case.batches[0]
    run = hk.kfac if method == "kfac" else hk.diagonal
    kw = {"fisher": "exact", **case.kwargs()}
    got = run(case.model, [(x, y)], case.likelihood, **kw)

    if method == "kfac":
        # Cut to one token an example's output may have one position; keep the batch's form.
        plan = hk.plan(case.model, (x, y), case.likelihood, **kw)
        kw["form"] = plan.form

    want = hk.Result()

    for n, length in enumerate(x["mask"].sum(1).tolist()):
        xn = {k: v[n : n + 1, :length] for k, v in x.items()}
        yn = y[n : n + 1, :length] if y.ndim == 2 else y[n : n + 1]
        part = run(case.model, [(xn, yn)], case.likelihood, **kw)
        want = want + hk.Result(part.diagonal, part.kron)

    assert_same(got, want)


def test_weights_in_the_batch_repeat_examples():
    case = use_cases.mlp()
    x, y = case.batches[0]
    w = torch.tensor([1.0, 2.0, 0.0, 1.0, 3.0], dtype=DT)
    got = hk.kfac(case.model, [(x, y, w)], case.likelihood, fisher="empirical")
    reps = torch.tensor([1, 2, 0, 1, 3])
    want = hk.kfac(
        case.model,
        [(x.repeat_interleave(reps, 0), y.repeat_interleave(reps))],
        case.likelihood,
        fisher="empirical",
    )

    assert_same(got, want)


def test_overrides_reach_compute():
    case = use_cases.mlp()
    r = hk.kfac(case.model, case.batches, case.likelihood, layers=["2"], form="expand")

    assert list(r.kron) == ["2"]
    assert r.uncovered == {"0.weight": "not in layers", "0.bias": "not in layers"}

    # An explicit layer the default would skip is passed to compute, which refuses it.
    lm = use_cases.lm()

    with pytest.raises(hk.UnsupportedLayerError, match="embed: no rule for Embedding"):
        hk.kfac(lm.model, lm.batches, lm.likelihood, layers=["embed"], **lm.kwargs())


def test_uncovered_is_attached():
    case = use_cases.lora()
    r = hk.diagonal(case.model, case.batches, case.likelihood)

    assert list(r.diagonal) == ["lora.a", "lora.b", "head"]
    assert r.uncovered == {"lora.base.bias": "frozen layer, trainable bias"}


def test_errors_say_what_to_pass():
    case = use_cases.mlp()
    x, y = case.batches[0]

    with pytest.raises(hk.FactorError, match=r'fisher="empirical" needs targets'):
        hk.kfac(case.model, [(x, y), (x, None)], case.likelihood, fisher="empirical")

    lik = hk.FromHessian(lambda f, y: torch.eye(10, dtype=DT).expand(f.shape[0], 10, 10))

    with pytest.raises(hk.FactorError, match='fisher="exact"'):
        hk.diagonal(case.model, case.batches, lik, fisher="mc")

    with pytest.raises(ValueError, match="batches is empty"):
        hk.kfac(case.model, [], case.likelihood)

    with pytest.raises(hk.FactorError, match=r"position_mask.*\[5, T\]"):
        hk.kfac(case.model, case.batches, case.likelihood, position_mask=lambda x: x[:, 0])


def test_no_layer_error_hints_by_reason():
    torch.manual_seed(0)
    scorer = nn.Sequential(nn.Linear(6, 8), nn.Tanh(), nn.Linear(8, 1)).to(DT)
    batch = (torch.randn(4, 2, 6, dtype=DT), torch.randint(0, 2, (4, 1)).to(DT))

    def twice(m, x):
        return m(x[:, 0]) - m(x[:, 1])

    with pytest.raises(hk.FactorError, match="ran 2 times") as error:
        hk.kfac(scorer, [batch], hk.Bernoulli(), forward=twice)

    assert "once per forward" in str(error.value)

    # Every layer with a rule ran twice: an empty layers= can't help, and compute refuses a
    # layer that runs twice too, so the hint says to restructure the forward.
    assert "layers=" not in str(error.value)
    assert "neither hk.kfac nor hk.compute" in str(error.value)

    # A reused layer next to a frozen one: layers= with the frozen one helps.
    class Shared(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.frozen = nn.Linear(6, 6)
            self.shared = nn.Linear(6, 1)
            self.frozen.requires_grad_(False)
            self.frozen.bias.requires_grad_(True)

        def forward(self, x):
            h = self.frozen(x)
            return self.shared(h[:, 0]) - self.shared(h[:, 1])

    with pytest.raises(hk.FactorError, match="ran 2 times") as error:
        hk.kfac(Shared().to(DT), [batch], hk.Bernoulli())

    assert "layers= without the reused modules" in str(error.value)

    norm = nn.Sequential(nn.LayerNorm(6)).to(DT)

    with pytest.raises(hk.FactorError, match="no rule for LayerNorm") as error:
        hk.kfac(norm, [(batch[0][:, 0], None)], hk.Gaussian())

    assert "rules=" in str(error.value)


def test_model_is_untouched_and_create_graph_passes_through():
    case = use_cases.cnn()
    model = case.model.train()
    before = {k: v.clone() for k, v in model.state_dict().items()}

    hk.kfac(model, case.batches, case.likelihood)

    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())

    mlp = use_cases.mlp()
    r = hk.kfac(mlp.model, mlp.batches, mlp.likelihood, create_graph=True)

    assert r.kron["2"].g.requires_grad
    assert not hk.kfac(mlp.model, mlp.batches, mlp.likelihood).kron["2"].g.requires_grad


def test_float32_model_accumulates_in_float64():
    case = use_cases.mlp()
    model = case.model.float()
    batches = [(x.float(), y) for x, y in case.batches]
    r = hk.diagonal(model, batches, case.likelihood)

    assert r.diagonal["2"].weight.dtype == torch.float64


class PixelNet(nn.Module):
    """Logits `[N, H, W]` from `[N, H, W, 2]`, one Linear pair per pixel."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(2, 3)
        self.fc2 = nn.Linear(3, 1)

    def forward(self, x):
        return self.fc2(torch.tanh(self.fc1(x))).squeeze(-1)


@pytest.mark.parametrize("method", ["kfac", "diagonal"])
def test_bernoulli_with_void_pixels_through_the_front_door(method):
    torch.manual_seed(0)
    model = PixelNet().to(DT)
    x = torch.randn(3, 2, 2, 2, dtype=DT)
    keep = torch.tensor([[[1, 0], [1, 1]], [[0, 1], [1, 0]], [[0, 0], [0, 0]]], dtype=torch.bool)
    y = torch.randint(0, 2, (3, 2, 2)).to(DT).where(keep, -100.0)
    lik = hk.Bernoulli(ignore_index=-100)
    run = hk.kfac if method == "kfac" else hk.diagonal
    got = run(model, [(x, y)], lik)
    plan = hk.plan(model, (x, y), lik, method=method)

    assert plan.output_positions == 4 and plan.event_axes == ()

    def factors(f):
        return lik.factors(f, y, fisher=plan.fisher, grouping="full")

    want = hk.compute(
        model,
        None,
        x,
        factors,
        layers=["fc1", "fc2"],
        diagonal=method == "diagonal",
        kfac=plan.form if method == "kfac" else None,
        output_mask=keep,
        event_axes=(),
        dtype=DT,
    )

    assert_same(got, want)


def rel(a: Tensor, b: Tensor) -> float:
    return ((a - b).norm() / b.norm()).item()


def test_reward_head_g_is_nonzero_by_default_and_is_expand():
    # r(a) - r(b): the two answers enter with opposite signs, so reduce would sum the head's
    # output gradients to zero. The default is expand.
    case = use_cases.reward()
    got = hk.kfac(case.model, case.batches, case.likelihood, **case.kwargs())
    plan = hk.plan(case.model, case.batches[0], case.likelihood, **case.kwargs())

    assert plan.form == "expand"
    assert got.kron["2"].g.abs().max() > 1e-3

    want = hk.Result()

    for batch in case.batches:
        want = want + by_hand("reward", case, plan, batch, "kfac", "exact")

    assert_same(got, want)

    reduce = hk.kfac(case.model, case.batches, case.likelihood, form="reduce", **case.kwargs())

    torch.testing.assert_close(reduce.kron["2"].g, torch.zeros(1, 1, dtype=DT))


def test_exact_kfac_is_the_expectation_of_mc_on_attention():
    # Positions interact through attention, so KFAC grouped "columns" keeps cross terms
    # between positions that independent per-position draws average out. The front door's
    # exact KFAC groups "full", the same matrix MC estimates: the mean of 20 seeds x 100
    # draws (2,000 draws) lands within 5% on the attention and MLP layers, and "columns" is
    # far from both. lm_head's G is 200 x 200 from 8 kept tokens, so its MC noise is larger
    # (7.5% at 2,000 draws, 3.6% at 8,000: it shrinks as 1 / sqrt(draws)).
    case = use_cases.lm()
    kw = case.kwargs()
    exact = hk.kfac(case.model, case.batches, case.likelihood, fisher="exact", **kw)
    seeds = 20
    mean = {k: torch.zeros_like(v.g) for k, v in exact.kron.items()}

    for seed in range(seeds):
        gen = torch.Generator().manual_seed(seed)
        mc = hk.kfac(
            case.model,
            case.batches,
            case.likelihood,
            fisher="mc",
            mc_samples=100,
            generator=gen,
            **kw,
        )

        for k, v in mc.kron.items():
            mean[k] += v.g / seeds

    for k, v in exact.kron.items():
        assert rel(mean[k], v.g) < (0.1 if k == "lm_head" else 0.05), k

    plan = hk.plan(case.model, case.batches[0], case.likelihood, fisher="exact", **kw)
    model = Wrap(case.model, case.forward)
    columns = hk.Result()

    for x, y in case.batches:

        def factors(f, y=y):
            return case.likelihood.factors(f, y, fisher="exact", grouping="columns")

        columns = columns + hk.compute(
            model,
            None,
            x,
            factors,
            layers=["m.k", "m.v"],
            kfac=plan.form,
            dtype=DT,
            **hand_masks("lm", x, y),
        )

    # k and v at token t reach every later output; q at token t reaches output t only, so
    # its "columns" and "full" agree.
    for k in "kv":
        assert rel(columns.kron[f"m.{k}"].g, exact.kron[k].g) > 0.2, k
