import re
import warnings

import pytest
import torch
import use_cases
from reference import ggn_block, nll_hessian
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

    if name in ("pooled_llm", "last_token_llm"):
        layers = ["q", "k", "v", "o", "up", "down"]
        return {"masks": {f"m.{n}": x["mask"] for n in [*(f"body.{a}" for a in layers), "score"]}}

    if name == "segmentation":
        keep = y != 255
        return {"output_mask": keep[:, None], "masks": {"m.2": kept(keep, 16)}}

    return {}


def by_hand(
    name, case, plan, batch, method, fisher, generator=None, weights=None, forms=None, a="support"
):
    """`compute` with the plan's layers, the masks written out by hand.

    KFAC takes `forms` by layer (the front door's), one `compute` per form, and `A` over
    the positions `a` (the front door counts the support).
    """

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

    groups = {None: list(plan.layers)}

    if method == "kfac":
        groups = {f: [n for n in plan.layers if forms[n] == f] for f in ("expand", "reduce")}

    r = hk.Result()

    for form, layers in groups.items():
        if not layers:
            continue

        r = r + hk.compute(
            model,
            None,
            x,
            factors,
            layers=[f"m.{n}" for n in layers],
            diagonal=method == "diagonal",
            kfac=form,
            weights=weights,
            dtype=DT,
            a_positions=None if form is None else a,
            **only(hand_masks(name, x, y), [f"m.{n}" for n in layers]),
        )

    def strip(d: dict) -> dict:
        return {n: d[f"m.{n}"] for n in plan.layers if f"m.{n}" in d}

    return hk.Result(strip(r.diagonal), strip(r.kron))


def only(kw: dict, layers: list[str]) -> dict:
    """`hand_masks` with `masks` cut to `layers`."""

    if "masks" in kw:
        kw = {**kw, "masks": {k: v for k, v in kw["masks"].items() if k in layers}}

    return kw


def forms_of(result: hk.Result) -> dict:
    return {name: kron.form for name, kron in result.kron.items()}


def assert_same(got: hk.Result, want: hk.Result):
    assert list(got.kron) == list(want.kron)
    assert list(got.diagonal) == list(want.diagonal)

    for k, v in want.kron.items():
        assert got.kron[k].form == v.form, k
        torch.testing.assert_close(got.kron[k].a, v.a)
        torch.testing.assert_close(got.kron[k].g, v.g)
        torch.testing.assert_close(got.kron[k].total_weight, v.total_weight)

    for k, v in want.diagonal.items():
        torch.testing.assert_close(got.diagonal[k].flat(), v.flat())
        torch.testing.assert_close(got.diagonal[k].total_weight, v.total_weight)


FAST = [
    "mlp",
    "cnn",
    "pooled_cnn",
    "lora",
    "encoder",
    "segmentation",
    "diffusion",
    "reward",
    "lm",
    "lm_tied",
    "pooled_llm",
    "last_token_llm",
]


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
    forms = forms_of(got)
    want = by_hand(name, case, plan, concat(case.batches), method, "exact", forms=forms)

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
        want = want + by_hand(
            "lm", case, plan, batch, method, "mc", generator=gen, forms=forms_of(got)
        )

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


@pytest.mark.parametrize("name", ["encoder", "lm", "pooled_llm", "last_token_llm"])
@pytest.mark.parametrize("method", ["expand", "reduce", "diagonal"])
def test_padding_equals_deletion(name, method):
    # A padded token is one that was never there: each example alone, cut to its length.
    # Each example alone has its own coherence, so KFAC's form is given.
    case = use_cases.ALL[name]()
    x, y = case.batches[0]
    run = hk.diagonal if method == "diagonal" else hk.kfac
    kw = {"fisher": "exact", **case.kwargs()}

    if method != "diagonal":
        kw["form"] = method

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", hk.HessiankitWarning)
        got = run(case.model, [(x, y)], case.likelihood, **kw)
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

    prelu = nn.Sequential(nn.PReLU(6)).to(DT)

    with pytest.raises(hk.FactorError, match="no rule for PReLU") as error:
        hk.kfac(prelu, [(batch[0][:, 0], None)], hk.Gaussian())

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

    if method == "kfac":
        assert set(forms_of(got).values()) == {"expand"}

    want = hk.compute(
        model,
        None,
        x,
        factors,
        layers=["fc1", "fc2"],
        diagonal=method == "diagonal",
        kfac="expand" if method == "kfac" else None,
        output_mask=keep,
        event_axes=(),
        dtype=DT,
        a_positions="support" if method == "kfac" else None,
    )

    assert_same(got, want)


def rel(a: Tensor, b: Tensor) -> float:
    return ((a - b).norm() / b.norm()).item()


def kfac_trace(result: hk.Result, layer: str) -> float:
    """The trace of KFAC's block `G (x) A / total_weight`, which is `tr G tr A / W`."""

    kron = result.kron[layer]

    return (kron.g.trace() * kron.a.trace() / kron.total_weight).item()


def exact_block(case, layer: str, kind: str = "categorical") -> Tensor:
    """The layer's dense GGN block over both batches, `[W | b]` in KFAC's order.

    `ggn_block` orders the weight row-major, then the bias; KFAC's `G (x) A` takes the bias
    as the last input column of each output row.
    """

    names = [n for n, _ in case.model.named_parameters() if n.rpartition(".")[0] == layer]
    run = case.forward or (lambda m, x: m(x))
    block = 0

    for x, y in case.batches:
        f = run(case.model, x).detach()
        block = block + ggn_block(case.model, run, x, nll_hessian(kind, f, targets=y), names)

    weight = case.model.get_parameter(f"{layer}.weight")
    d_out, d_in = weight.shape[0], weight[0].numel()

    if len(names) == 1:
        return block

    w = torch.arange(d_out * d_in).reshape(d_out, d_in)
    order = torch.cat([w, d_out * d_in + torch.arange(d_out)[:, None]], 1).reshape(-1)

    return block[order][:, order]


def ratio_to_exact(result: hk.Result, case, layer: str, kind: str = "categorical") -> float:
    return kfac_trace(result, layer) / exact_block(case, layer, kind).trace().item()


@pytest.mark.parametrize(("name", "layer"), [("pooled_cnn", "2"), ("pooled_llm", "score")])
def test_auto_takes_reduce_where_positions_pool(name, layer):
    # Positions pooled into one output (a convolution before a global average pool, a head
    # averaged over tokens): against the dense GGN block's trace, reduce is within a factor
    # 2 and expand, which counts each 1/T-sized gradient as an example, more than 5 times
    # too small. Measured: pooled_cnn 0.98 against 0.063; pooled_llm 1.00 against 0.17.
    case = use_cases.ALL[name]()
    kw = case.kwargs()
    auto = hk.kfac(case.model, case.batches, case.likelihood, **kw)
    expand = hk.kfac(case.model, case.batches, case.likelihood, form="expand", **kw)

    assert auto.kron[layer].form == "reduce"
    assert auto.kron[layer].coherence > hk.REDUCE_COHERENCE

    got, worse = ratio_to_exact(auto, case, layer), ratio_to_exact(expand, case, layer)

    assert 0.5 < got < 2, got
    assert worse < 1 / 5, worse


@pytest.mark.parametrize(
    ("name", "layers"),
    [("encoder", ["q", "k"]), ("pooled_llm", ["body.k"]), ("lm", ["q", "k"])],
)
def test_auto_takes_expand_for_attention_keys_and_single_positions(name, layers):
    # Keys: softmax is unchanged by a shift of all keys, so their output gradients sum to
    # zero over the positions and reduce's G is zero. The encoder's queries reach the output
    # through token 0 alone (one position of support). Expand keeps both near the exact
    # trace (encoder k 0.82, q 0.88; pooled_llm k 0.54).
    case = use_cases.ALL[name]()
    kw = case.kwargs()
    auto = hk.kfac(case.model, case.batches, case.likelihood, **kw)

    for layer in layers:
        assert auto.kron[layer].form == "expand", layer
        assert auto.kron[layer].g.abs().max() > 0, layer

    if name != "lm":
        for layer in layers:
            assert 0.5 < ratio_to_exact(auto, case, layer) < 2, layer

    # The keys' coherence is zero up to rounding.
    assert auto.kron[layers[-1] if name != "encoder" else "k"].coherence < 1e-10


@pytest.mark.parametrize("name", ["lm", "lm_tied", "segmentation", "diffusion"])
def test_auto_takes_expand_with_an_output_per_position(name):
    case = use_cases.ALL[name]()
    auto = hk.kfac(case.model, case.batches, case.likelihood, **case.kwargs())

    assert set(forms_of(auto).values()) == {"expand"}


def test_segformer_head_takes_expand_on_every_layer():
    # The docs' SegFormer: the decode head's logits are upsampled to the labels, which makes
    # neighbouring positions coherent (r 2.4 on linear_projections.1), but each pixel has its
    # own output, and reduce, summing over all of an example's positions, gives that layer
    # 0.20 of the exact GGN trace against expand's 0.93. So several output positions mean
    # expand on every layer, whatever r.
    transformers = pytest.importorskip("transformers")
    transformers.logging.set_verbosity_error()
    torch.manual_seed(0)
    config = transformers.SegformerConfig(
        num_encoder_blocks=2,
        depths=[1, 1],
        sr_ratios=[2, 1],
        hidden_sizes=[8, 16],
        num_attention_heads=[1, 2],
        patch_sizes=[7, 3],
        strides=[4, 2],
        decoder_hidden_size=16,
        num_labels=4,
    )
    model = transformers.SegformerForSemanticSegmentation(config).eval()

    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith("decode_head"))

    def batch():
        y = torch.randint(0, 4, (4, 32, 32))
        y[:, :8] = 255
        return torch.randn(4, 3, 32, 32), y

    def upsampled(m, x):
        logits = m(pixel_values=x).logits
        return torch.nn.functional.interpolate(logits, size=x.shape[-2:], mode="bilinear")

    batches = [batch() for _ in range(4)]
    likelihood = hk.Categorical(class_dim=1, ignore_index=255)
    auto = hk.kfac(model, batches, likelihood, forward=upsampled)
    plan = hk.plan(model, batches[0], likelihood, forward=upsampled)

    # Two projections, the fuse and classifier convolutions, and the BatchNorm2d.
    assert len(auto.kron) == 5
    assert set(forms_of(auto).values()) == {"expand"}
    assert {i.form for i in plan.layers.values()} == {"expand"}
    # r above 2, the lower end of the plan's close calls.
    assert max(k.coherence for k in auto.kron.values()) > 2


@pytest.mark.parametrize(
    ("name", "given"), [("pooled_cnn", {"2": "expand"}), ("segmentation", {"2": "reduce"})]
)
def test_form_mapping_overrides_only_its_layers(name, given):
    # A form by layer path: the listed layers take it, the others what "auto" picks. With
    # several output positions "auto" is expand, and a listed reduce still gets reduce.
    case = use_cases.ALL[name]()
    kw = case.kwargs()
    auto = hk.kfac(case.model, case.batches, case.likelihood, **kw)
    got = hk.kfac(case.model, case.batches, case.likelihood, form=given, **kw)
    ((layer, form),) = given.items()
    whole = hk.kfac(case.model, case.batches, case.likelihood, form=form, **kw)

    assert forms_of(got) == {**forms_of(auto), **given}
    assert forms_of(auto)[layer] != form

    torch.testing.assert_close(got.kron[layer].a, whole.kron[layer].a)
    torch.testing.assert_close(got.kron[layer].g, whole.kron[layer].g)

    for n in auto.kron:
        if n == layer:
            continue

        torch.testing.assert_close(got.kron[n].a, auto.kron[n].a)
        torch.testing.assert_close(got.kron[n].g, auto.kron[n].g)


def test_last_token_head_takes_expand_with_the_last_tokens_a():
    # A head that runs on every token of which only the last is kept (Hugging Face's
    # LlamaForSequenceClassification): its output gradient lives at one position, so A
    # counts that one. Against the dense block, KFAC's relative error drops from 0.30
    # (counting every token) to 0.068.
    case = use_cases.ALL["last_token_llm"]()
    kw = case.kwargs()
    auto = hk.kfac(case.model, case.batches, case.likelihood, **kw)
    kron = auto.kron["score"]

    assert kron.form == "expand"
    assert kron.coherence == pytest.approx(1.0)

    plan = hk.plan(case.model, case.batches[0], case.likelihood, **kw)
    every = hk.Result()

    for batch in case.batches:
        every = every + by_hand(
            "last_token_llm", case, plan, batch, "kfac", "exact", forms=forms_of(auto), a="all"
        )

    exact = exact_block(case, "score")

    def error(k: hk.LayerKron) -> float:
        return rel(torch.kron(k.g, k.a) / k.total_weight, exact)

    assert error(kron) < 0.1 and error(kron) < error(every.kron["score"]) / 2
    assert 0.5 < ratio_to_exact(auto, case, "score") < 2


def test_reward_pairs_take_expand_under_auto_and_warn_under_reduce():
    # r(a) - r(b): the two answers enter with opposite signs, so their output gradients
    # cancel and reduce's G for the head is zero. Auto takes expand without a warning; a
    # given form="reduce" warns, naming each layer.
    case = use_cases.reward()
    kw = case.kwargs()

    with warnings.catch_warnings():
        warnings.simplefilter("error", hk.HessiankitWarning)
        auto = hk.kfac(case.model, case.batches, case.likelihood, **kw)

    assert forms_of(auto) == {"0": "expand", "2": "expand"}
    assert auto.kron["2"].g.abs().max() > 1e-3
    assert 0.5 < ratio_to_exact(auto, case, "2", "bernoulli") < 2

    with pytest.warns(hk.HessiankitWarning) as record:
        reduce = hk.kfac(case.model, case.batches, case.likelihood, form="reduce", **kw)

    messages = [str(w.message) for w in record if issubclass(w.category, hk.HessiankitWarning)]
    head = [m for m in messages if m.startswith("2:")]

    assert len(head) == 1, messages
    assert re.search(r"r = 0\.000", head[0]), head[0]
    assert 'form="auto"' in head[0] and 'form="expand"' in head[0]
    torch.testing.assert_close(reduce.kron["2"].g, torch.zeros(1, 1, dtype=DT))

    plan = hk.plan(case.model, case.batches[0], case.likelihood, **kw)
    want = hk.Result()

    for batch in case.batches:
        want = want + by_hand("reward", case, plan, batch, "kfac", "exact", forms=forms_of(auto))

    assert_same(hk.Result(auto.diagonal, auto.kron), want)


def test_coherence_is_reduce_over_expand_trace_of_g_on_the_first_batch():
    # r = sum ||sum_t d||^2 / sum sum_t ||d_t||^2 on the first batch: the trace of reduce's
    # G over expand's, here from compute on that batch alone.
    case = use_cases.reward()
    kw = case.kwargs()
    got = hk.kfac(case.model, case.batches, case.likelihood, **kw)
    first = case.batches[:1]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", hk.HessiankitWarning)
        reduce = hk.kfac(case.model, first, case.likelihood, form="reduce", **kw)

    expand = hk.kfac(case.model, first, case.likelihood, form="expand", **kw)

    for layer in ("0", "2"):
        want = (reduce.kron[layer].g.trace() / expand.kron[layer].g.trace()).item()

        assert got.kron[layer].coherence == pytest.approx(want, abs=1e-12)


class Signed(nn.Module):
    """`r(a) + s r(b)` for pairs `[N, 2, D]`: the sign `s` per batch, in the inputs."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(3, 1)

    def forward(self, x):
        r = self.fc(x["x"])

        return r[:, 0] + x["s"][:, None] * r[:, 1]


def test_form_and_warning_come_from_the_first_batch():
    torch.manual_seed(0)
    model = Signed().to(DT).eval()
    y = torch.randint(0, 2, (4, 1)).to(DT)

    def batch(sign: float):
        return {"x": torch.randn(4, 2, 3, dtype=DT), "s": torch.full((4,), sign, dtype=DT)}, y

    with warnings.catch_warnings():
        warnings.simplefilter("error", hk.HessiankitWarning)
        reduce = hk.kfac(model, [batch(1.0), batch(-1.0)], hk.Bernoulli(), form="reduce")
        auto = hk.kfac(model, [batch(-1.0), batch(1.0)], hk.Bernoulli())
        hk.plan(model, batch(-1.0), hk.Bernoulli(), form="reduce")

    assert reduce.kron["fc"].coherence == pytest.approx(2.0)
    assert (auto.kron["fc"].form, auto.kron["fc"].coherence) == ("expand", 0.0)

    with pytest.warns(hk.HessiankitWarning, match=r"^fc: .*form=\"expand\""):
        hk.kfac(model, [batch(-1.0), batch(1.0)], hk.Bernoulli(), form="reduce")


def test_compute_counts_the_support_in_a_only_when_asked():
    # compute's default counts every unmasked position (Curvlinops' A); "support" counts the
    # positions the output gradients reach, and leaves G and total_weight alone.
    torch.manual_seed(0)
    model = nn.Linear(3, 2).to(DT)
    x = torch.randn(4, 5, 3, dtype=DT)

    def factors(f):
        v = torch.zeros(2, *f.shape, dtype=DT)
        v[0, :, -1, 0] = 1.0
        v[1, :, -1, 1] = 1.0
        return hk.OutputFactors(v)

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = model

        def forward(self, x):
            return self.fc(x)

    net = Net()
    every = hk.compute(net, None, x, factors, layers=["fc"], kfac="expand")
    support = hk.compute(net, None, x, factors, layers=["fc"], kfac="expand", a_positions="support")
    xl = torch.cat([x[:, -1], torch.ones(4, 1, dtype=DT)], 1)
    xa = torch.cat([x, torch.ones(4, 5, 1, dtype=DT)], 2)

    torch.testing.assert_close(support.kron["fc"].a, xl.T @ xl)
    torch.testing.assert_close(every.kron["fc"].a, torch.einsum("nti,ntj->ij", xa, xa) / 5)
    torch.testing.assert_close(support.kron["fc"].g, every.kron["fc"].g)
    torch.testing.assert_close(support.kron["fc"].total_weight, every.kron["fc"].total_weight)

    with pytest.raises(ValueError, match="a_positions"):
        hk.compute(net, None, x, factors, layers=["fc"], kfac="expand", a_positions="some")


def test_exact_kfac_is_the_expectation_of_mc_on_attention():
    # Positions interact through attention, so KFAC grouped "columns" keeps cross terms
    # between positions that independent per-position draws average out. The front door's
    # exact KFAC groups "full", the same matrix MC estimates: the mean of 20 seeds x 100
    # draws (2,000 draws) lands within 5% on the attention and MLP layers, and "columns" is
    # far from both. lm_head's G is 200 x 200 from 8 kept tokens, so its MC noise is larger
    # (7.5% at 2,000 draws, 3.6% at 8,000: it shrinks as 1 / sqrt(draws)).
    case = use_cases.lm()
    kw = {"form": "expand", **case.kwargs()}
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
            kfac="expand",
            a_positions="support",
            dtype=DT,
            **hand_masks("lm", x, y),
        )

    # k and v at token t reach every later output; q at token t reaches output t only, so
    # its "columns" and "full" agree.
    for k in "kv":
        assert rel(columns.kron[f"m.{k}"].g, exact.kron[k].g) > 0.2, k
