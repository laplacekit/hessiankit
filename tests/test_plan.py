import ast
import doctest

import pytest
import torch
import use_cases
from torch import Tensor, nn

import hessiankit as hk
import hessiankit.defaults

# What the default rule picks for each stand-in: layers, uncovered parameters with their
# reasons, the Fisher, the KFAC form, the backward passes per batch, the output positions.
# KFAC's exact factors take positions x event size passes, as the diagonal's do, so the
# segmentation (64 x 5) and diffusion (36 x 3) stand-ins go MC. The form is "auto", picked
# per layer (see test_front for which).
NORM = {"norm.weight": "no rule for LayerNorm", "norm.bias": "no rule for LayerNorm"}
ATTENTION = ["q", "k", "v", "o"]
EXPECTED = {
    "mlp": (["0", "2"], {}, "exact", "auto", 10, 1),
    "cnn": (
        ["0", "3", "6"],
        {"1.weight": "no rule for BatchNorm2d", "1.bias": "no rule for BatchNorm2d"},
        "exact",
        "auto",
        10,
        1,
    ),
    "lora": (
        ["lora.a", "lora.b", "head"],
        {"lora.base.bias": "frozen layer, trainable bias"},
        "exact",
        "auto",
        4,
        1,
    ),
    "encoder": (
        [*ATTENTION, "head"],
        {"embed.weight": "no rule for Embedding", **NORM},
        "exact",
        "auto",
        3,
        1,
    ),
    "lm": (
        [*ATTENTION, "up", "down", "lm_head"],
        {"embed.weight": "no rule for Embedding", **NORM},
        "mc",
        "auto",
        4,
        4,
    ),
    "lm_tied": (
        [*ATTENTION, "up", "down"],
        {"embed.weight": "no rule for Embedding", **NORM, "lm_head.weight": "tied to embed.weight"},
        "mc",
        "auto",
        4,
        4,
    ),
    "segmentation": (["0", "2", "5"], {}, "mc", "auto", 4, 64),
    "diffusion": (["inp", "time", "out"], {}, "mc", "auto", 4, 36),
    "reward": (["0", "2"], {}, "exact", "auto", 1, 1),
    "pooled_cnn": (["0", "2", "6"], {}, "exact", "auto", 10, 1),
    "pooled_llm": (
        ["body.q", "body.k", "body.v", "body.o", "body.up", "body.down", "score"],
        {"body.embed.weight": "no rule for Embedding"} | {f"body.{k}": v for k, v in NORM.items()},
        "exact",
        "auto",
        3,
        1,
    ),
}


def plan_of(name: str, **kw) -> hk.Plan:
    case = use_cases.ALL[name]()

    return hk.plan(case.model, case.batches[0], case.likelihood, **case.kwargs(), **kw)


@pytest.mark.parametrize("name", list(EXPECTED))
def test_default_plan_per_use_case(name):
    layers, uncovered, fisher, form, passes, positions = EXPECTED[name]
    p = plan_of(name)

    assert p.method == "kfac"
    assert list(p.layers) == layers
    assert dict(p.uncovered) == uncovered
    assert p.fisher == fisher
    assert p.form == form
    assert p.backward_passes == passes
    assert p.output_positions == positions
    assert p.mc_samples == (4 if fisher == "mc" else None)


@pytest.mark.parametrize("name", list(EXPECTED))
def test_backward_passes_are_the_factors_count(name):
    # The plan counts without building factors; the likelihood's own factors agree.
    case = use_cases.ALL[name]()
    x, y = case.batches[0]
    f = case.run(x).detach()

    for method in ("kfac", "diagonal"):
        p = plan_of(name, method=method)
        fac = case.likelihood.factors(
            f, y, fisher=p.fisher, mc_samples=p.mc_samples or 1, grouping="full"
        )

        assert p.backward_passes == fac.num, method


@pytest.mark.parametrize(
    ("name", "fisher", "passes"),
    [("mlp", "exact", 10), ("reward", "exact", 1), ("lm", "mc", 32), ("segmentation", "mc", 32)],
)
def test_diagonal_plan(name, fisher, passes):
    # The diagonal groups "full": positions x event size passes, MC above 64 with 32 samples.
    p = plan_of(name, method="diagonal")

    assert p.fisher == fisher
    assert p.backward_passes == passes
    assert p.form is None and p.form_reason is None
    assert p.mc_samples == (hk.MC_SAMPLES["diagonal"] if fisher == "mc" else None)


@pytest.mark.parametrize("name", list(EXPECTED))
def test_plan_shows_the_form_per_layer_by_estimated_coherence(name):
    # "auto": with one output position per example, reduce for a layer whose estimated
    # coherence r is above REDUCE_COHERENCE, else expand. With several, expand on every
    # layer, and no r. A given form applies to every layer.
    p = plan_of(name)
    table = str(p)

    assert p.form == "auto"

    if p.output_positions == 1:
        assert f"REDUCE_COHERENCE = {hk.REDUCE_COHERENCE}" in p.form_reason
        assert "estimated" in table

        for layer, info in p.layers.items():
            assert info.coherence is not None and info.coherence >= 0, layer
            assert info.form == ("reduce" if info.coherence > hk.REDUCE_COHERENCE else "expand")
    else:
        assert (
            p.form_reason == f"expand: several output positions per example ({p.output_positions})"
        )
        assert "estimated" not in table
        assert {(i.coherence, i.form) for i in p.layers.values()} == {(None, "expand")}

    assert "  r  " in table.splitlines()[1]

    for form in ("expand", "reduce"):
        r = plan_of(name, form=form)

        assert (r.form, r.form_reason) == (form, "given")
        assert {i.form for i in r.layers.values()} == {form}


def test_plan_estimate_is_exact_with_one_factor():
    # One output factor per example (Bernoulli on one output): the random signs drop out, so
    # the estimate equals the first batch's r that kfac decides on.
    case = use_cases.reward()
    p = hk.plan(case.model, case.batches[0], case.likelihood, **case.kwargs())
    got = hk.kfac(case.model, case.batches[:1], case.likelihood, **case.kwargs())

    for name, info in p.layers.items():
        assert info.coherence == pytest.approx(got.kron[name].coherence, rel=1e-9, abs=1e-12)
        assert info.form == got.kron[name].form


@pytest.mark.parametrize(
    ("name", "fisher", "passes", "count"),
    [("segmentation", "mc", 4, 320), ("diffusion", "mc", 4, 108), ("cnn", "exact", 10, 10)],
)
def test_kfac_fisher_counts_positions_times_event(name, fisher, passes, count):
    # KFAC's exact factors are grouped "full", one pass per position and entry of an event.
    p = plan_of(name)

    assert (p.fisher, p.backward_passes) == (fisher, passes)
    assert f"{count} backward passes" in p.fisher_reason

    exact = plan_of(name, fisher="exact")

    assert (exact.fisher, exact.backward_passes) == ("exact", count)


def test_constants():
    assert hk.EXACT_MAX_PASSES == 64
    # KFAC: 4 draws per example reach a correlation of 0.99 with the exact "full" KFAC
    # diagonal on the diffusion stand-in, where 1 draw gives 0.87 on a bad seed. The
    # diagonal: 32 draws reach 0.95 on the segmentation and LM stand-ins, 8 give 0.83, 0.79.
    assert dict(hk.MC_SAMPLES) == {"kfac": 4, "ekfac": 32, "diagonal": 32, "estimate": 32}


def test_reduce_threshold():
    # Measured on conv layers before a global pool: at r = 2.1 expand keeps 0.79 of the exact
    # GGN block's trace and reduce 0.18; at r = 6.4 they tie; from r = 7.4 reduce wins.
    from hessiankit._form import CLOSE_CALL, close_call, form_for

    assert hk.REDUCE_COHERENCE == 4.0
    assert CLOSE_CALL == (2.0, 8.0)
    assert form_for(3.0, 1) == "expand"
    assert form_for(4.5, 1) == "reduce"
    assert form_for(4.5, 3) == "expand"

    # Both ends count; several output positions never flag.
    assert close_call(2.0, 1) is True
    assert close_call(8.0, 1) is True
    assert close_call(1.99, 1) is False
    assert close_call(8.01, 1) is False
    assert close_call(5.0, 3) is False
    assert close_call(None, 1) is False


def pooled_conv(hw: int, convs: int = 1, seed: int = 0):
    # Convolutions before a global average pool on hw x hw inputs: the estimated r grows
    # with the pixels pooled. One conv, seed 0: 2.44 at hw = 2, 5.59 at hw = 3. Two convs:
    # 2.50 and 6.70 at hw = 3, 6.35 and 16.8 at hw = 5.
    torch.manual_seed(seed)
    body = [nn.Conv2d(3, 8, 3, padding=1), nn.ReLU()]

    if convs == 2:
        body += [nn.Conv2d(8, 8, 3, padding=1), nn.ReLU()]

    model = nn.Sequential(*body, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 10))
    batch = (torch.randn(4, 3, hw, hw, dtype=torch.float64), torch.randint(0, 10, (4,)))

    return model.to(torch.float64).eval(), batch


def printed_override(text: str) -> dict:
    """The `form={...}` mapping the plan's close-call note prints."""

    start = text.index("form={") + len("form=")
    end = text.index("}", start) + 1

    return ast.literal_eval(text[start:end])


@pytest.mark.parametrize(
    ("hw", "form", "other"), [(2, "expand", "reduce"), (3, "reduce", "expand")]
)
def test_plan_flags_a_close_call(hw, form, other):
    model, batch = pooled_conv(hw)
    p = hk.plan(model, batch, hk.Categorical())
    conv, head = p.layers["0"], p.layers["4"]

    assert 2 <= conv.coherence <= 8
    assert (conv.form, conv.close_call) == (form, True)
    assert (head.coherence, head.close_call) == (1.0, False)

    text = str(p)
    lines = text.splitlines()
    row = next(line for line in lines if line.split()[:2] == ["0", "Conv2d"])

    assert f"{form}*" in row.split()

    note = [line for line in lines if "unclear" in line]

    assert len(note) == 1
    assert f"{conv.coherence:.2f}" in row.split()
    assert "2 <= r <= 8" in note[0]
    assert printed_override(text) == {"0": other}
    assert not any("*" in line for line in lines if line.split()[:1] == ["4"])


def test_plan_prints_one_entry_per_line_for_several_close_calls():
    # Two flagged layers with different forms: each flips to its other form.
    model, batch = pooled_conv(3, convs=2)
    p = hk.plan(model, batch, hk.Categorical())
    text = str(p)

    assert {n: (i.form, i.close_call) for n, i in p.layers.items()} == {
        "0": ("expand", True),
        "2": ("reduce", True),
        "6": ("expand", False),
    }
    assert printed_override(text) == {"0": "reduce", "2": "expand"}
    assert '\n      "0": "reduce",\n      "2": "expand",\n' in text


@pytest.mark.parametrize("name", ["pooled_cnn", "mlp", "segmentation", "lm"])
def test_plan_flags_no_close_call(name):
    # pooled_cnn: r 16 and 42 on its convolutions, 1 on its head; mlp: r 1; segmentation
    # and lm: several output positions, so expand whatever r.
    p = plan_of(name)

    assert not any(i.close_call for i in p.layers.values())
    assert "unclear" not in str(p)
    assert "*" not in str(p)


@pytest.mark.parametrize("form", ["expand", "reduce", {"0": "expand"}])
def test_plan_flags_no_given_form(form):
    model, batch = pooled_conv(3)
    p = hk.plan(model, batch, hk.Categorical(), form=form)

    assert not any(i.close_call for i in p.layers.values())
    assert "unclear" not in str(p)


def test_printed_override_flips_the_flagged_layer_only():
    # Layer 0 is flagged (r 6.35, reduce), layer 2 clearly reduce (r 16.8). The printed
    # override takes expand for 0 and leaves 2 to "auto".
    model, batch = pooled_conv(5, convs=2)
    p = hk.plan(model, batch, hk.Categorical())

    assert {n: i.close_call for n, i in p.layers.items()} == {"0": True, "2": False, "6": False}

    override = printed_override(str(p))

    assert override == {"0": "expand"}

    auto = hk.kfac(model, [batch], hk.Categorical())
    flipped = hk.kfac(model, [batch], hk.Categorical(), form=override)
    expand = hk.kfac(model, [batch], hk.Categorical(), form="expand")

    assert {n: k.form for n, k in auto.kron.items()} == {
        "0": "reduce",
        "2": "reduce",
        "6": "expand",
    }
    assert {n: k.form for n, k in flipped.kron.items()} == {
        "0": "expand",
        "2": "reduce",
        "6": "expand",
    }
    assert flipped.form == "per layer"

    for n in ("0", "6"):
        torch.testing.assert_close(flipped.kron[n].g, expand.kron[n].g)
        torch.testing.assert_close(flipped.kron[n].a, expand.kron[n].a)

    torch.testing.assert_close(flipped.kron["2"].g, auto.kron["2"].g)
    torch.testing.assert_close(flipped.kron["2"].a, auto.kron["2"].a)

    replanned = hk.plan(model, batch, hk.Categorical(), form=override)

    assert {n: i.form for n, i in replanned.layers.items()} == {
        "0": "expand",
        "2": "reduce",
        "6": "expand",
    }
    assert replanned.form == "auto"


@pytest.mark.parametrize("call", ["kfac", "plan"])
def test_form_mapping_refuses_an_unknown_layer_or_form(call):
    model, batch = pooled_conv(3)

    def run(form):
        if call == "kfac":
            return hk.kfac(model, [batch], hk.Categorical(), form=form)

        return hk.plan(model, batch, hk.Categorical(), form=form)

    with pytest.raises(hk.ConfigurationError, match=r"'conv'.*\['0', '4'\]"):
        run({"conv": "expand"})

    with pytest.raises(hk.ConfigurationError, match="form"):
        run({"0": "auto"})

    with pytest.raises(hk.ConfigurationError, match="form"):
        run({"0": "reduced"})


def test_form_mapping_is_kfac_only():
    model, batch = pooled_conv(3)

    with pytest.raises(hk.ConfigurationError, match="kfac"):
        hk.plan(model, batch, hk.Categorical(), method="diagonal", form={"0": "expand"})


def test_layer_info_and_memory():
    p = plan_of("mlp")

    one = {"coherence": 1.0, "form": "expand"}
    assert p.layers["0"] == hk.LayerInfo("Linear", 1, 6 * 16 + 16, 7, 16, "none", **one)
    assert p.layers["2"] == hk.LayerInfo("Linear", 1, 16 * 10 + 10, 17, 10, "none", **one)
    assert p.memory == (7**2 + 16**2 + 17**2 + 10**2) * 8
    assert p.event_axes == (1,)

    d = plan_of("mlp", method="diagonal", dtype=torch.float32)

    assert d.memory == (6 * 16 + 16 + 16 * 10 + 10) * 4

    conv = plan_of("cnn").layers["0"]

    assert (conv.positions, conv.a, conv.g) == (36, 2 * 9 + 1, 4)


def test_layer_masks_are_reported():
    enc = plan_of("encoder")

    assert {n: i.mask for n, i in enc.layers.items()} == {
        **dict.fromkeys(ATTENTION, "position_mask"),
        "head": "none",
    }

    seg = plan_of("segmentation")

    assert seg.layers["0"].mask == "output"
    assert seg.layers["2"].mask == "examples with a kept output"
    assert seg.layers["5"].mask == "output"

    lm = plan_of("lm")

    assert {i.mask for i in lm.layers.values()} == {"position_mask and output"}


def test_overrides():
    p = plan_of("mlp", layers=["2"], fisher="empirical", form="expand")

    assert list(p.layers) == ["2"]
    assert p.uncovered == {"0.weight": "not in layers", "0.bias": "not in layers"}
    assert (p.fisher, p.fisher_reason) == ("empirical", "given")
    assert (p.form, p.form_reason) == ("expand", "given")
    assert p.backward_passes == 1

    mc = plan_of("mlp", fisher="mc", mc_samples=3)

    assert (mc.fisher, mc.mc_samples, mc.backward_passes) == ("mc", 3, 3)


@pytest.mark.parametrize("name", list(EXPECTED))
def test_str_lists_layers_uncovered_and_choices(name):
    p = plan_of(name)
    text = str(p)

    for layer in p.layers:
        assert layer in text

    for param, reason in p.uncovered.items():
        assert param in text and reason in text

    assert p.fisher in text and p.fisher_reason in text
    assert str(p.backward_passes) in text
    assert "backward passes" in text


def test_str_reads_as_a_table():
    text = str(plan_of("encoder"))
    lines = text.splitlines()

    assert lines[0].startswith("hk.plan: kfac")
    assert any(line.split()[:2] == ["layer", "type"] for line in lines)
    assert any(line.split()[:3] == ["q", "Linear", "5"] for line in lines)
    assert len(lines) < 30


def test_plan_computes_no_hessian():
    # The diagonal's plan builds no output factor; KFAC's builds them once, for one backward
    # pass that estimates each layer's coherence.
    case = use_cases.mlp()
    calls = []

    class Counting(hk.Categorical):
        def factors(self, *args, **kw):
            calls.append(1)
            return super().factors(*args, **kw)

    hk.plan(case.model, case.batches[0], Counting(), method="diagonal")

    assert calls == []

    hk.plan(case.model, case.batches[0], Counting())

    assert calls == [1]


def test_probe_leaves_the_model_alone():
    # BatchNorm in train mode updates its running stats in a forward; the probe uses clones.
    case = use_cases.cnn()
    model = case.model.train()
    before = {k: v.clone() for k, v in model.state_dict().items()}

    hk.plan(model, case.batches[0], case.likelihood)

    after = model.state_dict()

    assert all(torch.equal(before[k], after[k]) for k in before)
    assert all(not m._forward_hooks for m in model.modules())


class Twice(nn.Module):
    """`fc` runs twice; `out` once."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(4, 4)
        self.out = nn.Linear(4, 3)
        self.unused = nn.Linear(4, 4)
        self.scale = nn.Parameter(torch.ones(4))

    def forward(self, x: Tensor) -> Tensor:
        return self.out(self.fc(torch.tanh(self.fc(x))) * self.scale)


def test_uncovered_reasons():
    model = Twice().double()
    x = torch.randn(3, 4, dtype=torch.float64)
    p = hk.plan(model, (x, torch.tensor([0, 1, 2])), hk.Categorical())

    assert list(p.layers) == ["out"]
    assert p.uncovered == {
        "scale": "no rule for Twice",
        "fc.weight": "ran 2 times",
        "fc.bias": "ran 2 times",
        "unused.weight": "ran 0 times",
        "unused.bias": "ran 0 times",
    }


def test_explicit_unknown_layer_says_what_to_pass():
    case = use_cases.mlp()

    with pytest.raises(hk.UnsupportedLayerError, match=r"'nope'.*Sequential.*'0', '2'"):
        hk.plan(case.model, case.batches[0], case.likelihood, layers=["nope"])


def test_from_hessian_refuses_mc():
    case = use_cases.mlp()

    def hessian(f, y):
        p = f.softmax(-1)
        return torch.diag_embed(p) - p[:, :, None] * p[:, None, :]

    lik = hk.FromHessian(hessian)

    with pytest.raises(hk.FactorError, match='fisher="exact"'):
        hk.plan(case.model, case.batches[0], lik, fisher="mc")

    assert hk.plan(case.model, case.batches[0], lik).fisher == "exact"


def test_from_hessian_where_the_default_is_mc_says_what_to_pass():
    case = use_cases.lm()

    def hessian(f, y):
        p = f.softmax(-1)
        return torch.diag_embed(p) - p[..., :, None] * p[..., None, :]

    with pytest.raises(hk.FactorError, match=r'fisher="exact".*800 backward passes'):
        hk.plan(case.model, case.batches[0], hk.FromHessian(hessian), **case.kwargs())


def test_empirical_without_targets_says_what_to_pass():
    case = use_cases.mlp()
    x, _ = case.batches[0]

    with pytest.raises(
        hk.FactorError, match=r'fisher="empirical" needs targets.*\(inputs, targets\)'
    ):
        hk.plan(case.model, (x, None), case.likelihood, fisher="empirical")

    # Exact factors need none.
    assert hk.plan(case.model, (x, None), case.likelihood).fisher == "exact"


def test_option_refusals():
    case = use_cases.mlp()
    batch = case.batches[0]

    with pytest.raises(ValueError, match="form"):
        hk.plan(case.model, batch, case.likelihood, method="diagonal", form="expand")

    with pytest.raises(ValueError, match="mc_samples"):
        hk.plan(case.model, batch, case.likelihood, mc_samples=0)

    with pytest.raises(hk.CaptureError, match="dict.*forward="):
        hk.plan(case.model, batch, case.likelihood, forward=lambda m, x: {"logits": m(x)})


def test_docstring_examples_run():
    for module in (hessiankit.defaults, hessiankit.front):
        result = doctest.testmod(module)

        assert result.attempted >= 1, module
        assert result.failed == 0, module


def test_public_names():
    for name in ["Batch", "LayerInfo", "Plan", "diagonal", "kfac", "plan"]:
        assert name in hk.__all__

    assert hk.__all__ == sorted(hk.__all__)


def test_explicit_layer_that_runs_other_than_once_is_refused():
    model = Twice().double()
    batch = (torch.randn(3, 4, dtype=torch.float64), torch.tensor([0, 1, 2]))

    for name, count in (("unused", 0), ("fc", 2)):
        with pytest.raises(hk.CaptureError, match=f"{name} ran {count} times"):
            hk.plan(model, batch, hk.Categorical(), layers=[name])


def test_str_names_the_mask_of_a_layer_with_other_positions():
    # Segmentation: the downsampled conv "2" has 16 positions, the output 64.
    rows = [line.split() for line in str(plan_of("segmentation")).splitlines()]
    row = next(r for r in rows if r[:3] == ["2", "Conv2d", "16"])

    assert " ".join(row).endswith("examples with a kept output")


@pytest.mark.parametrize("fisher", ["exact", "mc"])
def test_coherence_estimate_draws_on_the_batch_device(monkeypatch, fisher):
    # The machine is CPU only, so a generator or a draw made without a device would still
    # work here and break on CUDA. Every generator and random draw that plan makes must name
    # the batch's device explicitly.
    case = use_cases.reward()
    made = []
    generator, randint = torch.Generator, torch.randint

    def recording_generator(*args, **kw):
        made.append(("Generator", kw.get("device")))
        return generator(*args, **kw)

    def recording_randint(*args, **kw):
        made.append(("randint", kw.get("device")))
        return randint(*args, **kw)

    monkeypatch.setattr(torch, "Generator", recording_generator)
    monkeypatch.setattr(torch, "randint", recording_randint)
    p = hk.plan(case.model, case.batches[0], case.likelihood, fisher=fisher, **case.kwargs())

    assert p.layers["2"].coherence is not None
    assert {kind for kind, _ in made} >= {"Generator", "randint"}
    assert all(torch.device(d) == case.batches[0][0].device for _, d in made if d is not None), made
    assert None not in [d for _, d in made], made
