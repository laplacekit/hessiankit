"""No silent pitfalls in the calls themselves: train mode, out-of-range targets, the Fisher
actually used, error classes, options that only apply with another one, `__version__`."""

import pathlib
import re
import tomllib
import warnings

import pytest
import torch
import use_cases
from nets import categorical, make, mlp_case
from torch import nn

import hessiankit as hk

DT = torch.float64
ROOT = pathlib.Path(__file__).parents[1]


def training_warnings(record):
    return [
        w
        for w in record
        if issubclass(w.category, hk.HessiankitWarning) and "training mode" in str(w.message)
    ]


# Error classes ---------------------------------------------------------------------------


def test_error_classes_subclass_the_builtins():
    assert issubclass(hk.ConfigurationError, hk.HessiankitError)
    assert issubclass(hk.ConfigurationError, ValueError)
    assert issubclass(hk.ArgumentTypeError, hk.HessiankitError)
    assert issubclass(hk.ArgumentTypeError, TypeError)


def test_no_bare_value_or_type_error_is_raised():
    src = ROOT / "src" / "hessiankit"
    bad = [
        f"{p.name}:{i}"
        for p in src.rglob("*.py")
        for i, line in enumerate(p.read_text().splitlines(), 1)
        if re.search(r"raise (ValueError|TypeError)\b", line)
    ]

    assert not bad


@pytest.mark.parametrize(
    ("call", "error"),
    [
        (lambda m, b: hk.kfac(m, [b], hk.Categorical(), fisher="Exact"), hk.ConfigurationError),
        (lambda m, b: hk.kfac(m, [], hk.Categorical()), hk.ConfigurationError),
        (lambda m, b: hk.kfac(m, [b[0]], hk.Categorical()), hk.ConfigurationError),
        (lambda m, b: hk.kfac(m, [b], hk.Categorical), hk.ArgumentTypeError),
        (lambda m, b: hk.kfac(m, [b], "categorical"), hk.ArgumentTypeError),
        (lambda m, b: hk.plan(m, b, hk.Categorical(), method="diag"), hk.ConfigurationError),
        (lambda m, b: hk.plan(m, b, hk.Categorical(), mc_samples=0), hk.ConfigurationError),
        (lambda m, b: hk.estimate(m, [b], hk.Categorical(), {}), hk.ConfigurationError),
        (lambda m, b: hk.estimate(m, [b], hk.Categorical(), [1]), hk.ArgumentTypeError),
        (lambda m, b: hk.estimate(m, [b], hk.Categorical(), {"x": 1}), hk.ArgumentTypeError),
        (lambda m, b: hk.categorical(torch.zeros(2, 3), kind="mcmc"), hk.ConfigurationError),
        (
            lambda m, b: hk.gaussian(torch.zeros(2, 3), kind="exact", grouping="rows"),
            hk.ConfigurationError,
        ),
        (
            lambda m, b: hk.bernoulli(torch.zeros(2, 3), kind="mc", mc_samples=0),
            hk.ConfigurationError,
        ),
        (lambda m, b: hk.KFAC("expnad"), hk.ConfigurationError),
        (lambda m, b: hk.KFAC(a_positions="some"), hk.ConfigurationError),
        (lambda m, b: hk.KFAC(conv_groups="mean"), hk.ConfigurationError),
        (lambda m, b: hk.Diagonal(0), hk.ConfigurationError),
        (lambda m, b: hk.compute(m, None, b[0], categorical, layers=["0"]), hk.ConfigurationError),
        (
            lambda m, b: hk.compute(m, None, b[0], categorical, layers=["0", "0"], diagonal=True),
            hk.ConfigurationError,
        ),
        (
            lambda m, b: hk.compute(
                m, {"nope": torch.zeros(1)}, b[0], categorical, layers=["0"], diagonal=True
            ),
            hk.ConfigurationError,
        ),
        (
            lambda m, b: hk.compute(m, None, b[0], categorical, layers=["0"], kfac="expnad"),
            hk.ConfigurationError,
        ),
        (
            lambda m, b: hk.FromHessian(lambda f, y: f).factors(
                torch.zeros(2, 3), None, fisher="exact", grouping="rows"
            ),
            hk.ConfigurationError,
        ),
    ],
)
def test_configuration_errors_are_hessiankit_errors(call, error):
    model, batch = mlp_case()

    with pytest.raises(error) as info:
        call(model, batch)

    assert isinstance(info.value, hk.HessiankitError)


def test_version():
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())

    assert hk.__version__ == meta["project"]["version"]


# Train mode ------------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["kfac", "diagonal", "ekfac", "dense", "estimate"])
def test_front_door_warns_once_in_training_mode(method):
    model, batch = mlp_case(train=True)
    calls = {
        "kfac": lambda: hk.kfac(model, [batch, batch], hk.Categorical()),
        "diagonal": lambda: hk.diagonal(model, [batch, batch], hk.Categorical()),
        "ekfac": lambda: hk.ekfac(model, [batch, batch], hk.Categorical()),
        "dense": lambda: hk.dense(model, [batch, batch], hk.Categorical()),
        "estimate": lambda: hk.estimate(
            model, [batch, batch], hk.Categorical(), {"d": hk.Diagonal()}
        ),
    }

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        calls[method]()

    found = training_warnings(record)

    assert len(found) == 1
    message = str(found[0].message)
    assert "batch statistics couple the examples" in message
    assert "dropout is random" in message
    assert "model.eval()" in message


def test_front_door_warns_when_only_a_submodule_is_in_training_mode():
    model, batch = mlp_case()
    model[2].train()

    with pytest.warns(hk.HessiankitWarning, match="training mode.*'2'"):
        hk.kfac(model, [batch], hk.Categorical())


def test_compute_warns_once_in_training_mode():
    model, batch = mlp_case(train=True)

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        hk.compute(model, None, batch[0], categorical, layers=["0", "2"], diagonal=True)

    assert len(training_warnings(record)) == 1


@pytest.mark.parametrize("method", ["kfac", "diagonal", "compute"])
def test_no_warning_in_eval_mode(method):
    model, batch = mlp_case()

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        if method == "compute":
            hk.compute(model, None, batch[0], categorical, layers=["0"], diagonal=True)
        else:
            getattr(hk, method)(model, [batch], hk.Categorical())


# Out-of-range targets --------------------------------------------------------------------


@pytest.mark.parametrize("fisher", ["exact", "mc", "empirical"])
@pytest.mark.parametrize("void", [255, -100, 3])
def test_categorical_refuses_a_label_out_of_range(fisher, void):
    model, (x, y) = mlp_case()
    y = y.clone()
    y[1] = void

    for call in (hk.kfac, hk.diagonal):
        with pytest.raises(hk.FactorError, match=r"\[0, 3\).*ignore_index="):
            call(model, [(x, y)], hk.Categorical(), fisher=fisher)


def test_categorical_with_ignore_index_takes_its_void_label_only():
    model, (x, y) = mlp_case()
    y = y.clone()
    y[1] = 255

    hk.kfac(model, [(x, y)], hk.Categorical(ignore_index=255))
    y[2] = -1

    with pytest.raises(hk.FactorError, match=r"\[0, 3\)"):
        hk.kfac(model, [(x, y)], hk.Categorical(ignore_index=255))


@pytest.mark.parametrize("kind", ["exact", "mc", "empirical"])
def test_categorical_helper_checks_targets_whenever_given(kind):
    f = torch.zeros(4, 3, dtype=DT)

    with pytest.raises(hk.FactorError, match=r"\[0, 3\)"):
        hk.categorical(f, kind=kind, targets=torch.tensor([0, 1, 2, 255]))

    with pytest.raises(hk.FactorError, match="shape"):
        hk.categorical(f, kind=kind, targets=torch.tensor([0, 1, 2]))

    with pytest.raises(hk.FactorError, match="integer class indices"):
        hk.categorical(f, kind=kind, targets=torch.tensor([0.0, 1.0, 2.0, 1.0]))


@pytest.mark.parametrize("fisher", ["exact", "mc", "empirical"])
def test_bernoulli_refuses_targets_outside_zero_one(fisher):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 1)).to(DT).eval()
    x = torch.randn(4, 4, dtype=DT)
    y = torch.tensor([[1.0], [0.0], [2.0], [1.0]], dtype=DT)

    with pytest.raises(hk.FactorError, match=r"\[0, 1\].*ignore_index="):
        hk.diagonal(model, [(x, y)], hk.Bernoulli(), fisher=fisher)

    y[2] = -100
    hk.diagonal(model, [(x, y)], hk.Bernoulli(ignore_index=-100), fisher=fisher)

    with pytest.raises(hk.FactorError, match=r"labels in \[0, 1\]"):
        hk.bernoulli(torch.zeros(4, 1), kind=fisher, targets=y.float())

    with pytest.raises(hk.FactorError, match=r"labels in \[0, 1\]"):
        hk.Bernoulli().factors(torch.zeros(4, 1, dtype=DT), y, fisher=fisher)

    # Soft labels pass.
    soft = torch.tensor([[0.3], [1.0], [0.0], [0.5]], dtype=DT)
    hk.bernoulli(torch.zeros(4, 1, dtype=DT), kind=fisher, targets=soft)


# The Fisher actually used ----------------------------------------------------------------


def test_result_records_the_fisher_and_the_form():
    model, batch = mlp_case()

    kron = hk.kfac(model, [batch], hk.Categorical())
    mc = hk.kfac(model, [batch], hk.Categorical(), fisher="mc", mc_samples=3)
    diag = hk.diagonal(model, [batch], hk.Categorical())
    est = hk.estimate(model, [batch], hk.Categorical(), {"d": hk.Diagonal()}, fisher="empirical")
    by_hand = hk.compute(model, None, batch[0], categorical, layers=["0"], kfac="expand")

    assert (kron.fisher, kron.mc_samples, kron.form) == ("exact", None, "expand")
    assert (mc.fisher, mc.mc_samples, mc.form) == ("mc", 3, "expand")
    assert (diag.fisher, diag.mc_samples, diag.form) == ("exact", None, None)
    assert (est.fisher, est.mc_samples, est.form) == ("empirical", None, None)
    assert (by_hand.fisher, by_hand.mc_samples, by_hand.form) == (None, None, None)


def test_result_records_the_automatic_switch_to_mc():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 100)).to(DT).eval()
    batch = (torch.randn(3, 4, dtype=DT), torch.randint(0, 100, (3,)))

    result = hk.diagonal(model, [batch], hk.Categorical())

    assert (result.fisher, result.mc_samples) == ("mc", hk.MC_SAMPLES["diagonal"])


def test_result_form_says_per_layer_when_the_forms_differ():
    case = use_cases.pooled_cnn()
    result = hk.kfac(case.model, case.batches, case.likelihood, **case.kwargs())
    forms = {k.form for k in result.kron.values()}

    assert forms == {"expand", "reduce"}
    assert result.form == "per layer"


def test_result_add_keeps_equal_records_and_refuses_different_ones():
    model, batch = mlp_case()
    exact = hk.diagonal(model, [batch], hk.Categorical())
    mc = hk.diagonal(model, [batch], hk.Categorical(), fisher="mc")

    assert (exact + exact).fisher == "exact"
    assert ((mc + mc).fisher, (mc + mc).mc_samples) == ("mc", hk.MC_SAMPLES["diagonal"])

    for r in (hk.Result() + mc, mc + hk.Result()):
        assert (r.fisher, r.mc_samples, r.form) == (mc.fisher, mc.mc_samples, mc.form)

    with pytest.raises(hk.FactorError, match="fisher: .*fisher='exact' .*fisher='mc'"):
        exact + mc

    with pytest.raises(hk.FactorError, match="mc_samples: .*mc_samples=32 .*mc_samples=2"):
        mc + hk.diagonal(model, [batch], hk.Categorical(), fisher="mc", mc_samples=2)


def test_result_add_refuses_a_compute_result_with_a_front_door_one():
    model, batch = mlp_case()
    front = hk.kfac(model, [batch], hk.Categorical())
    by_hand = hk.compute(model, None, batch[0], categorical, layers=["0", "2"], kfac="expand")

    for a, b in ((by_hand, front), (front, by_hand)):
        with pytest.raises(hk.FactorError, match="fisher='exact' .*records none.*compute"):
            a + b

    # compute results add among themselves, unrecorded.
    assert (by_hand + by_hand).fisher is None


def test_result_add_takes_a_form_from_one_side_and_refuses_different_forms():
    model, batch = mlp_case()
    expand = hk.kfac(model, [batch], hk.Categorical(), form="expand")
    reduce = hk.kfac(model, [batch], hk.Categorical(), form="reduce", layers=["2"])
    diag = hk.diagonal(model, [batch], hk.Categorical())

    assert (expand + diag).form == "expand"
    assert (diag + expand).form == "expand"

    with pytest.raises(hk.FactorError, match="form: .*'expand' and the other 'reduce'"):
        expand + reduce


# Options that need kfac= ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("option", "value"), [("a_positions", "support"), ("conv_groups", "average")]
)
def test_compute_refuses_a_kfac_option_without_kfac(option, value):
    net = make("mlp")

    with pytest.raises(hk.ConfigurationError, match=f"{option}=.*hk.KFAC"):
        hk.compute(
            net.model,
            None,
            net.x,
            categorical,
            layers=net.layers,
            diagonal=True,
            **{option: value},
        )

    with pytest.raises(hk.ConfigurationError, match=f"{option}=.*hk.KFAC"):
        hk.compute(
            net.model,
            None,
            net.x,
            categorical,
            layers=net.layers,
            reductions={"kron": hk.KFAC()},
            **{option: value},
        )

    result = hk.compute(
        net.model, None, net.x, categorical, layers=net.layers, kfac="expand", **{option: value}
    )

    assert result.kron


# Plan's memory ---------------------------------------------------------------------------


class _Failing:
    requires = hk.Requirements()

    def __init__(self, error):
        self.error = error

    def init(self, layer):
        raise self.error

    def update(self, state, c):
        return state

    def merge(self, a, b):
        return a


class _NeedsData:
    """Reads a value in `init`, which a meta tensor doesn't have."""

    requires = hk.Requirements()

    def init(self, layer):
        zero = torch.zeros((), dtype=layer.dtype, device=layer.device)

        return torch.zeros(int(zero.item()) + 1, dtype=layer.dtype, device=layer.device)

    def update(self, state, c):
        return state

    def merge(self, a, b):
        return a + b


def test_plan_memory_shows_an_init_error():
    model, batch = mlp_case()
    p = hk.plan(model, batch, hk.Categorical(), reductions={"bad": _Failing(KeyError("boom"))})

    assert p.memory is None
    assert "reductions['bad'].init raised KeyError: 'boom'" in str(p)


def test_plan_memory_is_unknown_on_the_meta_device():
    model, batch = mlp_case()
    p = hk.plan(model, batch, hk.Categorical(), reductions={"data": _NeedsData()})

    assert p.memory is None
    assert "doesn't run on the meta device" in str(p)


# Layer.num_parameters --------------------------------------------------------------------


def test_layer_num_parameters():
    layer = hk.Layer(
        name="0",
        module=nn.Linear(4, 3),
        weight_shape=(3, 4),
        d_in=4,
        d_out=3,
        groups=1,
        has_bias=True,
        dtype=DT,
        device=torch.device("cpu"),
    )

    assert layer.num_parameters == 15
    assert not hasattr(layer, "parameters")


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"fisher": "exact", "mc_samples": 8}, r'mc_samples applies to fisher="mc" only'),
        ({"fisher": "empirical", "mc_samples": 8}, r'mc_samples applies to fisher="mc" only'),
        ({"mc_samples": True}, "mc_samples must be an int"),
        ({"fisher": "mc", "mc_samples": 2.0}, "mc_samples must be an int"),
    ],
)
def test_mc_samples_without_mc_is_refused(kw, match):
    model, batch = mlp_case()

    for call in (hk.kfac, hk.diagonal):
        with pytest.raises(hk.ConfigurationError, match=match):
            call(model, [batch], hk.Categorical(), **kw)

    with pytest.raises(hk.ConfigurationError, match=match):
        hk.plan(model, batch, hk.Categorical(), **kw)


def test_mc_samples_with_auto_or_mc_still_runs():
    model, batch = mlp_case()

    assert hk.kfac(model, [batch], hk.Categorical(), fisher="mc", mc_samples=3).mc_samples == 3
    assert hk.kfac(model, [batch], hk.Categorical(), mc_samples=3).fisher == "exact"


def test_a_sum_of_two_coherences_has_none():
    # Each batch's r is its own; their sum's r is unknown, so it is None, not the left one.
    z = torch.zeros(2, 2, dtype=DT)
    w = torch.ones((), dtype=DT)
    a = hk.LayerKron(z, z, w, form="expand", coherence=0.5)
    b = hk.LayerKron(z, z, w, form="expand", coherence=1.5)

    assert (a + b).coherence is None
    assert (a + a).coherence == 0.5
    assert (a + hk.LayerKron(z, z, w, form="expand")).coherence == 0.5
    assert (hk.LayerKron(z, z, w) + b).coherence == 1.5


def test_a_first_batch_without_signal_warns_that_the_form_was_not_measured():
    # All weights 0 on the first batch: no layer's output gradients count, so r is
    # undefined and the form falls back to expand. That must not pass silently.
    model, (x, y) = mlp_case()
    zero = torch.zeros(6, dtype=DT)
    batches = [(x, y, zero), (x, y)]

    with pytest.warns(
        hk.HessiankitWarning, match=r"^[02]: .*could not be measured.*form="
    ) as caught:
        r = hk.kfac(model, batches, hk.Categorical())

    assert {str(w.message).split(":")[0] for w in caught} >= {"0", "2"}
    assert {k.form for k in r.kron.values()} == {"expand"}

    with warnings.catch_warnings():
        warnings.simplefilter("error", hk.HessiankitWarning)
        hk.kfac(model, batches, hk.Categorical(), form="expand")
        hk.kfac(model, [(x, y)], hk.Categorical())


def test_shards_with_different_forms_name_the_route_that_adds_up():
    # Pooled conv: the first shard picks reduce for the conv and expand for the head; a
    # second shard with form="expand" can't be added, and the error names hk.estimate with
    # the first shard's forms, which can.
    class Pooled(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c = nn.Conv2d(1, 4, 3, padding=1)
            self.h = nn.Linear(4, 3)

        def forward(self, x):
            return self.h(torch.relu(self.c(x)).mean((2, 3)))

    torch.manual_seed(0)
    model = Pooled().to(DT).eval()
    x = torch.randn(32, 1, 6, 6, dtype=DT)
    y = torch.randint(0, 3, (32,))
    first = hk.kfac(model, [(x[:16], y[:16])], hk.Categorical())
    other = hk.kfac(model, [(x[16:], y[16:])], hk.Categorical(), form="expand")

    assert first.form == "per layer"

    with pytest.raises(hk.FactorError, match=r"hk\.estimate.*hk\.KFAC.*a_positions=\"support\""):
        first + other

    forms = {name: k.form for name, k in first.kron.items()}
    rest = hk.estimate(
        model,
        [(x[16:], y[16:])],
        hk.Categorical(),
        {"kron": hk.KFAC(forms, a_positions="support")},
    )
    both = first + rest
    whole = hk.estimate(
        model, [(x, y)], hk.Categorical(), {"kron": hk.KFAC(forms, a_positions="support")}
    )

    for name in forms:
        torch.testing.assert_close(both.kron[name].a, whole.kron[name].a)
        torch.testing.assert_close(both.kron[name].g, whole.kron[name].g)


# A reduce form that cancels, in compute ----------------------------------------------------


def reward_compute(**kw) -> hk.Result:
    """`compute` on the first batch of the reward pairs, whose head's gradients cancel."""

    case = use_cases.reward()
    x, y = case.batches[0]

    def run(p, inputs):
        r = torch.func.functional_call(case.model, p, (inputs,))

        return r[:, 0] - r[:, 1]

    return hk.compute(
        case.model,
        None,
        x,
        lambda f: hk.bernoulli(f, kind="empirical", targets=y),
        layers=["0", "2"],
        call=run,
        **kw,
    )


def cancel_messages(record) -> list[str]:
    return [
        str(w.message)
        for w in record
        if issubclass(w.category, hk.HessiankitWarning) and "cancel" in str(w.message)
    ]


@pytest.mark.parametrize(
    "kw,reduced",
    [
        ({"kfac": "reduce"}, ["0", "2"]),
        ({"reductions": {"kron": hk.KFAC("reduce")}}, ["0", "2"]),
        ({"reductions": {"mine": hk.KFAC({"2": "reduce", "0": "expand"})}}, ["2"]),
    ],
    ids=["kfac=", "reductions kron", "by layer, other name"],
)
def test_compute_warns_when_a_reduce_form_cancels(kw, reduced):
    # r(a) - r(b): every layer's output gradients sum to zero over the two answers, so
    # reduce's G is zero. compute warns once per layer in the reduce form, naming it and the
    # option to pass instead.
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = reward_compute(**kw)

    messages = cancel_messages(record)

    assert sorted(m.split(":")[0] for m in messages) == reduced, messages

    for m in messages:
        r = float(re.search(r"coherence r = ([0-9.]+)", m).group(1))
        assert r < hk.REDUCE_CANCEL_RATIO and 'kfac="expand"' in m, m

        # The head's two gradients are exactly opposite; the first layer's, through tanh,
        # nearly.
        assert r == 0 or not m.startswith("2:"), m

    assert all(w.filename == __file__ for w in record)
    assert set(result.extra) == set(kw.get("reductions", {})) - {"kron"}
    assert set(result.reductions) == set(result.extra)


@pytest.mark.parametrize(
    "kw", [{"kfac": "expand"}, {"diagonal": True}, {"reductions": {"kron": hk.KFAC("expand")}}]
)
def test_compute_is_silent_without_a_reduce_form(kw):
    with warnings.catch_warnings():
        warnings.simplefilter("error", hk.HessiankitWarning)
        reward_compute(**kw)


def test_compute_is_silent_when_reduce_does_not_cancel():
    # One position per example: r = 1, nothing cancels.
    net = make("mlp")

    with warnings.catch_warnings():
        warnings.simplefilter("error", hk.HessiankitWarning)
        hk.compute(net.model, None, net.x, categorical, layers=net.layers, kfac="reduce")
