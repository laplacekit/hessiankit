"""No silent pitfalls in the calls themselves: train mode, out-of-range targets, the Fisher
actually used, error classes, options that only apply with another one, `__version__`."""

import pathlib
import re
import tomllib
import warnings

import pytest
import torch
import use_cases
from nets import make
from torch import nn

import hessiankit as hk

DT = torch.float64
ROOT = pathlib.Path(__file__).parents[1]


def mlp_case(train: bool = False):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)).to(DT)
    model.train(train)
    batch = (torch.randn(6, 4, dtype=DT), torch.randint(0, 3, (6,)))

    return model, batch


def categorical(f):
    return hk.categorical(f, kind="exact")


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


@pytest.mark.parametrize("method", ["kfac", "diagonal", "estimate"])
def test_front_door_warns_once_in_training_mode(method):
    model, batch = mlp_case(train=True)
    calls = {
        "kfac": lambda: hk.kfac(model, [batch, batch], hk.Categorical()),
        "diagonal": lambda: hk.diagonal(model, [batch, batch], hk.Categorical()),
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

    with pytest.raises(hk.FactorError, match=r"\[0, 1\]"):
        hk.bernoulli(torch.zeros(4, 1), kind=fisher, targets=y.float())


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
