"""Typos, wrong types and edge cases get a clear error or the right result, never another
computation."""

import pytest
import torch
from nets import make
from torch import Tensor, nn

import hessiankit as hk

DT = torch.float64


def mlp_case():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)).to(DT).eval()
    batch = (torch.randn(6, 4, dtype=DT), torch.randint(0, 3, (6,)))

    return model, batch


def categorical(f):
    return hk.categorical(f, kind="exact")


# Literal options ------------------------------------------------------------------------


@pytest.mark.parametrize("kfac", ["expnad", True, "Expand"])
def test_compute_refuses_an_unknown_kfac(kfac):
    net = make("mlp")

    with pytest.raises(ValueError, match="kfac must be None, 'expand' or 'reduce'"):
        hk.compute(net.model, None, net.x, categorical, layers=net.layers, kfac=kfac)


@pytest.mark.parametrize(
    ("option", "value"),
    [("form", "reduced"), ("form", True), ("fisher", "Exact"), ("fisher", "mcmc")],
)
def test_front_door_refuses_an_unknown_option(option, value):
    model, batch = mlp_case()

    for call in (hk.kfac, hk.diagonal, hk.plan):
        if call is hk.diagonal and option == "form":
            continue

        data = batch if call is hk.plan else [batch]

        with pytest.raises(ValueError, match=f"{option} must be one of .*'auto'"):
            call(model, data, hk.Categorical(), **{option: value})


def test_plan_refuses_an_unknown_method():
    model, batch = mlp_case()

    with pytest.raises(ValueError, match="method must be one of 'kfac', 'ekfac', 'diagonal'"):
        hk.plan(model, batch, hk.Categorical(), method="diag")


def test_from_hessian_refuses_an_unknown_grouping():
    lik = hk.FromHessian(lambda f, y: torch.eye(2).expand(f.shape[0], 3, 2, 2))

    with pytest.raises(ValueError, match="grouping must be one of"):
        lik.factors(torch.randn(4, 3, 2), None, fisher="exact", grouping="column")


# FromHessian with a zero eigenvalue ------------------------------------------------------


def softmax_hessian(f: Tensor, y: Tensor | None) -> Tensor:
    """The cross-entropy's Hessian in the logits: PSD, with a zero eigenvalue."""

    p = f.softmax(-1)

    return torch.diag_embed(p) - p.unsqueeze(-1) * p.unsqueeze(-2)


@pytest.mark.parametrize("seed", range(5))
def test_from_hessian_psd_with_a_zero_eigenvalue_works_with_kfac(seed):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 5)).to(DT).eval()
    batch = (torch.randn(16, 4, dtype=DT), None)

    got = hk.kfac(model, [batch], hk.FromHessian(softmax_hessian), fisher="exact").kron
    want = hk.kfac(model, [batch], hk.Categorical(), fisher="exact").kron

    for name in ("0", "2"):
        torch.testing.assert_close(got[name].g, want[name].g, rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_from_dense_signs_are_positive_for_a_psd_hessian(dtype):
    torch.manual_seed(0)
    p = torch.randn(64, 10, dtype=dtype).softmax(-1)
    h = torch.diag_embed(p) - p.unsqueeze(-1) * p.unsqueeze(-2)

    assert bool((hk.from_dense(h, (10,)).signs == 1).all())

    # A clearly negative eigenvalue keeps its sign.
    neg = hk.from_dense(-torch.eye(3, dtype=dtype).expand(2, 3, 3), (3,))
    assert bool((neg.signs == -1).all())


# Default layers the output doesn't depend on ---------------------------------------------


class AuxHead(nn.Module):
    """Returns a dict with an auxiliary head that the chosen output doesn't use."""

    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Linear(4, 8)
        self.out = nn.Linear(8, 3)
        self.aux = nn.Linear(8, 2)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        h = torch.relu(self.body(x))

        return {"out": self.out(h), "aux": self.aux(h)}


def aux_case():
    torch.manual_seed(0)
    model = AuxHead().to(DT).eval()
    batch = (torch.randn(6, 4, dtype=DT), torch.randint(0, 3, (6,)))

    return model, batch


def pick(m: nn.Module, x: Tensor) -> Tensor:
    return m(x)["out"]


def test_default_leaves_out_layers_the_output_does_not_depend_on():
    model, batch = aux_case()
    before = {k: v.clone() for k, v in model.state_dict().items()}

    plan = hk.plan(model, batch, hk.Categorical(), forward=pick)
    result = hk.kfac(model, [batch], hk.Categorical(), forward=pick)

    assert list(plan.layers) == ["body", "out"]
    assert list(result.kron) == ["body", "out"]
    reason = "the output doesn't depend on it"
    assert plan.uncovered == {"aux.weight": reason, "aux.bias": reason}
    assert result.uncovered == plan.uncovered
    assert "aux.weight  the output doesn't depend on it" in str(plan)

    # The probe changed nothing, and left no gradient behind.
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k])

    assert all(p.grad is None for p in model.parameters())


def test_explicit_layer_the_output_does_not_depend_on_is_refused_with_a_hint():
    model, batch = aux_case()

    for call, data in ((hk.plan, batch), (hk.kfac, [batch]), (hk.diagonal, [batch])):
        with pytest.raises(hk.CaptureError, match="doesn't depend on aux; leave it out"):
            call(model, data, hk.Categorical(), forward=pick, layers=["body", "aux"])


# Training mode ---------------------------------------------------------------------------


def test_plan_notes_training_mode():
    model, batch = mlp_case()
    note = "call model.eval() first"

    assert note not in str(hk.plan(model, batch, hk.Categorical()))

    model[1].train()  # one submodule in training mode is enough
    plan = hk.plan(model, batch, hk.Categorical())
    assert plan.training
    assert note in str(plan)
    assert "batch statistics couple the examples and dropout is random" in str(plan)


# Smaller refusals ------------------------------------------------------------------------


def test_bernoulli_empirical_refuses_targets_outside_0_1():
    f = torch.randn(4, 1, dtype=DT)

    with pytest.raises(hk.FactorError, match=r"labels in \[0, 1\]"):
        hk.bernoulli(f, kind="empirical", targets=torch.tensor([[1.0], [2.0], [0.0], [1.0]]))

    with pytest.raises(hk.FactorError, match=r"labels in \[0, 1\]"):
        hk.Bernoulli().factors(f, torch.full((4, 1), -100.0), fisher="empirical")

    # Soft labels and void labels with ignore_index pass.
    hk.bernoulli(f, kind="empirical", targets=torch.tensor([[0.3], [1.0], [0.0], [0.5]]))
    y = torch.tensor([[1.0], [-100.0], [0.0], [1.0]])
    hk.Bernoulli(ignore_index=-100).factors(f, y, fisher="empirical")


@pytest.mark.parametrize("bad", [float("nan"), -1.0])
def test_weights_refuse_nan_and_negative(bad):
    net = make("mlp")
    w = torch.ones(5, dtype=DT)
    w[2] = bad

    with pytest.raises(hk.FactorError, match="negative or NaN"):
        hk.compute(net.model, None, net.x, categorical, layers=net.layers, kfac="expand", weights=w)


def test_dict_batch_gets_a_hint():
    model, (x, y) = mlp_case()

    with pytest.raises(ValueError, match=r'\(\(b, b\["labels"\]\) for b in loader\)'):
        hk.kfac(model, [{"x": x, "labels": y}], hk.Categorical())


def test_all_frozen_model_says_no_parameter_requires_grad():
    model, batch = mlp_case()
    model.requires_grad_(False)

    with pytest.raises(hk.FactorError, match="no parameter of Sequential requires grad"):
        hk.kfac(model, [batch], hk.Categorical())


@pytest.mark.parametrize("bad", [hk.Categorical, "categorical", None])
def test_likelihood_must_be_an_instance(bad):
    model, batch = mlp_case()
    match = r"hk.Categorical\(\)"

    for call, data in ((hk.kfac, [batch]), (hk.diagonal, [batch]), (hk.plan, batch)):
        with pytest.raises(TypeError, match=match):
            call(model, data, bad)


def test_gaussian_on_n_says_to_return_n_1():
    with pytest.raises(hk.FactorError, match=r"return \[N, 1\]"):
        hk.Gaussian().event_axes(torch.randn(5))

    model = nn.Linear(3, 1).to(DT).eval()
    batch = (torch.randn(5, 3, dtype=DT), torch.randn(5, dtype=DT))

    with pytest.raises(hk.FactorError, match=r"return \[N, 1\]"):
        hk.kfac(model, [batch], hk.Gaussian(), forward=lambda m, x: m(x).squeeze(-1))


class KeywordCall(nn.Module):
    """Calls its second layer with a keyword argument."""

    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(4, 8)
        self.b = nn.Linear(8, 3)

    def forward(self, x: Tensor) -> Tensor:
        return self.b(input=torch.relu(self.a(x)))


def test_layer_called_with_keywords_is_uncovered_or_refused():
    torch.manual_seed(0)
    model = KeywordCall().to(DT).eval()
    batch = (torch.randn(6, 4, dtype=DT), torch.randint(0, 3, (6,)))

    plan = hk.plan(model, batch, hk.Categorical())
    assert list(plan.layers) == ["a"]
    assert plan.uncovered["b.weight"] == "its input is not the first positional tensor"

    with pytest.raises(hk.CaptureError, match="b: needs its input as the first positional"):
        hk.plan(model, batch, hk.Categorical(), layers=["a", "b"])


class Unbatched(nn.Module):
    """A Linear on one unbatched vector `[4]`, which its rule refuses."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 2)
        self.head = nn.Linear(4, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(x) * self.lin(x[0]).sum()


def test_plan_with_explicit_layers_runs_the_rule_check():
    torch.manual_seed(0)
    model = Unbatched().to(DT).eval()
    batch = (torch.randn(5, 4, dtype=DT), torch.randn(5, 1, dtype=DT))

    plan = hk.plan(model, batch, hk.Gaussian())
    assert list(plan.layers) == ["head"]
    assert plan.uncovered["lin.weight"].startswith("its rule refuses its input")

    with pytest.raises(hk.UnsupportedLayerError, match=r"lin: Linear input must be \[N, D\]"):
        hk.plan(model, batch, hk.Gaussian(), layers=["lin", "head"])
