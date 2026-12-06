"""Rules for the affine parameters of LayerNorm, RMSNorm, GroupNorm and BatchNorm."""

import math
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass

import pytest
import torch
import use_cases
from torch import Tensor, nn

import hessiankit as hk
from hessiankit.testing import check_reduction, dense_ggn

DT = torch.float64


@dataclass(frozen=True)
class Case:
    """A norm module, the shape of one example's input, and its channel layout.

    `trailing` is how many trailing axes hold the channels (LayerNorm, RMSNorm); `None`
    means the channels are axis 1 (GroupNorm, BatchNorm).
    """

    id: str
    make: object
    shape: tuple[int, ...]
    trailing: int | None


def batchnorm(cls, c: int) -> nn.Module:
    """A BatchNorm with random running statistics, in eval mode."""

    module = cls(c)
    module.running_mean.copy_(torch.randn(c))
    module.running_var.copy_(torch.rand(c) + 0.5)

    return module.eval()


CASES = [
    Case("layernorm", lambda: nn.LayerNorm(6), (6,), 1),
    Case("layernorm-positions", lambda: nn.LayerNorm(6), (3, 6), 1),
    Case("layernorm-two-axes", lambda: nn.LayerNorm((4, 5)), (3, 4, 5), 2),
    Case("layernorm-no-bias", lambda: nn.LayerNorm(6, bias=False), (3, 6), 1),
    Case("rmsnorm", lambda: nn.RMSNorm(6), (3, 6), 1),
    Case("rmsnorm-two-axes-eps", lambda: nn.RMSNorm((4, 5), eps=1e-3), (4, 5), 2),
    Case("groupnorm", lambda: nn.GroupNorm(2, 6), (6, 3, 3), None),
    Case("groupnorm-3-groups-1d", lambda: nn.GroupNorm(3, 6), (6, 5), None),
    Case("groupnorm-one-group", lambda: nn.GroupNorm(1, 6), (6, 4), None),
    Case("groupnorm-per-channel", lambda: nn.GroupNorm(6, 6), (6, 4), None),
    Case("groupnorm-no-positions", lambda: nn.GroupNorm(2, 6), (6,), None),
    Case("batchnorm1d", lambda: batchnorm(nn.BatchNorm1d, 6), (6,), None),
    Case("batchnorm1d-length", lambda: batchnorm(nn.BatchNorm1d, 6), (6, 5), None),
    Case("batchnorm2d", lambda: batchnorm(nn.BatchNorm2d, 6), (6, 3, 3), None),
    Case("batchnorm3d", lambda: batchnorm(nn.BatchNorm3d, 6), (6, 2, 2, 2), None),
]

IDS = [c.id for c in CASES]


def module_of(case: Case) -> nn.Module:
    """The case's module in float64, with random affine parameters."""

    torch.manual_seed(0)
    module = case.make().to(DT)

    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn_like(p))

    return module


def channels_last(case: Case, t: Tensor) -> Tensor:
    """A tensor shaped like the module's output as `[N, T, C]`, independent of the rules."""

    if case.trailing is not None:
        c = math.prod(t.shape[t.ndim - case.trailing :])

        return t.reshape(t.shape[0], -1, c)

    return t.reshape(t.shape[0], t.shape[1], -1).transpose(1, 2)


def x_hat(case: Case, module: nn.Module, x: Tensor) -> Tensor:
    """The normalized input as `[N, T, C]`: the output's derivative in the weight along ones.

    Each output entry is `weight[c] * x_hat + bias[c]`, so moving every weight entry by one
    moves it by `x_hat`.
    """

    weight = module.weight.detach()

    def out(w: Tensor) -> Tensor:
        return torch.func.functional_call(module, {"weight": w}, (x,))

    _, tangent = torch.func.jvp(out, (weight,), (torch.ones_like(weight),))

    return channels_last(case, tangent)


def net(case: Case) -> nn.Sequential:
    """The norm, tanh, then a linear head to 3 classes."""

    module = module_of(case)
    torch.manual_seed(1)
    head = nn.Linear(math.prod(case.shape), 3).to(DT)

    return nn.Sequential(module, nn.Tanh(), nn.Flatten(), head).eval()


def batch(case: Case, n: int = 5) -> tuple[Tensor, Tensor]:
    torch.manual_seed(2)

    return torch.randn(n, *case.shape, dtype=DT), torch.randint(0, 3, (n,))


# The canonical form against autograd ---------------------------------------------------------


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_rule_rebuilds_the_weight_and_bias_gradients(case):
    module = module_of(case)
    rule = hk.DEFAULT_RULES[type(module)]
    x = torch.randn(4, *case.shape, dtype=DT)
    out = module(x)
    g = torch.randn_like(out)

    rule.check(module, x, "norm")
    inputs = rule.inputs(module, x)
    grads = rule.grads(module, g)

    c = module.weight.numel()
    t = channels_last(case, out).shape[1]

    assert inputs.shape == (4, t, c, 1)
    assert grads.shape == (4, t, c)

    bias = getattr(module, "bias", None)
    params = [module.weight] + ([bias] if bias is not None else [])
    autograd = torch.autograd.grad(out, params, g)

    torch.testing.assert_close(
        torch.einsum("ntc,ntc->c", grads, inputs[..., 0]),
        autograd[0].reshape(-1),
        rtol=1e-12,
        atol=1e-12,
    )

    if bias is not None:
        torch.testing.assert_close(grads.sum((0, 1)), autograd[1].reshape(-1), rtol=1e-12, atol=0)


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_inputs_are_the_normalized_input(case):
    module = module_of(case)
    x = torch.randn(4, *case.shape, dtype=DT)
    inputs = hk.DEFAULT_RULES[type(module)].inputs(module, x)

    torch.testing.assert_close(inputs[..., 0], x_hat(case, module, x), rtol=1e-12, atol=1e-12)


def test_rules_satisfy_the_protocol_and_are_defaults():
    for cls, rule in [
        (nn.LayerNorm, hk.LayerNormRule),
        (nn.RMSNorm, hk.RMSNormRule),
        (nn.GroupNorm, hk.GroupNormRule),
        (nn.BatchNorm1d, hk.BatchNormRule),
        (nn.BatchNorm2d, hk.BatchNormRule),
        (nn.BatchNorm3d, hk.BatchNormRule),
    ]:
        assert isinstance(hk.DEFAULT_RULES[cls], rule)
        assert isinstance(rule(), hk.LayerRule)


def test_refusals_name_the_layer():
    with pytest.raises(hk.UnsupportedLayerError, match="blocks.0.norm"):
        hk.LayerNormRule().check(nn.Linear(6, 6), torch.randn(2, 6), "blocks.0.norm")

    with pytest.raises(hk.UnsupportedLayerError, match="blocks.0.norm.*\\[N, \\*positions, 6\\]"):
        hk.LayerNormRule().check(nn.LayerNorm(6), torch.randn(6), "blocks.0.norm")

    with pytest.raises(hk.UnsupportedLayerError, match="rms"):
        hk.RMSNormRule().check(nn.LayerNorm(6), torch.randn(2, 6), "rms")

    with pytest.raises(hk.UnsupportedLayerError, match="gn"):
        hk.GroupNormRule().check(nn.GroupNorm(2, 6), torch.randn(6), "gn")

    with pytest.raises(hk.UnsupportedLayerError, match="bn"):
        hk.BatchNormRule().check(nn.LayerNorm(6), torch.randn(2, 6), "bn")


# BatchNorm needs eval mode and running statistics -------------------------------------------


def test_batchnorm_in_train_mode_is_refused_by_its_rule():
    bn = nn.BatchNorm1d(6).train()

    with pytest.raises(hk.UnsupportedLayerError, match=r"features\.1.*model\.eval\(\)"):
        hk.BatchNormRule().check(bn, torch.randn(4, 6), "features.1")

    hk.BatchNormRule().check(bn.eval(), torch.randn(4, 6), "features.1")


def test_batchnorm_without_running_statistics_is_refused():
    bn = nn.BatchNorm1d(6, track_running_stats=False).eval()

    with pytest.raises(hk.UnsupportedLayerError, match="bn.*running statistics"):
        hk.BatchNormRule().check(bn, torch.randn(4, 6), "bn")


def test_front_door_in_train_mode_warns_then_raises_for_a_named_batchnorm():
    case = CASES[IDS.index("batchnorm2d")]
    model = net(case).train()
    data = batch(case)

    with pytest.warns(hk.HessiankitWarning, match=r"training mode.*model\.eval\(\)"):
        with pytest.raises(hk.UnsupportedLayerError, match=r"0: .*model\.eval\(\)"):
            hk.kfac(model, [data], hk.Categorical(), layers=["0", "3"])


def test_front_door_in_train_mode_lists_the_batchnorm_as_uncovered_with_the_cause():
    case = CASES[IDS.index("batchnorm2d")]
    model = net(case).train()

    with pytest.warns(hk.HessiankitWarning, match="training mode"):
        result = hk.kfac(model, [batch(case)], hk.Categorical())

    assert list(result.kron) == ["3"]
    assert set(result.uncovered) == {"0.weight", "0.bias"}
    assert "model.eval()" in result.uncovered["0.weight"]


# Norms without affine parameters ------------------------------------------------------------


@pytest.mark.parametrize(
    "make",
    [
        lambda: nn.LayerNorm(6, elementwise_affine=False),
        lambda: nn.RMSNorm(6, elementwise_affine=False),
        lambda: nn.GroupNorm(2, 6, affine=False),
        lambda: nn.BatchNorm1d(6, affine=False),
    ],
    ids=["layernorm", "rmsnorm", "groupnorm", "batchnorm"],
)
def test_a_norm_without_affine_parameters_is_left_alone(make):
    torch.manual_seed(0)
    model = nn.Sequential(make(), nn.Tanh(), nn.Linear(6, 3)).to(DT).eval()
    data = (torch.randn(5, 6, dtype=DT), torch.randint(0, 3, (5,)))

    plan = hk.plan(model, data, hk.Categorical())

    assert list(plan.layers) == ["2"]
    assert dict(plan.uncovered) == {}

    with pytest.raises(hk.UnsupportedLayerError, match="0: .*no weight.*nothing to compute"):
        hk.kfac(model, [data], hk.Categorical(), layers=["0"])

    with pytest.raises(hk.UnsupportedLayerError, match="0: .*no weight.*nothing to compute"):
        hk.compute(
            model,
            None,
            data[0],
            lambda f: hk.categorical(f, kind="exact"),
            layers=["0"],
            diagonal=True,
        )


def test_a_wrong_path_lists_only_layers_with_a_weight():
    model = nn.Sequential(nn.LayerNorm(6, elementwise_affine=False), nn.Linear(6, 3)).to(DT).eval()
    data = (torch.randn(5, 6, dtype=DT), torch.randint(0, 3, (5,)))

    with pytest.raises(hk.UnsupportedLayerError, match="no such module") as error:
        hk.kfac(model, [data], hk.Categorical(), layers=["nope"])

    assert "'1'" in str(error.value)
    assert "'0'" not in str(error.value)


# The diagonal and KFAC against dense references ---------------------------------------------


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_diagonal_equals_dense_ggn(case):
    model = net(case)
    x, y = batch(case)

    got = hk.diagonal(model, [(x, y)], hk.Categorical(), fisher="exact").diagonal["0"]
    dense = dense_ggn(
        model,
        None,
        x,
        lambda f: hk.Categorical().factors(f, y, fisher="exact"),
        layers=["0"],
    )["0"]

    assert got.weight.shape == model[0].weight.shape
    torch.testing.assert_close(got.flat(), dense.diagonal(), rtol=1e-10, atol=1e-14)


def kfac_by_hand(case: Case, model: nn.Sequential, x: Tensor, y: Tensor, form: str):
    """KFAC of the norm per channel, without the rule: `A` `[C, 2, 2]`, `G` `[C, 1, 1]`.

    `x_hat` comes from `x_hat` above, the output gradients from autograd through the rest of
    the model, laid out as `[N, T, C]` by `channels_last`.
    """

    norm, rest = model[0], model[1:]
    has_bias = getattr(norm, "bias", None) is not None
    xh = x_hat(case, norm, x)  # [N, T, C]
    n, t, _ = xh.shape
    p = torch.stack([xh, torch.ones_like(xh)], -1) if has_bias else xh[..., None]

    if form == "expand":
        a = torch.einsum("ntci,ntcj->cij", p, p) / t
    else:
        a = torch.einsum("nci,ncj->cij", p.mean(1), p.mean(1))

    out = norm(x).detach().requires_grad_()
    f = rest(out)
    vectors = hk.Categorical().factors(f.detach(), y, fisher="exact").vectors
    g = 0

    for v in vectors:
        d = channels_last(case, torch.autograd.grad(f, out, v, retain_graph=True)[0])

        if form == "expand":
            g = g + torch.einsum("ntc,ntc->c", d, d)
        else:
            g = g + (d.sum(1) ** 2).sum(0)

    return a, g[:, None, None]


@pytest.mark.parametrize("form", ["expand", "reduce"])
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_kfac_per_channel_equals_kfac_by_hand(case, form):
    model = net(case)
    x, y = batch(case)
    c = model[0].weight.numel()
    k = 1 + (getattr(model[0], "bias", None) is not None)

    got = hk.kfac(model, [(x, y)], hk.Categorical(), fisher="exact", form=form).kron["0"]
    a, g = kfac_by_hand(case, model, x, y, form)

    assert got.a.shape == (c, k, k)
    assert got.g.shape == (c, 1, 1)
    torch.testing.assert_close(got.a, a, rtol=1e-10, atol=1e-14)
    torch.testing.assert_close(got.g, g, rtol=1e-10, atol=1e-14)
    assert got.total_weight.item() == x.shape[0]


@pytest.mark.parametrize("case", [c for c in CASES if math.prod(c.shape) == 6], ids=lambda c: c.id)
def test_kfac_is_the_dense_block_of_each_channel_with_one_example_and_position(case):
    # One example, one position: each channel's G ⊗ A is its exact 2 x 2 GGN block.
    model = net(case)
    x, y = batch(case, n=1)

    k = hk.kfac(model, [(x, y)], hk.Categorical(), fisher="exact", layers=["0"]).kron["0"]
    dense = dense_ggn(
        model,
        None,
        x,
        lambda f: hk.Categorical().factors(f, y, fisher="exact"),
        layers=["0"],
    )["0"]

    for c in range(6):
        idx = torch.tensor([c, 6 + c])
        torch.testing.assert_close(
            torch.kron(k.g[c], k.a[c]), dense[idx][:, idx], rtol=1e-10, atol=1e-14
        )


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_reductions_keep_their_laws_on_a_model_with_each_norm(case):
    model = net(case)
    data = batch(case, n=6)

    check_reduction(
        hk.Diagonal(),
        model,
        data,
        hk.Categorical(),
        reference=lambda b, layer: b.diagonal(),
        view=lambda s: s.flat(),
        layers=["0", "3"],
    )
    check_reduction(hk.KFAC(), model, data, hk.Categorical(), layers=["0", "3"])
    check_reduction(hk.KFAC("reduce"), model, data, hk.Categorical(), layers=["0", "3"])


def test_ekfac_runs_on_a_norm():
    case = CASES[IDS.index("groupnorm")]
    model = net(case)
    data = batch(case)

    result = hk.ekfac(model, [data], hk.Categorical())

    assert result.ekfac["0"].scale.shape == (6, 1, 2)


def test_float32_model_with_float64_sums():
    case = CASES[IDS.index("layernorm-two-axes")]
    model = net(case)
    x, y = batch(case)

    want = hk.diagonal(model, [(x, y)], hk.Categorical(), fisher="exact")
    small = deepcopy(model).float()
    got = hk.diagonal(small, [(x.float(), y)], hk.Categorical(), fisher="exact")

    # The rule recomputes x_hat in the input's dtype; the sums are cast after it.
    assert hk.LayerNormRule().inputs(small[0], x.float()).dtype == torch.float32

    assert got.diagonal["0"].weight.dtype == DT
    torch.testing.assert_close(
        got.diagonal["0"].flat(), want.diagonal["0"].flat(), rtol=1e-4, atol=0
    )


# Transformers -------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["encoder", "lm", "pooled_llm"])
def test_plan_of_a_transformer_leaves_no_norm_parameter_uncovered(name):
    case = use_cases.ALL[name]()
    plan = hk.plan(case.model, case.batches[0], case.likelihood, **case.kwargs())

    norms = [n for n, m in case.model.named_modules() if isinstance(m, nn.LayerNorm)]

    assert norms
    assert all(n in plan.layers for n in norms)
    assert not any(p.rpartition(".")[0] in norms for p in plan.uncovered)


def test_layernorm_in_a_padded_transformer_block():
    # Attention and a LayerNorm with padding and position_mask: the diagonal is the dense
    # GGN's (padded tokens feed no kept output), and KFAC keeps its laws.
    case = use_cases.encoder()
    x, y = case.batches[0]

    got = hk.diagonal(
        case.model, [(x, y)], case.likelihood, fisher="exact", **case.kwargs()
    ).diagonal["norm"]
    dense = dense_ggn(
        case.model,
        None,
        x,
        lambda f: hk.Categorical().factors(f, y, fisher="exact"),
        layers=["norm"],
        forward=case.forward,
    )["norm"]

    torch.testing.assert_close(got.flat(), dense.diagonal(), rtol=1e-10, atol=1e-14)

    check_reduction(
        hk.KFAC(),
        case.model,
        case.batches[0],
        case.likelihood,
        forward=case.forward,
        position_mask=case.position_mask,
        layers=["norm", "q", "head"],
    )


# A subclass with a fused activation (timm's BatchNormAct2d) ----------------------------------


class BNAct(nn.BatchNorm2d):
    """A BatchNorm2d with a ReLU fused into its forward: its output isn't BatchNorm2d's."""

    def forward(self, x: Tensor) -> Tensor:
        return torch.relu(super().forward(x))


class PlainBN(nn.BatchNorm2d):
    """A subclass that only changes `__init__`: its output is BatchNorm2d's."""

    def __init__(self, c: int) -> None:
        super().__init__(c, momentum=0.2)


def fused_net(norm: type[nn.BatchNorm2d]) -> nn.Sequential:
    """A conv, the norm as "bnact", then a pooled linear head, in eval mode."""

    torch.manual_seed(0)
    model = nn.Sequential(
        OrderedDict(
            conv=nn.Conv2d(3, 6, 3, padding=1),
            bnact=batchnorm(norm, 6),
            pool=nn.AdaptiveAvgPool2d(1),
            flat=nn.Flatten(),
            fc=nn.Linear(6, 4),
        )
    )

    return model.to(DT).eval()


def fused_batch() -> tuple[Tensor, Tensor]:
    torch.manual_seed(1)

    return torch.randn(5, 3, 4, 4, dtype=DT), torch.randint(0, 4, (5,))


FUSED_REASON = (
    "its class BNAct subclasses nn.BatchNorm2d, but its output isn't nn.BatchNorm2d's, "
    "so nn.BatchNorm2d's rule doesn't apply"
)


def test_plan_lists_a_norm_with_a_fused_activation_as_uncovered():
    plan = hk.plan(fused_net(BNAct), fused_batch(), hk.Categorical())

    assert list(plan.layers) == ["conv", "fc"]
    assert dict(plan.uncovered) == {"bnact.weight": FUSED_REASON, "bnact.bias": FUSED_REASON}
    assert FUSED_REASON in str(plan)


def test_front_door_leaves_out_a_norm_with_a_fused_activation():
    model = fused_net(BNAct)
    data = fused_batch()

    for method in (hk.kfac, hk.diagonal):
        got = method(model, [data], hk.Categorical())
        want = method(model, [data], hk.Categorical(), layers=["conv", "fc"])

        assert dict(got.uncovered) == {"bnact.weight": FUSED_REASON, "bnact.bias": FUSED_REASON}

        for name in ("conv", "fc"):
            mine = got.kron[name] if method is hk.kfac else got.diagonal[name]
            theirs = want.kron[name] if method is hk.kfac else want.diagonal[name]

            torch.testing.assert_close(
                mine.flat() if method is hk.diagonal else mine.a,
                (theirs.flat() if method is hk.diagonal else theirs.a),
            )

            if method is hk.kfac:
                torch.testing.assert_close(mine.g, theirs.g)


def test_a_norm_with_a_fused_activation_named_in_layers_raises_with_the_hint():
    with pytest.raises(
        hk.FunctionalReuseError, match=r"(?s)nn\.BatchNorm2d.*BNAct.*Drop bnact from layers="
    ):
        hk.diagonal(
            fused_net(BNAct), [fused_batch()], hk.Categorical(), layers=["conv", "bnact", "fc"]
        )


def test_a_subclass_that_only_changes_init_stays_covered():
    plan = hk.plan(fused_net(PlainBN), fused_batch(), hk.Categorical())

    assert list(plan.layers) == ["conv", "bnact", "fc"]
    assert dict(plan.uncovered) == {}
