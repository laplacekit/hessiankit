"""bfloat16 and float16 models: the front doors against float64 with the same weights.

The forward and backward passes run in the model's dtype, the sums in `dtype=`. The
reference is the float64 model with the low-precision model's rounded weights and inputs,
so the error measured is the error of the low-precision passes alone.
"""

import warnings
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

import hessiankit as hk

DT = torch.float64
LOW = [torch.bfloat16, torch.float16]

# Largest relative Frobenius error per layer and tensor against float64.
TOLERANCE = {torch.bfloat16: 5e-2, torch.float16: 1e-2}


class Block(nn.Module):
    """A transformer block from `nn.Linear` and `nn.LayerNorm` on `[N, T, F]` features.

    Padded keys are masked out of the attention. Returns per-token logits `[N, T, C]`.
    """

    def __init__(self, f: int = 6, d: int = 8, classes: int = 4) -> None:
        super().__init__()
        self.inp = nn.Linear(f, d)
        self.norm = nn.LayerNorm(d)
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.up = nn.Linear(d, 2 * d)
        self.down = nn.Linear(2 * d, d)
        self.head = nn.Linear(d, classes)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        h = self.norm(self.inp(x))
        scores = self.q(h) @ self.k(h).transpose(1, 2) / h.shape[-1] ** 0.5
        scores = scores.masked_fill(~mask.bool()[:, None, :], float("-inf"))
        h = h + self.o(scores.softmax(-1) @ self.v(h))
        h = h + self.down(F.gelu(self.up(h)))

        return self.head(h)


def batchnorm(c: int) -> nn.BatchNorm2d:
    """A BatchNorm with random running statistics."""

    module = nn.BatchNorm2d(c)
    module.running_mean.copy_(torch.randn(c))
    module.running_var.copy_(torch.rand(c) + 0.5)

    return module


@dataclass
class Case:
    """A float64 model in eval mode, its batches and what the front door needs."""

    model: nn.Module
    batches: list[tuple[Any, Tensor]]
    forward: Callable[[nn.Module, Any], Tensor] | None = None
    position_mask: Callable[[Any], Tensor] | None = None

    def kwargs(self) -> dict:
        kw = {"forward": self.forward, "position_mask": self.position_mask}

        return {k: v for k, v in kw.items() if v is not None}


def mlp() -> Case:
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 5)
    )
    batches = [(torch.randn(8, 6), torch.randint(0, 5, (8,))) for _ in range(2)]

    return Case(model.to(DT).eval(), batches)


def conv() -> Case:
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(2, 4, 3, padding=1),
        nn.GroupNorm(2, 4),
        nn.ReLU(),
        nn.Conv2d(4, 4, 3, stride=2),
        batchnorm(4),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(16, 5),
    )
    batches = [(torch.randn(6, 2, 6, 6), torch.randint(0, 5, (6,))) for _ in range(2)]

    return Case(model.to(DT).eval(), batches)


def block() -> Case:
    torch.manual_seed(0)
    model = Block()
    batches = []

    for lengths in ([5, 3, 2, 4], [1, 5, 3, 5]):
        mask = torch.arange(5)[None, :] < torch.tensor(lengths)[:, None]
        batches.append(({"x": torch.randn(4, 5, 6), "mask": mask}, torch.randint(0, 4, (4, 5))))

    return Case(
        model.to(DT).eval(),
        batches,
        forward=lambda m, x: m(x["x"], x["mask"]),
        position_mask=lambda x: x["mask"],
    )


CASES = {"mlp": mlp, "conv": conv, "block": block}


def cast(x: Any, dtype: torch.dtype) -> Any:
    """Floating tensors of `x` (a tensor or a dict of them) in `dtype`; others as they are."""

    if isinstance(x, dict):
        return {k: cast(v, dtype) for k, v in x.items()}

    return x.to(dtype) if x.is_floating_point() else x


def pair(name: str, low: torch.dtype) -> tuple[Case, Case]:
    """The case in `low`, and in float64 with the same rounded weights and inputs."""

    case = CASES[name]()
    model = deepcopy(case.model).to(low)
    batches = [(cast(x, low), y) for x, y in case.batches]
    lowered = Case(model, batches, case.forward, case.position_mask)

    reference = Case(
        deepcopy(model).to(DT),
        [(cast(x, DT), y) for x, y in batches],
        case.forward,
        case.position_mask,
    )

    return lowered, reference


def relative(got: Tensor, want: Tensor) -> float:
    return ((got.to(DT) - want).norm() / want.norm()).item()


def tensors(result: hk.Result) -> dict[str, Tensor]:
    """The diagonal's, KFAC's and EKFAC's tensors of a result, by layer and field.

    A layer's diagonal is one tensor, weight then bias: the key bias of attention has a
    diagonal of zero, which softmax ignores, so its error counts against the layer's scale.
    """

    out = {}

    for name, d in result.diagonal.items():
        parts = [d.weight] if d.bias is None else [d.weight, d.bias]
        out[f"diagonal {name}"] = torch.cat([p.flatten() for p in parts])

    for name, k in result.kron.items():
        out[f"kron {name} a"] = k.a
        out[f"kron {name} g"] = k.g

    for name, e in result.ekfac.items():
        out[f"ekfac {name} scale"] = e.scale

    for name, b in result.dense.items():
        out[f"dense {name}"] = b.matrix

    return out


def compare(got: hk.Result, want: hk.Result, low: torch.dtype) -> dict[str, float]:
    """Check the tensors of `got` against `want`, and return the errors by tensor."""

    g, w = tensors(got), tensors(want)
    assert g.keys() == w.keys()
    errors = {key: relative(g[key], w[key]) for key in w}
    worst = max(errors, key=errors.__getitem__)
    print(f"{low} worst {worst}: {errors[worst]:.2e}")

    assert errors[worst] < TOLERANCE[low], errors

    return errors


def run(method: str, case: Case, **options) -> hk.Result:
    return getattr(hk, method)(
        case.model, case.batches, hk.Categorical(), fisher="exact", **case.kwargs(), **options
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
@pytest.mark.parametrize("low", LOW, ids=str)
@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("method", ["diagonal", "kfac", "dense"])
def test_matches_float64_with_the_same_weights(method, name, low, dtype):
    lowered, reference = pair(name, low)

    got = run(method, lowered, dtype=dtype)
    want = run(method, reference)

    assert not got.uncovered

    for t in tensors(got).values():
        assert t.dtype == dtype

    for key, k in got.kron.items():
        assert k.form == want.kron[key].form

    compare(got, want, low)


@pytest.mark.parametrize("low", LOW, ids=str)
@pytest.mark.parametrize("name", list(CASES))
def test_ekfac_matches_float64_with_the_same_weights(name, low):
    lowered, reference = pair(name, low)

    got = run("ekfac", lowered, dtype=torch.float32)

    for t in tensors(got).values():
        assert t.dtype == torch.float32

    # The eigenbases of nearly equal eigenvalues are not unique, so the reference scale is
    # taken in the low-precision run's bases; its KFAC is compared as it is.
    kron = run("kfac", reference)
    bases = hk.EKFAC(
        {n: e.qa.to(DT) for n, e in got.ekfac.items()},
        {n: e.qg.to(DT) for n, e in got.ekfac.items()},
    )
    scale = hk.estimate(
        reference.model,
        reference.batches,
        hk.Categorical(),
        {"ekfac": bases},
        layers=list(got.ekfac),
        fisher="exact",
        **reference.kwargs(),
    )
    want = hk.Result(kron=kron.kron, ekfac=scale.ekfac)

    compare(hk.Result(kron=got.kron, ekfac=got.ekfac), want, low)


@pytest.mark.parametrize("low", LOW, ids=str)
@pytest.mark.parametrize("name", list(CASES))
def test_plan_covers_every_parameter(name, low):
    lowered, _ = pair(name, low)
    batch = lowered.batches[0]

    plan = hk.plan(lowered.model, batch, hk.Categorical(), **lowered.kwargs())

    assert not plan.uncovered
    assert set(plan.layers) == {n.rpartition(".")[0] for n, _ in lowered.model.named_parameters()}


def dense_ekfac(e: hk.LayerEKFAC) -> Tensor:
    """`(Q_G ⊗ Q_A) diag(scale) (Q_G ⊗ Q_A)^T` in float64, which doesn't depend on the bases.

    Stacked bases (a norm layer, one group per channel) give one block per group.
    """

    if e.qa.ndim == 2:
        q = torch.kron(e.qg.to(DT), e.qa.to(DT))

        return q @ torch.diag(e.scale.to(DT).flatten()) @ q.T

    blocks = [
        dense_ekfac(hk.LayerEKFAC(qa, qg, scale, e.total_weight))
        for qa, qg, scale in zip(e.qa, e.qg, e.scale, strict=True)
    ]

    return torch.block_diag(*blocks)


@pytest.mark.parametrize("name", list(CASES))
def test_ekfac_matches_a_float64_ekfac(name):
    lowered, reference = pair(name, torch.bfloat16)

    got = run("ekfac", lowered, dtype=torch.float32)
    want = run("ekfac", reference)

    assert got.ekfac.keys() == want.ekfac.keys()

    errors = {
        n: relative(dense_ekfac(got.ekfac[n]), dense_ekfac(want.ekfac[n])) for n in want.ekfac
    }
    print(f"bf16 dense EKFAC worst: {max(errors.values()):.2e}")

    assert max(errors.values()) < TOLERANCE[torch.bfloat16], errors


class Upcast(nn.Module):
    """A bfloat16 body whose forward casts the logits to float32, as many LMs do."""

    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh())
        self.head = nn.Linear(16, 5)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.body(x)).float()


@pytest.mark.parametrize("method", ["diagonal", "kfac"])
def test_logits_cast_to_float32(method):
    torch.manual_seed(0)
    model = Upcast().to(torch.bfloat16).eval()
    batches = [(torch.randn(8, 6, dtype=torch.bfloat16), torch.randint(0, 5, (8,)))]
    lowered = Case(model, batches)
    reference = Case(deepcopy(model).to(DT), [(x.to(DT), y) for x, y in batches])

    got = run(method, lowered)
    want = run(method, reference)

    assert not got.uncovered
    compare(got, want, torch.bfloat16)


def test_compute_sums_a_low_precision_model_in_float32():
    lowered, reference = pair("mlp", torch.bfloat16)
    layers = ["0", "2", "4"]
    xs = [cast(x, torch.bfloat16) for x, _ in mlp().batches * 8]

    def total(model, dtype):
        out = hk.Result()

        for x in xs:
            out = out + hk.compute(
                model,
                None,
                x.to(next(model.parameters()).dtype),
                lambda f: hk.categorical(f, kind="exact"),
                layers=layers,
                diagonal=True,
                kfac="expand",
                dtype=dtype,
            )

        return out

    got = total(lowered.model, None)
    same = total(lowered.model, torch.float32)

    for key, t in tensors(got).items():
        assert t.dtype == torch.float32
        torch.testing.assert_close(t, tensors(same)[key], rtol=0, atol=0)

    want = total(reference.model, None)
    compare(got, want, torch.bfloat16)


def test_mc_fisher_with_a_generator():
    lowered, reference = pair("mlp", torch.bfloat16)
    # The same generator draws nearly the same labels in both dtypes: a draw differs only
    # where rounding moves a class's probability across the uniform. With 64 samples a few
    # differing draws stay below the bfloat16 tolerance.
    options = {"fisher": "mc", "mc_samples": 64}

    got = hk.kfac(
        lowered.model,
        lowered.batches,
        hk.Categorical(),
        generator=torch.Generator().manual_seed(0),
        dtype=torch.float32,
        **options,
    )
    again = hk.kfac(
        lowered.model,
        lowered.batches,
        hk.Categorical(),
        generator=torch.Generator().manual_seed(0),
        dtype=torch.float32,
        **options,
    )
    want = hk.kfac(
        reference.model,
        reference.batches,
        hk.Categorical(),
        generator=torch.Generator().manual_seed(0),
        **options,
    )

    assert got.fisher == "mc"

    for key, t in tensors(got).items():
        assert t.dtype == torch.float32
        torch.testing.assert_close(t, tensors(again)[key], rtol=0, atol=0)

    compare(got, want, torch.bfloat16)


# The discovery probe and the reuse check -------------------------------------------------


class MyBatchNorm(nn.BatchNorm2d):
    """A plain subclass: the parent's computation."""


class Reuse(nn.Module):
    """A layer whose weight is used again outside its call."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(4, 5)
        self.fc = nn.Linear(5, 5)

    def forward(self, x: Tensor) -> Tensor:
        h = torch.tanh(self.fc1(x))

        return self.fc(h) + F.linear(h, self.fc.weight)


class Scaled(nn.Linear):
    """A subclass whose forward isn't the parent's computation in the weight."""

    def forward(self, x: Tensor) -> Tensor:
        return 2 * super().forward(x)


@pytest.mark.parametrize("low", LOW, ids=str)
def test_a_plain_subclass_stays_covered(low):
    torch.manual_seed(0)
    norm = MyBatchNorm(8)
    norm.running_mean.copy_(torch.randn(8))
    norm.running_var.copy_(torch.rand(8) + 0.5)
    model = nn.Sequential(
        nn.Conv2d(2, 8, 3, padding=1), norm, nn.ReLU(), nn.Flatten(), nn.Linear(288, 3)
    )
    model = model.to(low).eval()
    batch = (torch.randn(8, 2, 6, 6, dtype=low), torch.randint(0, 3, (8,)))

    plan = hk.plan(model, batch, hk.Categorical())

    assert not plan.uncovered
    assert "1" in plan.layers


@pytest.mark.parametrize("low", LOW, ids=str)
def test_a_weight_used_twice_is_caught(low):
    torch.manual_seed(0)
    model = Reuse().to(low).eval()
    batch = (torch.randn(6, 4, dtype=low), torch.randint(0, 5, (6,)))

    with pytest.raises(hk.FunctionalReuseError, match=r"^fc\.weight"):
        hk.diagonal(model, [batch], hk.Categorical(), layers=["fc1", "fc"])

    with pytest.raises(hk.FunctionalReuseError, match=r"^fc\.weight"):
        hk.compute(
            model,
            None,
            batch[0],
            lambda f: hk.categorical(f, kind="exact"),
            layers=["fc"],
            diagonal=True,
        )


@pytest.mark.parametrize("low", LOW, ids=str)
def test_a_subclass_that_scales_its_output_is_caught(low):
    torch.manual_seed(0)
    model = nn.Sequential(Scaled(4, 3)).to(low).eval()
    batch = (torch.randn(8, 4, dtype=low), torch.randint(0, 3, (8,)))

    with pytest.raises(hk.FunctionalReuseError, match=r"(?s)nn\.Linear.*Scaled"):
        hk.diagonal(model, [batch], hk.Categorical(), layers=["0"])

    plan = hk.plan(model, batch, hk.Categorical())

    assert "0.weight" in plan.uncovered


def test_reuse_tolerance():
    from hessiankit._capture import _reuse_tolerance

    assert _reuse_tolerance(torch.float64) == 1e-8
    assert _reuse_tolerance(torch.float32) == 1e-3
    assert _reuse_tolerance(torch.bfloat16) == 2**-6
    assert _reuse_tolerance(torch.float16) == 2**-9


# The reuse check at large batches: LayerNorm unchecked, the other norms checked ------------


def wide(norm: nn.Module, rows: int, low: torch.dtype = torch.bfloat16) -> tuple[nn.Module, Tensor]:
    """A model `Linear, norm, Linear` in `low` on `rows` examples of one position, one output.

    With a Gaussian likelihood the exact factor is the same at every example, so the norm's
    output gradients have a nonzero mean per channel: the case where torch's half-precision
    sum in the LayerNorm backward stagnates.
    """

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 16), norm, nn.Linear(16, 1))

    return model.to(low).eval(), torch.randn(rows, 4, dtype=low)


@pytest.mark.parametrize("low", LOW, ids=str)
@pytest.mark.parametrize("norm", [nn.LayerNorm, nn.RMSNorm], ids=["layernorm", "rmsnorm"])
def test_a_trailing_norm_at_65536_rows_runs_and_is_right(norm, low):
    model, x = wide(norm(16), 2**16, low)
    y = torch.zeros(x.shape[0], 1, dtype=low)
    reference = deepcopy(model).to(DT)

    # A plain nn.LayerNorm is covered without the check, and without a warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error", hk.HessiankitWarning)
        got = hk.diagonal(model, [(x, y)], hk.Gaussian(), fisher="exact")

    want = hk.diagonal(reference, [(x.to(DT), y.to(DT))], hk.Gaussian(), fisher="exact")

    assert set(got.diagonal) == {"0", "1", "2"}
    compare(got, want, low)


@pytest.mark.parametrize("norm", ["groupnorm", "batchnorm"])
def test_a_channel_norm_at_65536_positions_runs(norm):
    torch.manual_seed(0)
    layer = nn.GroupNorm(4, 16) if norm == "groupnorm" else batchnorm(16)
    body = [nn.Conv2d(2, 16, 1), layer, nn.AdaptiveAvgPool2d(1), nn.Flatten()]
    model = nn.Sequential(*body, nn.Linear(16, 1)).to(torch.bfloat16).eval()
    x = torch.randn(256, 2, 16, 16, dtype=torch.bfloat16)
    y = torch.zeros(256, 1, dtype=torch.bfloat16)

    got = hk.diagonal(model, [(x, y)], hk.Gaussian(), fisher="exact")
    want = hk.diagonal(deepcopy(model).to(DT), [(x.to(DT), y.to(DT))], hk.Gaussian())

    assert set(got.diagonal) == {"0", "1", "4"}
    compare(got, want, torch.bfloat16)


class MyLayerNorm(nn.LayerNorm):
    """A LayerNorm subclass; its rule is inherited."""


def test_a_layernorm_subclass_in_bfloat16_is_left_out_or_warns():
    model, x = wide(MyLayerNorm(16), 8)
    y = torch.zeros(8, 1, dtype=torch.bfloat16)

    plan = hk.plan(model, (x, y), hk.Gaussian())

    assert "1" not in plan.layers
    assert (
        "can't be checked in torch.bfloat16; run the model in float32" in plan.uncovered["1.weight"]
    )

    with pytest.warns(
        hk.HessiankitWarning, match=r"1: the gradient check \(check_reuse\) is skipped"
    ):
        got = hk.diagonal(model, [(x, y)], hk.Gaussian(), layers=["0", "1", "2"])

    assert set(got.diagonal) == {"0", "1", "2"}

    # In float32 it is checked and covered.
    assert "1" in hk.plan(model.float(), (x.float(), y.float()), hk.Gaussian()).layers


class Tied(nn.Module):
    """Two Linear layers with one weight."""

    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(5, 5)
        self.b = nn.Linear(5, 5)
        self.b.weight = self.a.weight

    def forward(self, x: Tensor) -> Tensor:
        return self.b(torch.tanh(self.a(x)))


class ScaledReuse(nn.Module):
    """A weight used again outside its layer, at a tenth."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(4, 5)
        self.fc = nn.Linear(5, 5)

    def forward(self, x: Tensor) -> Tensor:
        h = torch.tanh(self.fc1(x))

        return self.fc(h) + 0.1 * F.linear(h, self.fc.weight)


class TenPercent(nn.Linear):
    """A subclass whose output is 1.1 times its parent's."""

    def forward(self, x: Tensor) -> Tensor:
        return 1.1 * super().forward(x)


class TanhGroupNorm(nn.GroupNorm):
    """A GroupNorm with a fused tanh, near-linear for small outputs."""

    def forward(self, x: Tensor) -> Tensor:
        return torch.tanh(super().forward(x))


def tanh_norm_net() -> nn.Module:
    torch.manual_seed(0)
    norm = TanhGroupNorm(2, 4)

    with torch.no_grad():
        norm.weight.fill_(0.2)
        norm.bias.zero_()

    return nn.Sequential(nn.Conv2d(2, 4, 3, padding=1), norm, nn.Flatten(), nn.Linear(64, 3))


@pytest.mark.parametrize(
    ("make", "layers", "match"),
    [
        (Tied, ["a"], r"^a\.weight"),
        (ScaledReuse, ["fc1", "fc"], r"^fc\.weight"),
        (lambda: nn.Sequential(TenPercent(4, 3)), ["0"], r"(?s)^0\.weight.*TenPercent"),
        (tanh_norm_net, ["0", "1", "3"], r"(?s)^1\.weight.*TanhGroupNorm"),
    ],
    ids=["tied", "reuse-0.1", "subclass-1.1", "tanh-groupnorm"],
)
def test_moderate_reuse_is_caught_in_bfloat16(make, layers, match):
    torch.manual_seed(0)
    model = make().to(torch.bfloat16).eval()
    shape = (8, 2, 4, 4) if make is tanh_norm_net else (8, 5 if make is Tied else 4)
    x = torch.randn(shape, dtype=torch.bfloat16)
    y = torch.randint(0, 3, (8,))

    with pytest.raises(hk.FunctionalReuseError, match=match):
        hk.diagonal(model, [(x, y)], hk.Categorical(), layers=layers)

    # A subclass is found by the discovery probe and left out.
    if isinstance(model, nn.Sequential):
        plan = hk.plan(model, (x, y), hk.Categorical())
        subclass = "1" if make is tanh_norm_net else "0"

        assert "output isn't" in plan.uncovered[f"{subclass}.weight"]


# Likelihoods other than Categorical ---------------------------------------------------------


def softmax_hessian(f: Tensor, y: Tensor | None) -> Tensor:
    p = f.softmax(-1)

    return torch.diag_embed(p) - p[..., :, None] * p[..., None, :]


LIKELIHOODS = {
    "huber": (lambda: hk.FromLoss(nn.HuberLoss(reduction="sum")), "float"),
    "cross-entropy": (lambda: hk.FromLoss(nn.CrossEntropyLoss(reduction="sum")), "class"),
    "from-hessian": (lambda: hk.FromHessian(softmax_hessian), "class"),
    "bernoulli": (hk.Bernoulli, "binary"),
    "gaussian": (hk.Gaussian, "float"),
}


def targets_for(kind: str, n: int, dtype: torch.dtype) -> Tensor:
    torch.manual_seed(1)

    if kind == "class":
        return torch.randint(0, 5, (n,))

    if kind == "binary":
        return torch.randint(0, 2, (n, 5)).to(dtype)

    return torch.randn(n, 5).to(dtype)


@pytest.mark.parametrize("low", LOW, ids=str)
@pytest.mark.parametrize("name", list(LIKELIHOODS))
@pytest.mark.parametrize("method", ["diagonal", "kfac"])
def test_other_likelihoods_match_float64(method, name, low):
    make, kind = LIKELIHOODS[name]
    lowered, reference = pair("mlp", low)
    batches = [(x, targets_for(kind, x.shape[0], low)) for x, _ in lowered.batches]
    ref_batches = [(x.to(DT), cast(y, DT)) for x, y in batches]
    run = getattr(hk, method)

    got = run(lowered.model, batches, make(), fisher="exact", dtype=torch.float32)
    want = run(reference.model, ref_batches, make(), fisher="exact")

    compare(got, want, low)


@pytest.mark.parametrize("low", LOW, ids=str)
@pytest.mark.parametrize("name", ["bernoulli", "gaussian"])
def test_mc_is_reproducible(name, low):
    make, kind = LIKELIHOODS[name]
    lowered, _ = pair("mlp", low)
    batches = [(x, targets_for(kind, x.shape[0], low)) for x, _ in lowered.batches]

    def draw() -> dict[str, Tensor]:
        gen = torch.Generator().manual_seed(0)
        result = hk.kfac(lowered.model, batches, make(), fisher="mc", generator=gen)

        return tensors(result)

    first, second = draw(), draw()

    for key, t in first.items():
        assert torch.isfinite(t).all()
        torch.testing.assert_close(t, second[key], rtol=0, atol=0)


def test_autocast():
    case = mlp()
    model = deepcopy(case.model).float()
    batches = [(x.float(), y) for x, y in case.batches]

    with torch.autocast("cpu", dtype=torch.bfloat16):
        plan = hk.plan(model, batches[0], hk.Categorical())
        got = hk.diagonal(model, batches, hk.Categorical(), fisher="exact")

    assert not plan.uncovered
    want = hk.diagonal(
        deepcopy(model).to(DT), [(x.to(DT), y) for x, y in batches], hk.Categorical()
    )
    compare(got, want, torch.bfloat16)


def test_factors_round_once_from_float32():
    torch.manual_seed(0)
    f = (4 * torch.randn(6, 5)).to(torch.bfloat16)

    got = hk.categorical(f, kind="exact")
    want = hk.categorical(f.to(DT), kind="exact").vectors.to(torch.bfloat16)

    assert got.vectors.dtype == torch.bfloat16
    torch.testing.assert_close(got.vectors, want, rtol=0, atol=0)


def test_dense_ggn_sums_in_float32():
    from hessiankit.testing import dense_ggn

    lowered, reference = pair("mlp", torch.bfloat16)
    x = lowered.batches[0][0]

    def factors(f: Tensor) -> hk.OutputFactors:
        return hk.categorical(f, kind="exact")

    got = dense_ggn(lowered.model, None, x, factors, layers=["4"])["4"]
    want = dense_ggn(reference.model, None, x.to(DT), factors, layers=["4"])["4"]

    assert got.dtype == torch.float32
    assert relative(got, want) < TOLERANCE[torch.bfloat16]


# Signs of a half-precision Hessian --------------------------------------------------------


def indefinite(k: int, low: torch.dtype) -> Tensor:
    """`[1, k, k]` in `low`: one eigenvalue -0.5, the others in [0.5, 1.5]."""

    torch.manual_seed(0)
    q, _ = torch.linalg.qr(torch.randn(k, k, dtype=DT))
    lam = torch.rand(k, dtype=DT) + 0.5
    lam[0] = -0.5

    return ((q * lam) @ q.T).to(low)[None]


@pytest.mark.parametrize(
    ("low", "k"),
    [(torch.bfloat16, 64), (torch.bfloat16, 1000), (torch.float16, 1000)],
    ids=["bf16-64", "bf16-1000", "fp16-1000"],
)
def test_a_negative_eigenvalue_keeps_its_sign(low, k):
    h = indefinite(k, low)

    fac = hk.from_dense(h, (k,))

    assert fac.signs is not None
    assert int((fac.signs < 0).sum()) == 1

    # Through FromHessian, KFAC refuses it.
    torch.manual_seed(0)
    model = nn.Linear(4, k).to(low).eval()
    x = torch.randn(2, 4, dtype=low)
    likelihood = hk.FromHessian(lambda f, y: h.expand(f.shape[0], k, k))

    with pytest.raises(hk.FactorError, match="negative signs"):
        hk.kfac(model, [(x, None)], likelihood, fisher="exact")


@pytest.mark.parametrize("low", LOW, ids=str)
@pytest.mark.parametrize("k", [5, 1000])
def test_a_softmax_hessian_in_half_precision_has_no_negative_sign(k, low):
    torch.manual_seed(0)
    f = torch.randn(8, k).to(low)

    fac = hk.from_dense(softmax_hessian(f, None), (k,))

    assert fac.signs is None or bool((fac.signs > 0).all())


def test_from_hessian_gets_the_output_in_float32():
    lowered, reference = pair("mlp", torch.bfloat16)
    seen = []

    def hessian(f: Tensor, y: Tensor | None) -> Tensor:
        seen.append(f.dtype)

        return softmax_hessian(f, y)

    got = hk.kfac(lowered.model, lowered.batches, hk.FromHessian(hessian), fisher="exact")
    want = hk.kfac(reference.model, reference.batches, hk.FromHessian(hessian), fisher="exact")

    assert set(seen) == {torch.float32, DT}
    compare(got, want, torch.bfloat16)


@pytest.mark.parametrize("k", [14, 16])
def test_a_subnormal_factor_is_not_used_for_the_check(k):
    # A float16 factor scaled into the subnormal range, as from_dense gives for the zero
    # eigenvalue of a softmax Hessian: autograd's gradient is then mostly rounding, and the
    # check moves on to the next factor.
    lowered, _ = pair("mlp", torch.float16)
    layers = ["0", "2", "4"]

    def factors(f: Tensor) -> hk.OutputFactors:
        v = hk.categorical(f, kind="exact").vectors.clone()
        v[0] = v[0] * 2.0**-k

        return hk.OutputFactors(v)

    for x, _ in lowered.batches:
        got = hk.compute(lowered.model, None, x, factors, layers=layers, diagonal=True)
        want = hk.compute(
            lowered.model, None, x, factors, layers=layers, diagonal=True, check_reuse=False
        )

        for name in layers:
            torch.testing.assert_close(got.diagonal[name].weight, want.diagonal[name].weight)

    # Reuse is still caught, on the next factor.
    torch.manual_seed(0)
    model = Reuse().to(torch.float16).eval()
    x = torch.randn(6, 4, dtype=torch.float16)

    with pytest.raises(hk.FunctionalReuseError, match=r"^fc\.weight"):
        hk.compute(model, None, x, factors, layers=["fc"], diagonal=True)
