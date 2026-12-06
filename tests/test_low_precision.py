"""bfloat16 and float16 models: the front doors against float64 with the same weights.

The forward and backward passes run in the model's dtype, the sums in `dtype=`. The
reference is the float64 model with the low-precision model's rounded weights and inputs,
so the error measured is the error of the low-precision passes alone.
"""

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
@pytest.mark.parametrize("method", ["diagonal", "kfac"])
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
    assert _reuse_tolerance(torch.bfloat16) == 0.125
    assert _reuse_tolerance(torch.float16) == 0.015625
