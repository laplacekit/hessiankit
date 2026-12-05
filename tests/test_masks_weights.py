import pytest
import torch
import torch.nn.functional as F
from nets import make
from torch import nn

import hessiankit as hk

DT = torch.float64
WHAT = ["diagonal", "expand", "reduce"]

# Positions kept per example of the sequence net (T = 3); example 2 keeps one.
MASK = torch.tensor([[1, 1, 0], [1, 0, 1], [0, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=torch.bool)


def grouping(what: str) -> str:
    # The diagonal needs one factor per position; KFAC groups columns as Curvlinops does.
    return "full" if what == "diagonal" else "columns"


def exact(what: str, class_dim: int = -1):
    def factors(f):
        return hk.categorical(f, kind="exact", class_dim=class_dim, grouping=grouping(what))

    return factors


def run(what, model, x, layers, factors=None, **kw) -> dict:
    """Each layer's sums and total weight as a tuple of tensors."""

    factors = factors or exact(what)

    if what == "diagonal":
        r = hk.compute(model, None, x, factors, layers=layers, diagonal=True, **kw)

        return {k: (v.weight, v.bias, v.total_weight) for k, v in r.diagonal.items()}

    r = hk.compute(model, None, x, factors, layers=layers, kfac=what, **kw)

    return {k: (v.a, v.g, v.total_weight) for k, v in r.kron.items()}


def add(a: dict, b: dict) -> dict:
    return {k: tuple(x + y for x, y in zip(a[k], b[k], strict=True)) for k in a}


def assert_same(got: dict, ref: dict, exactly: bool = False):
    assert set(got) == set(ref)

    for name in ref:
        for g, r in zip(got[name], ref[name], strict=True):
            if exactly:
                assert torch.equal(g, r), name
            else:
                torch.testing.assert_close(g, r, rtol=1e-10, atol=1e-13)


@pytest.mark.parametrize("what", WHAT)
def test_masked_equals_deleted(what):
    # Positions of the sequence net don't interact, so a masked position is one never there.
    net = make("seq")
    masks = {name: MASK for name in net.layers}
    got = run(what, net.model, net.x, net.layers, masks=masks)

    ref = None

    for n in range(net.x.shape[0]):
        part = run(what, net.model, net.x[n : n + 1, MASK[n]], net.layers)
        ref = part if ref is None else add(ref, part)

    assert_same(got, ref)


@pytest.mark.parametrize("what", WHAT)
def test_fully_masked_example_drops(what):
    net = make("seq")
    m = torch.ones(5, 3, dtype=torch.bool)
    m[2] = False
    masks = {name: m for name in net.layers}
    weights = torch.tensor([1.0, 2.0, 5.0, 1.0, 0.5], dtype=DT)

    got = run(what, net.model, net.x, net.layers, masks=masks, weights=weights)
    keep = torch.tensor([0, 1, 3, 4])
    ref = run(what, net.model, net.x[keep], net.layers, weights=weights[keep])

    assert_same(got, ref)

    for name in net.layers:
        assert got[name][2].item() == 4.5


@pytest.mark.parametrize("what", WHAT)
def test_all_ones_mask_equals_none(what):
    net = make("seq")
    ones = torch.ones(5, 3, dtype=torch.bool)
    plain = run(what, net.model, net.x, net.layers)

    masked = run(what, net.model, net.x, net.layers, masks={k: ones for k in net.layers})
    weighted = run(what, net.model, net.x, net.layers, weights=torch.ones(5, dtype=DT))
    float_mask = run(
        what, net.model, net.x, net.layers, masks={"fc1": ones.to(DT), "fc2": ones.long()}
    )

    assert_same(masked, plain, exactly=True)
    assert_same(weighted, plain, exactly=True)
    assert_same(float_mask, plain, exactly=True)


@pytest.mark.parametrize("what", WHAT)
def test_integer_weight_equals_repetition(what):
    net = make("seq", n=4)
    weights = torch.tensor([2, 0, 1, 3])
    rep = torch.repeat_interleave(torch.arange(4), weights)

    got = run(what, net.model, net.x, net.layers, weights=weights)
    ref = run(what, net.model, net.x[rep], net.layers)
    assert_same(got, ref)

    # With masks the repeated examples carry their masks along.
    m = MASK[:4]
    got = run(what, net.model, net.x, net.layers, weights=weights, masks={"fc1": m, "fc2": m})
    ref = run(what, net.model, net.x[rep], net.layers, masks={"fc1": m[rep], "fc2": m[rep]})
    assert_same(got, ref)


def test_layers_masked_differently():
    # Each layer has its own mask and its own total weight.
    net = make("seq")
    m2 = torch.ones(5, 3, dtype=torch.bool)
    m2[0] = False
    masks = {"fc1": MASK, "fc2": m2}

    got = run("expand", net.model, net.x, net.layers, masks=masks)
    one = run("expand", net.model, net.x, net.layers, masks={"fc1": MASK})
    two = run("expand", net.model, net.x, net.layers, masks={"fc2": m2})

    assert_same({"fc1": got["fc1"]}, {"fc1": one["fc1"]}, exactly=True)
    assert_same({"fc2": got["fc2"]}, {"fc2": two["fc2"]}, exactly=True)
    assert got["fc1"][2].item() == 5
    assert got["fc2"][2].item() == 4


def test_mask_shape_mismatch_raises():
    net = make("seq")

    with pytest.raises(hk.FactorError, match="fc2"):
        run("expand", net.model, net.x, net.layers, masks={"fc2": torch.ones(5, 4)})

    with pytest.raises(hk.FactorError, match="fc1"):
        run("diagonal", net.model, net.x, net.layers, masks={"fc1": torch.ones(5, 3, 1)})


def test_mask_refusals():
    net = make("seq")

    with pytest.raises(hk.FactorError, match="fc3"):
        run("expand", net.model, net.x, net.layers, masks={"fc3": torch.ones(5, 3)})

    with pytest.raises(hk.FactorError, match="0 or 1"):
        run("expand", net.model, net.x, net.layers, masks={"fc1": torch.full((5, 3), 0.5)})


def test_weight_refusals():
    net = make("seq")

    with pytest.raises(hk.FactorError, match=r"\[N\]"):
        run("expand", net.model, net.x, net.layers, weights=torch.ones(5, 1))

    with pytest.raises(hk.FactorError, match="negative"):
        run("diagonal", net.model, net.x, net.layers, weights=-torch.ones(5))


class Strided(nn.Module):
    """A stride-2 conv, upsampled back, and a 1x1 head: pixels `[N, 3, 6, 6]`."""

    def __init__(self) -> None:
        super().__init__()
        self.down = nn.Conv2d(2, 4, 3, stride=2, padding=1)
        self.head = nn.Conv2d(4, 3, 1)

    def forward(self, x):
        h = F.interpolate(torch.relu(self.down(x)), scale_factor=2.0)

        return self.head(h)


@pytest.mark.parametrize("what", WHAT)
def test_output_mask_rules(what):
    # Every layer of the sequence net has T = P: the output mask is their position mask.
    net = make("seq")
    factors = exact(what)

    got = run(what, net.model, net.x, net.layers, output_mask=MASK[..., None])
    ref = run(
        what,
        net.model,
        net.x,
        net.layers,
        factors=lambda f: factors(f).masked(MASK.unsqueeze(-1)),
        masks={name: MASK for name in net.layers},
    )
    assert_same(got, ref, exactly=True)

    # Output [N, C], one position: a per-example mask drops examples.
    mlp = make("mlp")
    keep = torch.tensor([True, False, True, True, False])
    got = run(what, mlp.model, mlp.x, mlp.layers, output_mask=keep[:, None])
    ref = run(what, mlp.model, mlp.x[keep], mlp.layers)
    assert_same(got, ref)

    # A layer with other positions than the output's needs its own mask.
    torch.manual_seed(0)
    model = Strided().to(DT)
    x = torch.randn(5, 2, 6, 6, dtype=DT)
    pixels = torch.rand(5, 1, 6, 6) > 0.3
    seg = exact(what, class_dim=1)

    with pytest.raises(hk.FactorError, match="^down: "):
        run(what, model, x, ["down", "head"], factors=seg, output_mask=pixels)

    down = torch.ones(5, 9, dtype=torch.bool)
    got = run(
        what, model, x, ["down", "head"], factors=seg, output_mask=pixels, masks={"down": down}
    )
    assert set(got) == {"down", "head"}


def test_output_mask_explicit_mask_wins():
    net = make("seq")
    m2 = torch.ones(5, 3, dtype=torch.bool)
    factors = exact("expand")

    got = run(
        "expand", net.model, net.x, net.layers, output_mask=MASK[..., None], masks={"fc2": m2}
    )
    ref = run(
        "expand",
        net.model,
        net.x,
        net.layers,
        factors=lambda f: factors(f).masked(MASK.unsqueeze(-1)),
        masks={"fc1": MASK, "fc2": m2},
    )
    assert_same(got, ref, exactly=True)


def test_output_mask_refusals():
    net = make("seq")

    with pytest.raises(hk.FactorError, match="bool"):
        run("expand", net.model, net.x, net.layers, output_mask=MASK[..., None].to(DT))

    with pytest.raises(hk.FactorError, match="output_mask"):
        run(
            "expand",
            net.model,
            net.x,
            net.layers,
            output_mask=torch.ones(5, 4, 1, dtype=torch.bool),
        )

    # Positions [N, H, W] of logits [N, C, H, W] need the class axis as a singleton.
    model = Strided().to(DT)
    x = torch.randn(5, 2, 6, 6, dtype=DT)

    with pytest.raises(hk.FactorError, match="output_mask"):
        run(
            "expand",
            model,
            x,
            ["head"],
            factors=exact("expand", class_dim=1),
            output_mask=torch.ones(5, 6, 6, dtype=torch.bool),
        )


@pytest.mark.parametrize("what", WHAT)
def test_output_mask_1x1_conv_head(what):
    # Segmentation: a 1x1 head is a linear layer on each pixel, so its sums over the kept
    # pixels equal those of that linear layer run on the kept pixels alone.
    torch.manual_seed(0)
    body = nn.Conv2d(2, 4, 3, padding=1)
    head = nn.Conv2d(4, 3, 1)
    model = nn.Sequential(body, nn.Tanh(), head).to(DT)
    x = torch.randn(5, 2, 5, 5, dtype=DT)
    pixels = torch.rand(5, 1, 5, 5) > 0.4
    pixels[3] = False

    got = run(what, model, x, ["0", "2"], factors=exact(what, class_dim=1), output_mask=pixels)

    linear = nn.Sequential(nn.Linear(4, 3)).to(DT)
    linear[0].weight.data = head.weight.data.reshape(3, 4)
    linear[0].bias.data = head.bias.data

    with torch.no_grad():
        features = torch.tanh(body(x)).flatten(2).transpose(1, 2)  # [N, H * W, 4]

    ref = None

    for n in range(5):
        kept = features[n, pixels[n].flatten()]

        if kept.shape[0] == 0:
            continue

        part = run(what, linear, kept.unsqueeze(0), ["0"])
        ref = part if ref is None else add(ref, part)

    first = got["2"][0].reshape(ref["0"][0].shape)
    assert_same({"2": (first, *got["2"][1:])}, {"2": ref["0"]})
    assert got["0"][2].item() == 4


@pytest.mark.parametrize("what", WHAT)
def test_monoid_with_kfac(what):
    net = make("seq", n=5)
    weights = torch.tensor([1.0, 0.5, 2.0, 3.0, 1.5], dtype=DT)

    def part(idx):
        return run(
            what,
            net.model,
            net.x[idx],
            net.layers,
            weights=weights[idx],
            masks={"fc1": MASK[idx], "fc2": MASK[idx]},
        )

    a, b = torch.arange(0, 2), torch.arange(2, 5)
    assert_same(add(part(a), part(b)), part(torch.arange(5)))


class SeqReuse(nn.Module):
    """fc2's weight is used again outside its call, on `[N, T, 4]`."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(4, 5)
        self.fc2 = nn.Linear(5, 5)

    def forward(self, x):
        h = torch.tanh(self.fc1(x))

        return self.fc2(h) + F.linear(h, self.fc2.weight.t())


def test_reuse_check_skips_factors_masked_away():
    # Output factor 0 sits at position 0, which the output mask removes everywhere; the check
    # moves on to the first factor that reaches the layer.
    torch.manual_seed(0)
    model = SeqReuse().to(DT)
    x = torch.randn(4, 3, 4, dtype=DT)
    om = torch.ones(4, 3, 1, dtype=torch.bool)
    om[:, 0] = False

    with pytest.raises(hk.FunctionalReuseError, match="fc2"):
        hk.compute(
            model,
            None,
            x,
            lambda f: hk.categorical(f, kind="exact"),
            layers=["fc1", "fc2"],
            diagonal=True,
            output_mask=om,
        )


class ClassFirst(nn.Module):
    """The sequence net with classes on dim 1: `[N, C, T]`, here with C == T == 3."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, x):
        return self.inner(x).transpose(1, 2)


def test_output_mask_needs_one_axis_per_output_axis():
    # [N, C, T] with C == T: a mask [N, T] could be read as [N, C, 1], so it is refused, as
    # is every mask without a singleton event axis or of another rank.
    net = make("seq")
    model = ClassFirst(net.model)
    layers = ["inner.fc1", "inner.fc2"]
    factors = exact("expand", class_dim=1)

    for bad in (MASK, MASK[:, None, :, None], torch.ones(5, 3, 3, dtype=torch.bool)):
        with pytest.raises(hk.FactorError, match=r"output_mask .*\[5, 1, 3\]"):
            run("expand", model, net.x, layers, factors=factors, output_mask=bad)

    # A trailing event axis must be given too.
    with pytest.raises(hk.FactorError, match="output_mask"):
        run("expand", net.model, net.x, net.layers, output_mask=MASK)

    with pytest.raises(hk.FactorError, match="output_mask"):
        mlp = make("mlp")
        run("expand", mlp.model, mlp.x, mlp.layers, output_mask=torch.ones(5, dtype=torch.bool))


@pytest.mark.parametrize("what", WHAT)
def test_output_mask_class_first_equals_deleted(what):
    net = make("seq")
    model = ClassFirst(net.model)
    layers = ["inner.fc1", "inner.fc2"]
    factors = exact(what, class_dim=1)

    got = run(what, model, net.x, layers, factors=factors, output_mask=MASK[:, None, :])

    ref = None

    for n in range(net.x.shape[0]):
        part = run(what, model, net.x[n : n + 1, MASK[n]], layers, factors=factors)
        ref = part if ref is None else add(ref, part)

    assert_same(got, ref)


class PixelNet(nn.Module):
    """Linear(2, 3), tanh, Linear(3, 1) per pixel: `[N, H, W, 2]` to logits `[N, H, W]`."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(2, 3)
        self.fc2 = nn.Linear(3, 1)

    def forward(self, x):
        return self.fc2(torch.tanh(self.fc1(x))).squeeze(-1)


@pytest.mark.parametrize("what", WHAT)
def test_bernoulli_mask_without_event_axis_equals_deleted(what):
    # Bernoulli has no event axis, so its output mask has the output's full shape; with
    # event_axes=() compute takes it, and the void pixels are as if never there. Example 2
    # is void everywhere and drops.
    torch.manual_seed(0)
    model = PixelNet().to(DT)
    x = torch.randn(3, 2, 2, 2, dtype=DT)
    keep = torch.tensor([[[1, 0], [1, 1]], [[0, 1], [1, 0]], [[0, 0], [0, 0]]], dtype=torch.bool)
    y = torch.randint(0, 2, (3, 2, 2)).to(DT).where(keep, -100.0)
    lik = hk.Bernoulli(ignore_index=-100)

    def factors_for(targets):
        def factors(f):
            return lik.factors(f, targets, fisher="exact", grouping=grouping(what))

        return factors

    mask = lik.output_mask(model(x), y)
    got = run(what, model, x, ["fc1", "fc2"], factors_for(y), output_mask=mask, event_axes=())

    ref = None

    for n in range(2):
        xn, yn = x[n][keep[n]][None], y[n][keep[n]][None]
        part = run(what, model, xn, ["fc1", "fc2"], factors_for(yn))
        ref = part if ref is None else add(ref, part)

    assert_same(got, ref)


def test_output_mask_refused_on_given_event_axes():
    # [N, C, T] with the class axis 1: the mask must be size 1 there and full size elsewhere.
    net = make("seq")
    model = ClassFirst(net.model)
    layers = ["inner.fc1", "inner.fc2"]
    factors = exact("expand", class_dim=1)
    full = torch.ones(5, 3, 3, dtype=torch.bool)

    with pytest.raises(hk.FactorError, match="size 1 on its event axis 1"):
        run("expand", model, net.x, layers, factors=factors, output_mask=full, event_axes=(1,))

    with pytest.raises(hk.FactorError, match="size 1 on its event axis 2"):
        run(
            "expand",
            model,
            net.x,
            layers,
            factors=factors,
            output_mask=MASK[:, None, :],
            event_axes=(2,),
        )

    with pytest.raises(hk.FactorError, match="axis 1, which is not an event axis.*size 3"):
        run(
            "expand",
            model,
            net.x,
            layers,
            factors=factors,
            output_mask=MASK[:, None, :],
            event_axes=(),
        )

    with pytest.raises(hk.FactorError, match="event_axes"):
        run(
            "expand",
            model,
            net.x,
            layers,
            factors=factors,
            output_mask=MASK[:, None, :],
            event_axes=(3,),
        )

    # The right mask passes.
    run(
        "expand",
        model,
        net.x,
        layers,
        factors=factors,
        output_mask=MASK[:, None, :],
        event_axes=(1,),
    )
