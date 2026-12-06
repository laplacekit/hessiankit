"""The front door's support rule for KFAC's `A`, against dense GGN blocks.

The front door counts in `A` and `T_n` only the positions where a layer's output gradient
is nonzero. An example whose output gradients are zero at every position of a layer (a
head it doesn't use, a ReLU layer with every unit off) falls back to all its counted
positions, as `a_positions="all"` does for it. Without that, the example still counts in
`total_weight` but adds nothing to `A`, and `(G / W) (x) (A / W)` shrinks by the fraction
of examples with support. The references are dense blocks from `torch.func`.
"""

import torch
from reference import ggn_block, nll_hessian
from torch import Tensor, nn

import hessiankit as hk

DT = torch.float64


def by_rows(dense: Tensor, d_out: int, d_in: int) -> Tensor:
    """A `[W flat, b]` block reordered to the rows of `[W | b]`, as `kron(G, A)` has them."""

    idx = torch.cat(
        [
            torch.cat([torch.arange(o * d_in, (o + 1) * d_in), torch.tensor([d_out * d_in + o])])
            for o in range(d_out)
        ]
    )

    return dense[idx][:, idx]


def scores(kron: hk.LayerKron, dense: Tensor) -> tuple[float, float]:
    """KFAC's trace over the dense block's, and its relative error."""

    approx = torch.kron(kron.g, kron.a) / kron.total_weight
    ratio = (approx.trace() / dense.trace()).item()
    error = ((approx - dense).norm() / dense.norm()).item()

    return ratio, error


def dense_block(model: nn.Module, x: Tensor, layer: str, d_out: int, d_in: int) -> Tensor:
    """The exact GGN block of `layer` under a categorical likelihood."""

    with torch.no_grad():
        f = model(x)

    hessian = nll_hessian("categorical", f)
    names = [f"{layer}.weight", f"{layer}.bias"]

    return by_rows(ggn_block(model, lambda m, x: m(x), x, hessian, names), d_out, d_in)


class TwoHeads(nn.Module):
    """A shared body and two heads; the last input column picks the head per example."""

    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Linear(6, 8)
        self.a = nn.Linear(8, 3)
        self.b = nn.Linear(8, 3)

    def forward(self, inp: Tensor) -> Tensor:
        x, task = inp[:, :6], inp[:, 6:7]
        h = torch.tanh(self.body(x))

        return torch.where(task > 0, self.a(h), self.b(h))


def test_a_gated_head_is_not_shrunk_by_the_examples_that_skip_it():
    # Head a serves 25% of the examples and head b 75%. Each head's output gradients are
    # zero for the other's examples; those examples count in total_weight, so their A must
    # count too, else head a's KFAC is a quarter of the exact block.
    torch.manual_seed(0)
    model = TwoHeads().to(DT).eval()
    x = torch.randn(400, 6, dtype=DT)
    task = (torch.rand(400, 1) < 0.25).to(DT)
    inp = torch.cat([x, task], 1)

    front = hk.kfac(model, [(inp, None)], hk.Categorical(), fisher="exact")
    every = hk.compute(
        model,
        None,
        inp,
        lambda f: hk.categorical(f, kind="exact"),
        layers=["a", "b"],
        kfac="expand",
    )

    for head in ("a", "b"):
        dense = dense_block(model, inp, head, 3, 8)
        ratio, error = scores(front.kron[head], dense)
        ratio_all, error_all = scores(every.kron[head], dense)

        assert abs(ratio - ratio_all) < 0.02, (head, ratio, ratio_all)
        assert abs(error - error_all) < 0.02, (head, error, error_all)
        assert 0.85 < ratio < 1.15, (head, ratio)


def test_a_narrow_relu_layer_keeps_the_examples_with_every_unit_off():
    # Three ReLU units at init: about half of the examples have all three off, so the first
    # layer's output gradients are zero for them.
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 3)).to(DT).eval()
    x = torch.randn(512, 4, dtype=DT)
    y = torch.randint(0, 3, (512,))

    front = hk.kfac(model, [(x, y)], hk.Categorical(), fisher="exact")
    every = hk.compute(
        model, None, x, lambda f: hk.categorical(f, kind="exact"), layers=["0"], kfac="expand"
    )
    dense = dense_block(model, x, "0", 3, 4)
    ratio, error = scores(front.kron["0"], dense)
    ratio_all, error_all = scores(every.kron["0"], dense)

    assert front.kron["0"].a[-1, -1] == front.kron["0"].total_weight
    assert abs(ratio - ratio_all) < 0.02, (ratio, ratio_all)
    assert abs(error - error_all) < 0.02, (error, error_all)
    assert 0.8 < ratio < 1.2, ratio


def counted_heads():
    """Four examples of 5 positions; output factors reach position 4 of examples 0 and 1."""

    torch.manual_seed(0)
    fc = nn.Linear(3, 2).to(DT)
    x = torch.randn(4, 5, 3, dtype=DT)

    def factors(f):
        v = torch.zeros(2, *f.shape, dtype=DT)
        v[0, :2, -1, 0] = 1.0
        v[1, :2, -1, 1] = 1.0

        return hk.OutputFactors(v)

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = fc

        def forward(self, x):
            return self.fc(x)

    return Net(), x, factors


def test_support_falls_back_to_all_positions_per_example():
    # Examples 0 and 1 have support at their last position; 2 and 3 have none and take
    # all five positions, each over T_n = 5.
    net, x, factors = counted_heads()
    r = hk.compute(net, None, x, factors, layers=["fc"], kfac="expand", a_positions="support")
    xa = torch.cat([x, torch.ones(4, 5, 1, dtype=DT)], 2)
    last = xa[:2, -1]
    rest = torch.einsum("nti,ntj->ij", xa[2:], xa[2:]) / 5

    torch.testing.assert_close(r.kron["fc"].a, last.T @ last + rest)
    torch.testing.assert_close(r.kron["fc"].a[-1, -1], r.kron["fc"].total_weight)

    reduce = hk.compute(net, None, x, factors, layers=["fc"], kfac="reduce", a_positions="support")
    mean = torch.cat([last, xa[2:].mean(1)])

    torch.testing.assert_close(reduce.kron["fc"].a, mean.T @ mean)


def test_full_support_is_unchanged_bit_for_bit():
    # Every example has support at every position: "support" and "all" are the same sums.
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 3)).to(DT).eval()
    x = torch.randn(32, 4, dtype=DT)

    def factors(f):
        return hk.categorical(f, kind="exact")

    for form in ("expand", "reduce"):
        support = hk.compute(
            model, None, x, factors, layers=["0", "2"], kfac=form, a_positions="support"
        )
        every = hk.compute(model, None, x, factors, layers=["0", "2"], kfac=form)

        for name in ("0", "2"):
            assert torch.equal(support.kron[name].a, every.kron[name].a)
            assert torch.equal(support.kron[name].g, every.kron[name].g)
