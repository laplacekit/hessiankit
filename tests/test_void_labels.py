"""Void labels where positions interact: attention, and 3x3 convolutions.

A void position has no loss, but its hidden activations still feed the kept outputs, so its
output gradients at hidden layers are real terms of `J_n^T v`. The references are dense GGNs
of the masked loss, from `torch.func`.
"""

import pytest
import torch
import torch.nn.functional as F
from reference import dense_ggn
from torch import Tensor, nn
from use_cases import CausalLM

import hessiankit as hk

DT = torch.float64


class LM(nn.Module):
    """The causal LM stand-in on token ids alone, every position attended."""

    def __init__(self) -> None:
        super().__init__()
        self.lm = CausalLM(vocab=7, d=6)

    def forward(self, ids: Tensor) -> Tensor:
        return self.lm(ids, torch.ones_like(ids))


def lm_case():
    """Ids `[3, 5]` with the first two labels of every sequence a prompt, -100."""

    torch.manual_seed(0)
    model = LM().to(DT).eval()
    ids = torch.randint(0, 7, (3, 5))
    y = torch.randint(0, 7, (3, 5))
    y[:, :2] = -100
    y[1, 4] = -100
    layers = [f"lm.{n}" for n in ("q", "k", "v", "o", "up", "down", "lm_head")]

    return model, ids, y, hk.Categorical(ignore_index=-100), layers


def seg_case():
    """Two same-resolution 3x3 convs, logits `[3, 3, 5, 5]`, void label 255."""

    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(2, 4, 3, padding=1), nn.Tanh(), nn.Conv2d(4, 3, 3, padding=1)
    ).to(DT)
    x = torch.randn(3, 2, 5, 5, dtype=DT)
    y = torch.randint(0, 3, (3, 5, 5))
    y[:, :2] = 255
    y[2, 3:, 3:] = 255

    return model.eval(), x, y, hk.Categorical(class_dim=1, ignore_index=255), ["0", "2"]


CASES = {"lm": lm_case, "seg": seg_case}


def masked_hessians(f: Tensor, y: Tensor, lik: hk.Categorical) -> Tensor:
    """Per-example Hessians `[N, K, K]` of the cross-entropy summed over the kept positions."""

    hessians = []

    for i in range(f.shape[0]):
        keep = y[i] != lik.ignore_index
        target = y[i].where(keep, 0)

        def loss(fi: Tensor, keep: Tensor = keep, target: Tensor = target) -> Tensor:
            fi = fi.unsqueeze(0)
            per = F.cross_entropy(
                fi if lik.class_dim == 1 else fi.transpose(1, -1),
                target.unsqueeze(0),
                reduction="none",
            )

            return (per[0] * keep).sum()

        k = f[i].numel()
        hessians.append(torch.func.hessian(loss)(f[i].detach()).reshape(k, k))

    return torch.stack(hessians)


def reference(model, x, y, lik, layers) -> dict[str, Tensor]:
    """The dense GGN diagonal of the masked loss, by layer path and `weight`/`bias`."""

    with torch.no_grad():
        f = model(x)

    diag = dense_ggn(model, None, x, masked_hessians(f, y, lik))

    return {k: v for k, v in diag.items() if k.rpartition(".")[0] in layers}


def compute_diagonal(model, x, y, lik, layers) -> dict[str, Tensor]:
    with torch.no_grad():
        f = model(x)

    r = hk.compute(
        model,
        None,
        x,
        lambda f: lik.factors(f, y, fisher="exact", grouping="full"),
        layers=layers,
        diagonal=True,
        output_mask=lik.output_mask(f, y),
        event_axes=lik.event_axes(f),
    )

    return r.by_parameter()


def assert_matches(got: dict[str, Tensor], ref: dict[str, Tensor]) -> None:
    assert set(got) == set(ref)

    for name, value in ref.items():
        err = ((got[name] - value).norm() / value.norm()).item()
        assert err < 1e-10, f"{name}: relative error {err:.2e}"


@pytest.mark.parametrize("case", CASES)
def test_compute_diagonal_equals_dense_ggn_of_the_masked_loss(case):
    model, x, y, lik, layers = CASES[case]()

    assert_matches(compute_diagonal(model, x, y, lik, layers), reference(model, x, y, lik, layers))


@pytest.mark.parametrize("case", CASES)
def test_front_door_diagonal_equals_dense_ggn_of_the_masked_loss(case):
    model, x, y, lik, layers = CASES[case]()
    got = hk.diagonal(model, [(x, y)], lik, layers=layers, fisher="exact").by_parameter()

    assert_matches(got, reference(model, x, y, lik, layers))


@pytest.mark.parametrize("form", ["expand", "reduce"])
@pytest.mark.parametrize("case", CASES)
def test_kfac_g_comes_from_unmasked_output_gradients(case, form):
    # G from the masked factors alone, no layer mask; A and the total weight count the kept
    # positions only, as an explicit layer mask does.
    model, x, y, lik, layers = CASES[case]()

    with torch.no_grad():
        f = model(x)

    om = lik.output_mask(f, y)
    kept = om.reshape(om.shape[0], -1)

    def factors(f):
        return lik.factors(f, y, fisher="exact", grouping="full")

    got = hk.kfac(model, [(x, y)], lik, layers=layers, fisher="exact", form=form).kron
    by_hand = hk.compute(
        model,
        None,
        x,
        factors,
        layers=layers,
        kfac=form,
        output_mask=om,
        event_axes=lik.event_axes(f),
    ).kron
    unmasked = hk.compute(model, None, x, factors, layers=layers, kfac=form).kron
    counted = hk.compute(
        model, None, x, factors, layers=layers, kfac=form, masks=dict.fromkeys(layers, kept)
    ).kron

    for name in layers:
        for result in (got, by_hand):
            torch.testing.assert_close(result[name].g, unmasked[name].g, rtol=1e-10, atol=1e-14)
            torch.testing.assert_close(result[name].a, counted[name].a, rtol=1e-10, atol=1e-14)
            assert result[name].total_weight == counted[name].total_weight


def test_position_mask_deletes_padding_also_where_positions_interact():
    # The model attends to every position, padding included; position_mask still deletes
    # the padded positions of every layer with T positions (their output gradients too), as
    # compute's explicit masks do. Void labels inside the kept positions only count.
    model, ids, y, lik, layers = lm_case()
    pad = torch.ones(3, 5, dtype=torch.bool)
    pad[0, :2] = False  # left padding: causal attention lets it feed the kept tokens
    y = y.where(pad, -100)

    got = hk.diagonal(
        model, [(ids, y)], lik, layers=layers, fisher="exact", position_mask=lambda x: pad
    ).by_parameter()

    with torch.no_grad():
        f = model(ids)

    om = lik.output_mask(f, y)
    want = hk.compute(
        model,
        None,
        ids,
        lambda f: lik.factors(f, y, fisher="exact", grouping="full"),
        layers=layers,
        diagonal=True,
        masks=dict.fromkeys(layers, pad),
        output_mask=om,
        event_axes=lik.event_axes(f),
    ).by_parameter()
    unpadded = compute_diagonal(model, ids, y, lik, layers)

    for name, value in want.items():
        torch.testing.assert_close(got[name], value, rtol=1e-10, atol=1e-14)

    # The padding is deleted: without position_mask its output gradients would count.
    assert not torch.allclose(got["lm.k.weight"], unpadded["lm.k.weight"])
