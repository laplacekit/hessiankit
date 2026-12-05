import pytest
import torch
from torch import nn

import hessiankit as hk

DT = torch.float64


def diag(weight_shape, bias_size):
    w = torch.randn(*weight_shape, dtype=DT)
    b = None if bias_size is None else torch.randn(bias_size, dtype=DT)

    return hk.LayerDiagonal(w, b, torch.tensor(5.0, dtype=DT))


def test_flat_is_weight_then_bias():
    d = diag((3, 4), 3)

    torch.testing.assert_close(d.flat(), torch.cat([d.weight.reshape(-1), d.bias]))
    assert d.flat().shape == (15,)


def test_flat_without_bias():
    d = diag((2, 3, 3, 3), None)

    torch.testing.assert_close(d.flat(), d.weight.reshape(-1))


def test_by_parameter_names_and_order():
    a, b = diag((3, 4), 3), diag((2, 3), None)
    result = hk.Result(diagonal={"head": a, "body.0": b})

    got = result.by_parameter()

    assert list(got) == ["head.weight", "head.bias", "body.0.weight"]
    assert got["head.weight"] is a.weight
    assert got["head.bias"] is a.bias
    assert got["body.0.weight"] is b.weight


def test_by_parameter_matches_named_parameters():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 3), nn.Tanh(), nn.Linear(3, 2)).to(DT)
    x = torch.randn(5, 4, dtype=DT)
    result = hk.compute(
        model,
        None,
        x,
        lambda f: hk.categorical(f, kind="exact"),
        layers=["0", "2"],
        diagonal=True,
    )

    got = result.by_parameter()

    assert list(got) == [name for name, _ in model.named_parameters()]

    for name, p in model.named_parameters():
        assert got[name].shape == p.shape


def test_uncovered_defaults_empty_and_unions():
    assert hk.Result().uncovered == {}

    a = hk.Result(uncovered={"emb.weight": "nn.Embedding has no rule"})
    b = hk.Result(uncovered={"emb.weight": "nn.Embedding has no rule", "norm.weight": "no rule"})

    assert (a + b).uncovered == {
        "emb.weight": "nn.Embedding has no rule",
        "norm.weight": "no rule",
    }
    assert (hk.Result() + a).uncovered == a.uncovered


def test_uncovered_different_reasons_raise():
    a = hk.Result(uncovered={"emb.weight": "no rule"})
    b = hk.Result(uncovered={"emb.weight": "tied"})

    with pytest.raises(hk.FactorError, match="emb.weight"):
        a + b
