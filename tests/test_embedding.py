"""`nn.Embedding` under the diagonal: its rule hands over token ids, and `hk.Diagonal` takes them.

An embedding is a linear layer on one-hot inputs, with its weight stored `[V, E]`. The
references are the dense GGN from `torch.func` (`tests/reference.py`) and a twin that feeds
one-hot floats to an `nn.Linear(V, E, bias=False)` holding the transposed weight.
"""

import pytest
import torch
from torch import nn

import hessiankit as hk

# The rule ----------------------------------------------------------------------------------


def test_rule_gives_ids_per_position_with_padding_as_minus_one():
    emb = nn.Embedding(7, 3, padding_idx=0)
    ids = torch.tensor([[0, 4, 4], [6, 0, 2]], dtype=torch.int32)
    rule = hk.EmbeddingRule()

    got = rule.inputs(emb, ids)

    assert got.dtype == torch.int64
    assert got.tolist() == [[-1, 4, 4], [6, -1, 2]]
    assert rule.inputs(emb, torch.tensor([3, 5])).tolist() == [[3], [5]]
    assert rule.inputs(emb, torch.zeros(2, 2, 2, dtype=torch.long)).shape == (2, 4)
    assert rule.grads(emb, torch.randn(2, 3, 3)).shape == (2, 3, 3)
    assert rule.grads(emb, torch.randn(2, 3)).shape == (2, 1, 3)
    assert hk.EmbeddingRule.one_hot is True
    assert hk.EmbeddingRule.transposed is True


@pytest.mark.parametrize(
    "make,x,match",
    [
        (lambda: nn.Embedding(7, 3, max_norm=1.0), torch.tensor([[1, 2]]), "max_norm"),
        (
            lambda: nn.Embedding(7, 3, scale_grad_by_freq=True),
            torch.tensor([[1, 2]]),
            "scale_grad_by_freq",
        ),
        (lambda: nn.Embedding(7, 3), torch.tensor([[1.0, 2.0]]), "integer"),
        (lambda: nn.Embedding(7, 3), torch.tensor(3), "batch axis"),
        (lambda: nn.Embedding(7, 3), torch.arange(5), r"0, 1, \.\.\., 4"),
        (lambda: nn.Linear(3, 3), torch.tensor([[1, 2]]), "nn.Embedding"),
    ],
    ids=["max-norm", "scale-grad", "float", "scalar", "positions", "not-embedding"],
)
def test_rule_refuses(make, x, match):
    with pytest.raises(hk.UnsupportedLayerError, match=rf"e: .*{match}"):
        hk.EmbeddingRule().check(make(), x, "e")


def test_rule_takes_one_example_of_id_zero_unordered_flat_ids_and_sparse():
    rule = hk.EmbeddingRule()

    rule.check(nn.Embedding(7, 3), torch.tensor([0]), "e")
    rule.check(nn.Embedding(7, 3), torch.tensor([2, 0, 1]), "e")
    rule.check(nn.Embedding(7, 3, sparse=True), torch.tensor([[1, 2]]), "e")
