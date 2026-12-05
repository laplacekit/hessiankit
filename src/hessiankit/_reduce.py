"""Reductions from a layer's canonical form to per-batch sums."""

import torch
from torch import Tensor


def diagonal_sum(
    d: Tensor, x: Tensor, ws: Tensor, groups: int, has_bias: bool, chunk_bytes: int
) -> tuple[Tensor, Tensor | None]:
    """`sum_n ws_n (per-example gradient)^2` for one output factor.

    Args:
        d: Output gradients `[N, T, D_out]`.
        x: Inputs `[N, T, G, D_in]`, without a bias column.
        ws: Weight times sign per example, `[N]`.
        groups: `G`.
        has_bias: Whether to return the bias part.
        chunk_bytes: Upper bound on the bytes of per-example gradients held at once when
            `T > 1`. At least one example is always taken.

    Returns:
        The weight part `[D_out, D_in]` and the bias part `[D_out]` or `None`.
    """

    n, t, d_out = d.shape
    d_in = x.shape[-1]
    dg = d.reshape(n, t, groups, d_out // groups)

    if t == 1:
        weight = torch.einsum("n,ngo,ngi->goi", ws, dg[:, 0] ** 2, x[:, 0] ** 2)
        bias = torch.einsum("n,no->o", ws, d[:, 0] ** 2) if has_bias else None

        return weight.reshape(d_out, d_in), bias

    # Several positions: the per-example gradient sums over positions before squaring.
    per_example = d_out * d_in * d.element_size()
    chunk = max(1, chunk_bytes // per_example)
    weight = d.new_zeros(groups, d_out // groups, d_in)

    for i in range(0, n, chunk):
        grad = torch.einsum("ntgo,ntgi->ngoi", dg[i : i + chunk], x[i : i + chunk])
        weight = weight + torch.einsum("n,ngoi->goi", ws[i : i + chunk], grad**2)

    bias = torch.einsum("n,no->o", ws, d.sum(1) ** 2) if has_bias else None

    return weight.reshape(d_out, d_in), bias
