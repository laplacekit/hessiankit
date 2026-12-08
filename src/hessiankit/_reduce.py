"""Reductions from a layer's canonical form to per-batch sums, and their masks and weights.

Per layer, with inputs `x [N, T, G, D_in]`, output gradients `d [N, T, D_out]`, a position
mask `m [N, T]` of 0 and 1 and example weights `w [N]`: `T_n = sum_t m_nt`, and an example
with `T_n = 0` gets weight 0.
"""

import math
from collections.abc import Iterator, Mapping
from typing import Literal

import torch
from torch import Tensor

from hessiankit.errors import FactorError


def check_weights(
    weights: Tensor | None, n: int, dtype: torch.dtype, device: torch.device
) -> Tensor:
    """The example weights as `[N]` in `dtype`; ones when `None`.

    Raises:
        FactorError: The weights are not `[N]`, or some are negative or NaN.
    """

    if weights is None:
        return torch.ones(n, dtype=dtype, device=device)

    if weights.shape != (n,):
        raise FactorError(f"weights must be [N] = [{n}]; got shape {tuple(weights.shape)}")

    w = weights.detach().to(device=device, dtype=dtype)

    if not bool((w >= 0).all()):
        raise FactorError("weights must not be negative or NaN")

    return w


def check_output_mask(
    mask: Tensor, f: Tensor, event_axes: tuple[int, ...] | None = None
) -> tuple[Tensor, int]:
    """The output mask and its number of positions `P`.

    The mask has one axis per axis of the output: the output's size on the batch and
    position axes, 1 on every event axis (`[N, 1, T]` for logits `[N, C, T]`, `[N, T, 1]` for
    `[N, T, C]`, `[N, 1]` for `[N, C]`). `P` is the product of its sizes after `N`.

    Args:
        mask: The output mask.
        f: The output.
        event_axes: The output's event axes, non-negative. When given, the mask must be size 1
            exactly on them and full size on every other axis; `()` means every entry is a
            position. `None` takes any mask of that form with at least one size-1 axis.

    Raises:
        FactorError: The mask is not boolean, or not of that form.
    """

    if mask.dtype != torch.bool:
        raise FactorError(f"output_mask must be boolean; got dtype {mask.dtype}")

    if event_axes is not None:
        _check_event_axes(mask, f, event_axes)

        return mask.detach(), math.prod(mask.shape[1:])

    fits = (
        mask.ndim == f.ndim
        and mask.shape[0] == f.shape[0]
        and all(m in (1, s) for m, s in zip(mask.shape[1:], f.shape[1:], strict=True))
        and 1 in mask.shape[1:]
    )

    if not fits:
        options = []

        for axis in range(1, f.ndim):
            shape = list(f.shape)
            shape[axis] = 1
            options.append(f"{shape} with the event axis at dim {axis}")

        raise FactorError(
            f"output_mask of shape {list(mask.shape)} does not fit the output "
            f"{list(f.shape)}: it needs one axis per output axis, the output's size on the "
            f"batch and position axes and 1 on every event axis; for this output, "
            f"{'; or '.join(options)}"
        )

    return mask.detach(), math.prod(mask.shape[1:])


def _check_event_axes(mask: Tensor, f: Tensor, event_axes: tuple[int, ...]) -> None:
    """Refuse a mask that is not size 1 exactly on `event_axes` and full size elsewhere."""

    bad = [a for a in event_axes if not 1 <= a < f.ndim]

    if bad:
        raise FactorError(
            f"event_axes {event_axes} must be axes 1 to {f.ndim - 1} of the output "
            f"{list(f.shape)}; got {bad}"
        )

    want = [1 if a in event_axes else s for a, s in enumerate(f.shape)]

    if mask.ndim != f.ndim:
        raise FactorError(
            f"output_mask of shape {list(mask.shape)} does not fit the output {list(f.shape)} "
            f"with event_axes {event_axes}: pass a mask of shape {want}"
        )

    for axis in event_axes:
        if mask.shape[axis] != 1:
            raise FactorError(
                f"output_mask of shape {list(mask.shape)} must be size 1 on its event axis "
                f"{axis}; pass a mask of shape {want}"
            )

    for axis, (m, w) in enumerate(zip(mask.shape, want, strict=True)):
        if m == w:
            continue

        raise FactorError(
            f"output_mask of shape {list(mask.shape)} has size {m} on axis {axis}, which is "
            f"not an event axis, so it must be the output's size {w}; pass a mask of shape "
            f"{want}"
        )


def layer_masks(
    masks: Mapping[str, Tensor] | None,
    output_mask: Tensor | None,
    positions: int,
    shapes: Mapping[str, tuple[int, int]],
    dtype: torch.dtype,
    device: torch.device,
    counts: Mapping[str, Tensor] | None = None,
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """Each layer's position mask `[N, T]` of 0 and 1 in `dtype`, and the masks that remove.

    A layer's entry in `masks` removes its masked positions: they leave KFAC's `A`, `T_n`
    and the example count, and their output gradients are zeroed. Without one, a mask
    derived from the output mask only decides what is counted: the output mask itself for a
    layer with `T = P`, and for a layer with `T = 1` the examples with an unmasked position.
    A derived mask never zeroes output gradients, since a position without loss can still
    feed the kept outputs (attention, a 3x3 convolution); its own outputs already have zero
    factors.

    Args:
        masks: Masks by layer, `[N, T]` of bool or 0 and 1.
        output_mask: The output mask, checked by `check_output_mask`, or `None`.
        positions: `P`, the output mask's number of positions.
        shapes: `(N, T)` by layer.
        dtype: The accumulation dtype.
        device: The device of the results.
        counts: Masks by layer that only decide what is counted (bool `[N, T]`), which take
            precedence over the others for `A`, `T_n` and the example count. The one-call
            functions pass them.

    Returns:
        The masks for `A`, `T_n` and the example count, by layer; and the masks of the
        output gradients, by layer, for the layers with an entry in `masks`.

    Raises:
        FactorError: An entry names no requested layer, has the wrong shape or values other
            than 0 and 1; or a layer whose positions differ from the output's has no entry
            while an output mask is given.
    """

    masks = dict(masks or {})
    counts = dict(counts or {})
    unknown = sorted(set(masks) - set(shapes))

    if unknown:
        raise FactorError(f"masks has entries for layers not requested: {unknown}")

    out: dict[str, Tensor] = {}
    deleted: dict[str, Tensor] = {}

    for name, (n, t) in shapes.items():
        if name in masks:
            m = masks[name].detach()

            if m.shape != (n, t):
                raise FactorError(
                    f"{name}: its mask must be [N, T] = [{n}, {t}] at the layer's positions; "
                    f"got shape {tuple(m.shape)}"
                )

            if m.dtype != torch.bool and not ((m == 0) | (m == 1)).all():
                raise FactorError(f"{name}: its mask must be boolean or hold only 0 or 1")

            deleted[name] = out[name] = m.to(device=device, dtype=dtype)

        if name in counts:
            out[name] = counts[name].detach().to(device=device, dtype=dtype)

        elif name in masks:
            continue

        elif output_mask is None:
            out[name] = torch.ones(n, t, dtype=dtype, device=device)

        elif t == positions:
            out[name] = output_mask.reshape(n, t).to(device=device, dtype=dtype)

        elif t == 1:
            kept = output_mask.reshape(n, -1).any(1, keepdim=True)
            out[name] = kept.to(device=device, dtype=dtype)

        else:
            raise FactorError(
                f"{name}: it has {t} positions per example and the output has {positions}, "
                f"so output_mask can't say which of its positions to keep; pass "
                f"masks={{{name!r}: ...}} of shape [N, {t}]"
            )

    return out, deleted


def counted(m: Tensor, w: Tensor) -> tuple[Tensor, Tensor]:
    """`T_n`, and the weights with 0 for each example that has no unmasked position."""

    t = m.sum(1)

    return t, torch.where(t > 0, w, torch.zeros_like(w))


def per_example(dg: Tensor, x: Tensor, chunk_bytes: int) -> Iterator[tuple[slice, Tensor]]:
    """The per-example gradient matrices, a chunk of examples at a time.

    Args:
        dg: Output gradients by group, `[N, T, G, O]`.
        x: Inputs `[N, T, G, K]`.
        chunk_bytes: Upper bound on the bytes of the gradients of one chunk. At least one
            example is always taken.

    Yields:
        The chunk's rows and its gradients `sum_t dg_nt x_nt^T`, `[n, G, O, K]`.
    """

    n, _, groups, o = dg.shape
    chunk = max(1, chunk_bytes // (groups * o * x.shape[-1] * dg.element_size()))

    for i in range(0, n, chunk):
        rows = slice(i, i + chunk)

        yield rows, torch.einsum("ntgo,ntgi->ngoi", dg[rows], x[rows])


def diagonal_sum(d: Tensor, x: Tensor, ws: Tensor, chunk_bytes: int) -> Tensor:
    """`sum_n ws_n (per-example gradient)^2` for one output factor.

    Args:
        d: Output gradients `[N, T, D_out]`, zero at masked positions.
        x: Inputs `[N, T, G, K]`, the bias column included.
        ws: Weight times sign per example, `[N]`.
        chunk_bytes: Upper bound on the bytes of per-example gradients held at once when
            `T > 1`. At least one example is always taken.

    Returns:
        `[D_out, K]`, the bias last.
    """

    n, t, d_out = d.shape
    dg = d.unflatten(-1, (x.shape[2], -1))

    if t == 1:
        return torch.einsum("n,ngo,ngi->goi", ws, dg[:, 0] ** 2, x[:, 0] ** 2).flatten(0, 1)

    # Several positions: the per-example gradient sums over positions before squaring.
    out = d.new_zeros(x.shape[2], d_out // x.shape[2], x.shape[-1])

    for rows, grad in per_example(dg, x, chunk_bytes):
        out = out + torch.einsum("n,ngoi->goi", ws[rows], grad**2)

    return out.flatten(0, 1)


def one_hot_diagonal_sum(ids: Tensor, d: Tensor, ws: Tensor, rows: int) -> Tensor:
    """`sum_n ws_n (per-example gradient)^2` for one output factor, from token ids.

    The layer is linear in one-hot inputs: the gradient of row `v` for example `n` is
    `sum_{t: ids_nt = v} d_nt`. The sums run over the (example, token) pairs the batch
    has, so memory is `O(N T E)` at any vocabulary size.

    Args:
        ids: Token ids `[N, T]` (int64); `-1` adds to no row.
        d: Output gradients `[N, T, E]`, zero at masked positions.
        ws: Weight times sign per example, `[N]`.
        rows: `V`, the rows of the result.

    Returns:
        `[V, E]`.
    """

    valid = ids >= 0
    examples = torch.arange(ids.shape[0], device=ids.device)[:, None].expand_as(ids)[valid]
    keys, where = torch.unique(examples * rows + ids[valid], return_inverse=True)
    sums = d.new_zeros(len(keys), d.shape[-1]).index_add(0, where, d[valid])
    squares = ws[keys // rows, None] * sums**2

    return d.new_zeros(rows, d.shape[-1]).index_add(0, keys % rows, squares)


def kfac_a(
    x: Tensor,
    m: Tensor,
    w: Tensor,
    t: Tensor,
    kfac: Literal["expand", "reduce"],
    separate: bool = True,
) -> Tensor:
    """The input factor `A`.

    Expand: `sum_n w_n / T_n sum_t m_nt x_nt x_nt^T`. Reduce: `sum_n w_n xbar_n xbar_n^T`,
    `xbar_n` the mean of `x_nt` over the unmasked positions. With `G > 1` groups and
    `separate`, one `A` per group from that group's inputs, `[G, K, K]`; else the input is
    averaged over its groups first, as in Curvlinops 3.0.1.

    Args:
        x: Inputs `[N, T, G, K]`, the bias column included.
        m: Position mask `[N, T]`.
        w: Weights `[N]`, 0 for the examples left out.
        t: `T_n`, `[N]`.
        kfac: `"expand"` or `"reduce"`.
        separate: One `A` per group, rather than one of the inputs averaged over groups.
    """

    per = 1 / t.clamp_min(1)
    grouped = separate and x.shape[2] > 1

    if not grouped:
        x = x.mean(2, keepdim=True)

    if kfac == "expand":
        coef = (w * per).unsqueeze(1) * m
        out = torch.einsum("nt,ntgi,ntgj->gij", coef, x, x)

    else:
        mean = torch.einsum("nt,ntgi->ngi", m, x) * per[:, None, None]
        out = torch.einsum("n,ngi,ngj->gij", w, mean, mean)

    return out if grouped else out[0]


def kfac_g(d: Tensor, w: Tensor, kfac: Literal["expand", "reduce"], groups: int = 1) -> Tensor:
    """The output-gradient factor `G` of one output factor.

    Expand: `sum_n w_n sum_t d_nt d_nt^T`. Reduce: `sum_n w_n (sum_t d_nt)(sum_t d_nt)^T`.
    With `groups > 1`, one `G` per group of output features, `[G, D_out / G, D_out / G]`.

    Args:
        d: Output gradients `[N, T, D_out]`, zero at masked positions.
        w: Weights `[N]`, 0 for the examples left out.
        kfac: `"expand"` or `"reduce"`.
        groups: The groups to split `D_out` into; 1 gives the full `G`.
    """

    dg = d.unflatten(-1, (groups, -1))

    if kfac == "reduce":
        dg = dg.sum(1, keepdim=True)

    out = torch.einsum("n,ntgo,ntgp->gop", w, dg, dg)

    return out if groups > 1 else out[0]


def coherent(d: Tensor, w: Tensor) -> tuple[Tensor, Tensor]:
    """`sum_n w_n ||sum_t d_nt||^2` and `sum_n w_n sum_t ||d_nt||^2` of one output factor.

    The traces of reduce's and expand's `G`. Their ratio is `T` when the output gradients
    agree at all `T` positions (a mean pool), 1 when one position has them all (a pooled
    token), and near 0 when they cancel (a pair `r(a) - r(b)`).

    Args:
        d: Output gradients `[N, T, D_out]`, zero at masked positions.
        w: Weights `[N]`, 0 for the examples left out.
    """

    summed = torch.einsum("n,no->", w, d.sum(1) ** 2)
    squares = torch.einsum("n,nto->", w, d**2)

    return summed, squares


def ekfac_sum(
    d: Tensor, x: Tensor, ws: Tensor, qa: Tensor, qg: Tensor, chunk_bytes: int = 2**28
) -> Tensor:
    """`sum_n ws_n (qg^T grad_n qa)^2` for one output factor, `grad_n` the gradient matrix.

    Args:
        d: Output gradients `[N, T, D_out]`, zero at masked positions.
        x: Inputs `[N, T, G, K]`, the bias column included.
        ws: Weight times sign per example, `[N]`.
        qa: `[G, K, K]` (one basis per group) or `[K, K]` (one for the whole layer).
        qg: `[G, D_out / G, D_out / G]` or `[D_out, D_out]`, as `qa`.
        chunk_bytes: Upper bound on the bytes of per-example gradients held at once when
            they are needed. At least one example is always taken.

    Returns:
        `[G, D_out / G, K]` for one basis per group, else `[D_out, K]`.
    """

    _, t, d_out = d.shape
    groups, k = x.shape[2], x.shape[3]
    dg = d.unflatten(-1, (groups, -1))  # [N, T, G, D_out / G]

    # One basis for the whole layer on a grouped layer: the gradient matrix's rows mix
    # groups, so it is formed per example before the output basis.
    if qa.dim() == 2 and groups > 1:
        xr = torch.einsum("ntgi,iq->ntgq", x, qa)
        out = d.new_zeros(d_out, k)

        for rows, grad in per_example(dg, xr, chunk_bytes):
            p = torch.einsum("op,noq->npq", qg, grad.flatten(1, 2))
            out = out + torch.einsum("n,npq->pq", ws[rows], p**2)

        return out

    stacked = qa.dim() == 3

    if not stacked:
        qa, qg = qa[None], qg[None]

    xr = torch.einsum("ntgi,giq->ntgq", x, qa)
    dr = torch.einsum("ntgo,gop->ntgp", dg, qg)

    if t == 1:
        out = torch.einsum("n,ngp,ngq->gpq", ws, dr[:, 0] ** 2, xr[:, 0] ** 2)

    else:
        # Several positions: the gradient sums over positions before squaring.
        out = d.new_zeros(groups, d_out // groups, k)

        for rows, p in per_example(dr, xr, chunk_bytes):
            out = out + torch.einsum("n,ngpq->gpq", ws[rows], p**2)

    return out if stacked else out[0]


def dense_sum(d: Tensor, x: Tensor, ws: Tensor, chunk_bytes: int = 2**28) -> Tensor:
    """`sum_n ws_n g_n g_n^T` for one output factor, `g_n` the flattened gradient matrix.

    Args:
        d: Output gradients `[N, T, D_out]`, zero at masked positions.
        x: Inputs `[N, T, G, K]`, the bias column included.
        ws: Weight times sign per example, `[N]`.
        chunk_bytes: Upper bound on the bytes of per-example gradients held at once. At
            least one example is always taken.

    Returns:
        `[P, P]`, `P = D_out * K`, in the order of the gradient matrices `[D_out, K]`: group
        `g`'s rows from its own inputs `x[:, :, g]`, so the entries between groups are kept.
    """

    size = d.shape[2] * x.shape[3]
    dg = d.unflatten(-1, (x.shape[2], -1))  # [N, T, G, D_out / G]
    out = d.new_zeros(size, size)

    for rows, grad in per_example(dg, x, chunk_bytes):
        flat = grad.flatten(1)
        out = out + (flat * ws[rows, None]).T @ flat

    return out
