"""Low rank: the top eigenpairs of EKFAC or dense blocks, across layers."""

from collections.abc import Mapping

import torch
from torch import Tensor

from hessiankit.errors import ArgumentTypeError, ConfigurationError, FactorError
from hessiankit.results import LayerDense, LayerEKFAC, LayerLowRank


def low_rank(
    blocks: Mapping[str, LayerEKFAC] | Mapping[str, LayerDense], k: int
) -> dict[str, LayerLowRank]:
    """The top `k` eigenpairs of the given layers' blocks taken together.

    The eigenvalues of all the layers are pooled and the `k` largest kept, so a layer
    with smaller eigenvalues gets fewer pairs, or none. Every layer of `blocks` is in the
    result, in the same order; a layer that got no pair has `k_l = 0`, a `[P, 0]`
    `vectors`, and keeps its `total_weight`. When some eigenvalues are negative (signed
    blocks from a loss that isn't convex), the pairs are ranked by `|value|` and keep their
    signs. Ties go to the earlier layer in `blocks`, then to the earlier pair. The ranking
    compares sums across layers, so `blocks` should be the blocks of one result, not
    layers gathered from several runs.

    From EKFAC, the eigenvalues are the entries of `scale` and the eigenvector of entry
    `[i, j]` is `qg[:, i] ⊗ qa[:, j]`; only the chosen ones are built. Bases per group (a
    grouped convolution with `conv_groups="separate"`) give vectors that are zero outside
    their group's rows of `D_out`. From dense blocks, `torch.linalg.eigh` runs on each
    block. Either way `vectors` and `values` are in the blocks' dtype, at least float32;
    `total_weight` is the block's own.

    Args:
        blocks: `result.ekfac` (`LayerEKFAC` by layer path) or `result.dense`
            (`LayerDense` by layer path), not a mix.
        k: The number of eigenpairs in all, at least 1. A `k` above the layers' total
            parameter count gives every pair.

    Returns:
        `LayerLowRank` by layer path, the vectors in the gradient-matrix order
        `[D_out, D_in (+1)]`.

    Raises:
        ArgumentTypeError: `blocks` isn't a mapping of `LayerEKFAC` or `LayerDense`, or `k`
            isn't an int.
        ConfigurationError: `blocks` is empty or mixes the two, or `k` is below 1.
        FactorError: A block holds NaN or inf.

    Examples:
        >>> import torch, hessiankit as hk
        >>> block = hk.LayerDense(torch.diag(torch.tensor([3.0, 1.0, 2.0])), torch.tensor(1.0))
        >>> low = hk.low_rank({"head": block}, 2)
        >>> low["head"].values
        tensor([3., 2.])
    """

    dense = _kind(blocks)
    _check_k(k)

    values: dict[str, Tensor] = {}
    vectors: dict[str, Tensor] = {}

    for name, block in blocks.items():
        _check_finite(name, block)

        if isinstance(block, LayerDense):
            matrix = block.matrix.to(_at_least_float32(block.matrix.dtype))
            values[name], vectors[name] = torch.linalg.eigh(matrix)
        else:
            values[name] = block.scale.to(_at_least_float32(block.scale.dtype)).reshape(-1)

    chosen = _top(values, k)
    out: dict[str, LayerLowRank] = {}

    for name, block in blocks.items():
        index = chosen[name].to(values[name].device)

        if dense:
            picked = vectors[name][:, index]
        else:
            assert isinstance(block, LayerEKFAC)
            picked = _ekfac_vectors(block, index, values[name].dtype)

        out[name] = LayerLowRank(picked, values[name][index], block.total_weight)

    return out


def _kind(blocks: object) -> bool:
    """Whether `blocks` holds dense blocks (else EKFAC); raises unless all are one kind."""

    if not isinstance(blocks, Mapping):
        raise ArgumentTypeError(
            f"blocks must be a mapping of LayerEKFAC or LayerDense by layer path: pass "
            f"result.ekfac or result.dense, not a {type(blocks).__name__}"
        )

    if not blocks:
        raise ConfigurationError(
            "blocks has no blocks: pass result.ekfac from hk.ekfac or result.dense from "
            "hk.dense (another call's result has these fields empty)"
        )

    kinds: dict[type, str] = {}

    for name, block in blocks.items():
        if not isinstance(block, LayerEKFAC | LayerDense):
            raise ArgumentTypeError(
                f"blocks[{name!r}] is a {type(block).__name__}; low_rank takes LayerEKFAC "
                f"(result.ekfac) or LayerDense (result.dense)"
            )

        kinds.setdefault(type(block), name)

    if len(kinds) > 1:
        ekfac, dense = kinds[LayerEKFAC], kinds[LayerDense]
        raise ConfigurationError(
            f"blocks mixes LayerEKFAC ({ekfac!r}) and LayerDense ({dense!r}); pass "
            f"result.ekfac or result.dense alone"
        )

    return LayerDense in kinds


def _check_k(k: object) -> None:
    if isinstance(k, bool) or not isinstance(k, int):
        raise ArgumentTypeError(f"k must be an int; got {type(k).__name__} {k!r}")

    if k < 1:
        raise ConfigurationError(f"k must be at least 1; got {k}")


def _check_finite(name: str, block: LayerEKFAC | LayerDense) -> None:
    """Raise when the block has NaN or inf: they would rank first and take other layers' pairs."""

    parts = (block.matrix,) if isinstance(block, LayerDense) else (block.qa, block.qg, block.scale)

    if not all(bool(torch.isfinite(p).all()) for p in parts):
        raise FactorError(
            f"blocks[{name!r}] holds NaN or inf, so its eigenvalues can't be ranked; check "
            f"the model's outputs and the likelihood on the data that went into it"
        )


def _at_least_float32(dtype: torch.dtype) -> torch.dtype:
    return torch.promote_types(dtype, torch.float32)


def _top(values: Mapping[str, Tensor], k: int) -> dict[str, Tensor]:
    """The indices of each layer's values among the `k` largest `|value|` of all layers.

    Each layer's indices are in descending `|value|`. Ties go to the earlier layer, then
    the earlier index. Each layer gives at most `k` candidates first, on its own device
    and in its own dtype, so only those are pooled and sorted.
    """

    names = list(values)
    found = [_candidates(values[n].detach().abs(), k) for n in names]

    device = found[0][0].device
    pooled = torch.cat([v.to(device) for v, _ in found])
    owner = torch.cat([torch.full((len(v),), i, device=device) for i, (v, _) in enumerate(found)])
    index = torch.cat([j.to(device) for _, j in found])

    # Each layer's candidates are already in rule order, so a stable sort keeps the rule.
    order = torch.sort(pooled, descending=True, stable=True).indices[:k]
    out: dict[str, Tensor] = {}

    for i, name in enumerate(names):
        mine = order[owner[order] == i]
        out[name] = index[mine]

    return out


def _candidates(scores: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """The `k` largest of the 1-D `scores` and their indices, largest first, ties by index.

    `torch.topk` makes no promise on ties, so it only gives the threshold: everything
    above it is taken, then the earliest entries equal to it.
    """

    m = min(k, scores.numel())
    threshold = torch.topk(scores, m).values[-1]

    above = torch.nonzero(scores > threshold).flatten()
    tied = torch.nonzero(scores == threshold).flatten()[: m - above.numel()]
    index = torch.cat([above, tied]).sort().values

    kept = scores[index]
    order = torch.sort(kept, descending=True, stable=True).indices

    return kept[order], index[order]


def _ekfac_vectors(block: LayerEKFAC, index: Tensor, dtype: torch.dtype) -> Tensor:
    """`qg[:, i] ⊗ qa[:, j]` for the flat indices of `scale`, as the columns of `[P, m]`.

    Bases per group put each vector in its group's rows and zeros elsewhere.
    """

    qa, qg = block.qa.to(dtype), block.qg.to(dtype)

    if qa.dim() == 2:
        qa, qg = qa[None], qg[None]

    groups, rows, cols = qg.shape[0], qg.shape[-1], qa.shape[-1]
    group, rest = index // (rows * cols), index % (rows * cols)
    i, j = rest // cols, rest % cols

    # Advanced indices around a slice put the picked axis first: [m, rows] and [m, cols].
    outer = qg[group, :, i][:, :, None] * qa[group, :, j][:, None, :]
    where = torch.nn.functional.one_hot(group, groups).to(dtype)
    vectors = where[:, :, None, None] * outer[:, None]

    return vectors.reshape(index.numel(), groups * rows * cols).T
