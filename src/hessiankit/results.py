"""Results: per-batch sums that add.

Every result holds sums over the examples of a batch together with the total weight `W`
of the examples included. The per-example average is the sum divided by `W`; the
library never divides. Results of several batches add with `+`.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, TypeVar

import torch
from torch import Tensor

from hessiankit.errors import FactorError
from hessiankit.factors import Fisher

if TYPE_CHECKING:
    from hessiankit.reductions import Reduction


@dataclass(frozen=True)
class LayerDiagonal:
    """The GGN diagonal of one layer, summed over a batch: exact with exact factors.

    With Monte Carlo factors it is an unbiased estimate of the Fisher's diagonal, and with
    empirical factors the empirical Fisher's.

    Attributes:
        weight: `sum_n w_n sum_e s_ne (J_n^T v_ne)^2` for the weight, shaped like it.
        bias: The same for the bias, shaped like it, or `None` when the layer has none.
        total_weight: `W`, the summed weight of the examples included. The diagonal of
            the per-example average GGN is `weight / W`.
    """

    weight: Tensor
    bias: Tensor | None
    total_weight: Tensor

    def __add__(self, other: "LayerDiagonal") -> "LayerDiagonal":
        _same("weight", self.weight, other.weight)

        if (self.bias is None) != (other.bias is None):
            raise FactorError("bias: one side has a bias and the other has none")

        bias = None

        if self.bias is not None and other.bias is not None:
            _same("bias", self.bias, other.bias)
            bias = self.bias + other.bias

        return LayerDiagonal(
            self.weight + other.weight, bias, self.total_weight + other.total_weight
        )

    def flat(self) -> Tensor:
        """The weight's diagonal flattened in row-major order, then the bias's, in one vector.

        Examples:
            >>> import torch, hessiankit as hk
            >>> d = hk.LayerDiagonal(torch.ones(3, 4), torch.ones(3), torch.tensor(1.0))
            >>> d.flat().shape
            torch.Size([15])
        """

        if self.bias is None:
            return self.weight.reshape(-1)

        return torch.cat([self.weight.reshape(-1), self.bias.reshape(-1)])


@dataclass(frozen=True)
class LayerKron:
    """The KFAC factors of one layer, summed over a batch.

    The per-example average is approximated by `(g / W) ⊗ (a / W)` with `W` the
    `total_weight`.

    A grouped convolution with `G > 1` groups (`KFAC(conv_groups="separate")`, the
    default) has one pair of factors per group, stacked on a leading axis: `a`
    `[G, D_in (+1), D_in (+1)]` and `g` `[G, D_out / G, D_out / G]`, with `D_in` the inputs
    of one group. Group `i` holds output channels `i * D_out / G` to
    `(i + 1) * D_out / G - 1` and their biases, and its block is `(g[i] / W) ⊗ (a[i] / W)`;
    the approximation sets the blocks between groups to zero. `torch.linalg.eigh` and the
    other batched linear algebra take these 3-D factors as they are. With
    `conv_groups="average"`, or one group, the factors are 2-D as below.

    Attributes:
        a: Input factor `[D_in + 1, D_in + 1]`, the bias column last, when the layer has a
            bias, else `[D_in, D_in]`. For a grouped Conv2d, `D_in` is per group, and with
            separate groups `a` is `[G, ...]`.
        g: Output-gradient factor `[D_out, D_out]`, or `[G, D_out / G, D_out / G]` for a
            grouped Conv2d with separate groups.
        total_weight: `W`, the summed weight of the examples included.
        form: The KFAC form, `"expand"` or `"reduce"`, or `None` when not recorded.
        coherence: `r`, by which `hk.kfac(form="auto")` picks the form. It measures how
            much the layer's output gradients agree across its positions: on the first
            batch, `sum_n w_n sum_e ||sum_t d_nte||^2` over
            `sum_n w_n sum_e sum_t ||d_nte||^2`, the trace of reduce's `G` over expand's.
            `None` unless `hk.kfac` or `hk.ekfac` computed it.
    """

    a: Tensor
    g: Tensor
    total_weight: Tensor
    form: Literal["expand", "reduce"] | None = None
    coherence: float | None = None

    def __add__(self, other: "LayerKron") -> "LayerKron":
        _same("a", self.a, other.a)
        _same("g", self.g, other.g)

        if self.form is not None and other.form is not None and self.form != other.form:
            raise FactorError(f"KFAC form {self.form!r} can't be added to {other.form!r}")

        return LayerKron(
            self.a + other.a,
            self.g + other.g,
            self.total_weight + other.total_weight,
            self.form or other.form,
            _coherence(self.coherence, other.coherence),
        )


@dataclass(frozen=True)
class LayerEKFAC:
    """EKFAC of one layer: KFAC's eigenbases and the GGN's diagonal in them, summed.

    With `Q = Q_G ⊗ Q_A`, the columns of `qg` and `qa` the eigenvectors of KFAC's `g` and
    `a`, `scale` is the diagonal of `Q^T B Q` for the layer's GGN block `B` (summed over the
    examples), in the order of the gradient matrices `[D_out, D_in (+1)]`. The per-example
    average is approximated by `Q diag(scale / W) Q^T` with `W` the `total_weight`. It has
    the trace of `B / W`, and of the matrices diagonal in `Q` it is the closest to `B / W`
    in Frobenius norm; KFAC's `(g / W) ⊗ (a / W)` is one of them.

    A grouped convolution with one pair of KFAC factors per group
    (`KFAC(conv_groups="separate")`) has one pair of bases per group, `qa`
    `[G, D_in (+1), D_in (+1)]` and `qg` `[G, D_out / G, D_out / G]`, and
    `scale` `[G, D_out / G, D_in (+1)]`: group `i`'s block is
    `(qg[i] ⊗ qa[i]) diag(scale[i]) (qg[i] ⊗ qa[i])^T`, and the blocks between groups are
    zero, as in KFAC.

    Attributes:
        qa: The input basis, `[D_in + 1, D_in + 1]` with the bias column last when the layer
            has a bias, else `[D_in, D_in]`; `[G, ...]` with one basis per group.
            Orthonormal columns.
        qg: The output basis, `[D_out, D_out]`, or `[G, D_out / G, D_out / G]` with one
            basis per group.
        scale: `sum_n w_n sum_e s_ne (qg^T grad_ne qa)^2`, `grad_ne` the per-example
            gradient matrix of output factor `e` (see `Capture`): `[D_out, D_in (+1)]`, or
            `[G, D_out / G, D_in (+1)]` with one basis per group. A sum, never divided.
        total_weight: `W`, the summed weight of the examples included.
    """

    qa: Tensor
    qg: Tensor
    scale: Tensor
    total_weight: Tensor

    def __add__(self, other: "LayerEKFAC") -> "LayerEKFAC":
        _same("scale", self.scale, other.scale)

        for what, a, b in (("qa", self.qa, other.qa), ("qg", self.qg, other.qg)):
            if a.shape != b.shape or not torch.equal(a, b):
                raise FactorError(
                    f"{what}: the two EKFAC states have different bases, so their scales "
                    f"don't add up; compute both with the same hk.EKFAC"
                )

        return LayerEKFAC(
            self.qa, self.qg, self.scale + other.scale, self.total_weight + other.total_weight
        )


@dataclass(frozen=True)
class LayerDense:
    """The dense GGN block of one layer, summed over a batch: exact with exact factors.

    `matrix` is `B = sum_n w_n sum_e s_ne g_ne g_ne^T`, `g_ne` the per-example gradient
    matrix of output factor `e` (see `Capture`), `[D_out, D_in (+1)]`, flattened row by row:
    each row's weights, then its bias entry. `hessiankit.testing.matrix_order` maps the
    parameters' flat order (`LayerDiagonal.flat()`) to this one. A grouped convolution gets
    one block with the entries between its groups, which KFAC drops. With negative signs
    (the Hessian of a loss that isn't convex) the block can be indefinite. The per-example
    average is `matrix / W` with `W` the `total_weight`.

    Attributes:
        matrix: `[P, P]`, `P = D_out * (D_in (+1))`, the layer's parameter count. A sum,
            never divided.
        total_weight: `W`, the summed weight of the examples included.
    """

    matrix: Tensor
    total_weight: Tensor

    def __add__(self, other: "LayerDense") -> "LayerDense":
        _same("matrix", self.matrix, other.matrix)

        return LayerDense(self.matrix + other.matrix, self.total_weight + other.total_weight)


@dataclass(frozen=True)
class LayerLowRank:
    """The top eigenpairs of one layer's summed block, from `hk.low_rank`.

    The block `B` (EKFAC's `Q diag(scale) Q^T`, or `LayerDense.matrix`) is approximated by
    `vectors @ diag(values) @ vectors.T`, and the per-example average by that over `W`, the
    `total_weight`. The vectors are in the order of the gradient matrices
    `[D_out, D_in (+1)]`, as `LayerDense.matrix`. A low-rank block has no `+`: the sum of
    two is not the top eigenpairs of the summed blocks.

    Attributes:
        vectors: `[P, k_l]`, orthonormal columns, `P` the layer's parameter count and `k_l`
            the number of pairs this layer got, possibly 0.
        values: `[k_l]`, the eigenvalues of `B`, a sum never divided, in descending
            `|value|`. Negative ones keep their sign.
        total_weight: `W`, the summed weight of the examples included.
    """

    vectors: Tensor
    values: Tensor
    total_weight: Tensor


@dataclass(frozen=True)
class Result:
    """What `compute` and the one-call functions return: per layer, the states of the reductions.

    `+` adds two results layer by layer: the diagonal, the KFAC factors, EKFAC and the
    dense blocks with their own `+`, the states in `extra` with their reduction's `merge`.
    A layer or reduction in only one of them is kept as is, so `Result()` is the identity.

    Attributes:
        diagonal: `LayerDiagonal` by layer path.
        kron: `LayerKron` by layer path.
        ekfac: `LayerEKFAC` by layer path (`hk.ekfac`, or `hk.EKFAC` under the name
            `"ekfac"`).
        dense: `LayerDense` by layer path (`hk.dense`, or `hk.Dense` under the name
            `"dense"`).
        uncovered: Trainable parameters no layer covers, by name, each with the reason.
            `compute` leaves it empty; `+` takes the union.
        extra: The states of the other reductions, by reduction name, then by layer path
            (`compute(reductions={name: ...})`).
        reductions: The reductions of `extra`, by name, whose `merge` `+` uses. Kept so
            that results of several batches add up without the caller merging the states.
        fisher: The Fisher that `kfac`, `diagonal` or another one-call function used:
            `"exact"`, `"mc"` or `"empirical"`, after `fisher="auto"` picked one. `None` from
            `compute`, which takes the factors as given.
        mc_samples: The Monte Carlo samples per example when `fisher` is `"mc"`, else
            `None`.
        form: KFAC's form from `hk.kfac` or `hk.ekfac`: `"expand"` or `"reduce"` when every
            layer has it, `"per layer"` when the layers have different forms, from
            `form="auto"` or a mapping (each `LayerKron.form` says which). `None` for the
            other calls and from `compute`.

    `+` keeps `fisher` and `mc_samples` when both sides agree, and raises `FactorError`
    when they differ: the sum of an exact and a Monte Carlo result, say, is neither. A
    `compute` result records no Fisher, so adding it to a result of `kfac`, `diagonal` or
    another one-call function raises too; only an empty result (`Result()`, no diagonal,
    KFAC, EKFAC, dense or other states) takes the other side's. `form` is kept when equal or
    when one side has none (a diagonal), and `+` raises when the two forms differ.
    """

    diagonal: Mapping[str, LayerDiagonal] = field(default_factory=dict)
    kron: Mapping[str, LayerKron] = field(default_factory=dict)
    ekfac: Mapping[str, LayerEKFAC] = field(default_factory=dict)
    dense: Mapping[str, LayerDense] = field(default_factory=dict)
    uncovered: Mapping[str, str] = field(default_factory=dict)
    extra: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    reductions: Mapping[str, "Reduction[Any]"] = field(default_factory=dict)
    fisher: Fisher | None = None
    mc_samples: int | None = None
    form: Literal["expand", "reduce", "per layer"] | None = None

    def __add__(self, other: "Result") -> "Result":
        fisher, mc_samples = _fisher(self, other)
        form = _form(self.form, other.form)
        uncovered = dict(self.uncovered)

        for name, reason in other.uncovered.items():
            if uncovered.setdefault(name, reason) != reason:
                raise FactorError(
                    f"uncovered {name}: one result says {uncovered[name]!r}, the other {reason!r}"
                )

        extra: dict[str, Mapping[str, Any]] = dict(self.extra)
        reductions = {**other.reductions, **self.reductions}

        for name, states in other.extra.items():
            if name not in extra:
                extra[name] = states
                continue

            mine, theirs = self.reductions.get(name), other.reductions.get(name)

            if mine is None or theirs is None:
                raise FactorError(
                    f"extra[{name!r}]: one result has no reduction to merge its states with; "
                    f"pass reductions={{{name!r}: ...}} to Result, as compute does"
                )

            if type(mine) is not type(theirs):
                raise FactorError(
                    f"extra[{name!r}]: a {type(mine).__name__} state can't be merged with a "
                    f"{type(theirs).__name__} state"
                )

            merged = dict(extra[name])

            for layer, state in states.items():
                merged[layer] = mine.merge(merged[layer], state) if layer in merged else state

            extra[name] = merged

        return Result(
            diagonal=_merge(self.diagonal, other.diagonal),
            kron=_merge(self.kron, other.kron),
            ekfac=_merge(self.ekfac, other.ekfac),
            dense=_merge(self.dense, other.dense),
            uncovered=uncovered,
            extra=extra,
            reductions=reductions,
            fisher=fisher,
            mc_samples=mc_samples,
            form=form,
        )

    def by_parameter(self) -> dict[str, Tensor]:
        """The diagonal by parameter name: `"<layer>.weight"` and `"<layer>.bias"`.

        The order is that of `diagonal`, each layer's weight before its bias. Concatenating
        the flattened values gives the same vector as the layers' `flat()` in turn.

        Examples:
            >>> import torch, hessiankit as hk
            >>> d = hk.LayerDiagonal(torch.ones(3, 4), torch.ones(3), torch.tensor(1.0))
            >>> list(hk.Result(diagonal={"head": d}).by_parameter())
            ['head.weight', 'head.bias']
        """

        out: dict[str, Tensor] = {}

        for layer, d in self.diagonal.items():
            out[f"{layer}.weight"] = d.weight

            if d.bias is not None:
                out[f"{layer}.bias"] = d.bias

        return out


T = TypeVar("T", LayerDiagonal, LayerKron, LayerEKFAC, LayerDense)


def _merge(left: Mapping[str, T], right: Mapping[str, T]) -> dict[str, T]:
    """Keys of either side; values added where both have them."""

    out = dict(left)

    for name, value in right.items():
        if name not in out:
            out[name] = value
            continue

        try:
            out[name] = out[name] + value
        except FactorError as error:
            raise FactorError(f"{name}: {error}") from None

    return out


def _empty(r: Result) -> bool:
    """Whether `r` holds no states: `Result()`, the zero of `+`."""

    return not (r.diagonal or r.kron or r.ekfac or r.dense or r.extra)


def _fisher(a: Result, b: Result) -> tuple[Fisher | None, int | None]:
    """The `fisher` and `mc_samples` of `a + b`; `FactorError` unless they agree."""

    if _empty(a):
        return b.fisher, b.mc_samples

    if _empty(b):
        return a.fisher, a.mc_samples

    if (a.fisher is None) != (b.fisher is None):
        recorded = a.fisher if a.fisher is not None else b.fisher
        raise FactorError(
            f"fisher: one result records fisher={recorded!r} (from hk.kfac, hk.diagonal or "
            f"another one-call function) and the other records none (from compute, which takes its "
            f"factors as given), so the sum's Fisher is unknown. Add results of the same "
            f"call, or results of compute only, whose factors you know"
        )

    if a.fisher != b.fisher:
        raise FactorError(
            f"fisher: one result used fisher={a.fisher!r} and the other fisher={b.fisher!r}; "
            f"their sum is neither. Pass the same fisher= to both calls"
        )

    if a.mc_samples != b.mc_samples:
        raise FactorError(
            f"mc_samples: one result used mc_samples={a.mc_samples!r} and the other "
            f"mc_samples={b.mc_samples!r}; pass the same mc_samples= to both calls"
        )

    return a.fisher, a.mc_samples


Form = Literal["expand", "reduce", "per layer"]


def _form(a: Form | None, b: Form | None) -> Form | None:
    """The `form` of a sum: the one both have, or the one that isn't `None`."""

    if a is not None and b is not None and a != b:
        raise FactorError(
            f"form: one result has KFAC form {a!r} and the other {b!r}, so their factors "
            f'don\'t add up to one KFAC. Pass the same form= ("expand" or "reduce") to '
            f"both kfac calls, or keep the first result's forms per layer for the other: "
            f'hk.estimate(..., {{"kron": hk.KFAC({{name: k.form for name, k in '
            f'first.kron.items()}}, a_positions="support")}})'
        )

    return a if a is not None else b


def _coherence(a: float | None, b: float | None) -> float | None:
    """The `coherence` of a sum: the one both have, or the one that isn't `None`.

    `None` when they differ, since no single batch measured the sum's.
    """

    if a is None:
        return b

    if b is None or a == b:
        return a

    return None


def _same(what: str, a: Tensor, b: Tensor) -> None:
    if a.shape != b.shape or a.dtype != b.dtype:
        raise FactorError(
            f"{what} of shape {tuple(a.shape)} ({a.dtype}) can't be added to "
            f"{tuple(b.shape)} ({b.dtype})"
        )
