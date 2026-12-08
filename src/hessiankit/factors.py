"""Output factors: vectors at the model output whose outer products sum to the loss Hessian.

For an example with output `f` (shape `output_shape`) and negative log-likelihood `L`, the
factors `v_e` and signs `s_e` satisfy `sum_e s_e v_e v_e^T = H`, with `H` the Hessian of `L`
in `f` (`kind="exact"`), a Monte Carlo estimate of it (`kind="mc"`), or the outer product of
the gradient (`kind="empirical"`). Backpropagating each `v_e` through the model gives the GGN
or Fisher.

The helpers keep the graph of what they are given: factors of an `f` that requires grad are
differentiable in it (and in `sigma` for `gaussian`). MC labels are drawn without a gradient;
only `p` enters the factor.

`grouping` says how the exact factors of an output with several positions (tokens, pixels)
are grouped:

- `"full"`: one factor per position and column of the square root of `H`, nonzero at that
  position only. Exact for every reduction.
- `"columns"`: column `c` of every position's square root in one factor. Fewer factors; the
  grouping Curvlinops 3.0.1 uses for KFAC. Exact for KFAC's expand form when positions
  don't interact, and an approximation otherwise (the diagonal and reduce's `G` pick up
  cross terms between positions).
"""

import math
from collections.abc import Callable
from typing import Literal, get_args

import torch
from torch import Tensor

from hessiankit.errors import ConfigurationError, FactorError

Fisher = Literal["exact", "mc", "empirical"]
"""Which matrix the factors stand for: the Hessian, its MC estimate, or the empirical Fisher."""

Kind = Fisher
"""The same as `Fisher`, the name the helpers' `kind` argument uses."""

Grouping = Literal["full", "columns"]
"""How exact factors of several positions are grouped.

`"full"` gives one factor per position and column, nonzero at that position only; it is
exact for every reduction. `"columns"` puts column `c` of every position in one factor, as
Curvlinops 3.0.1 does for KFAC; it gives fewer factors. It is exact for KFAC's expand form
when positions don't interact in the model, and an approximation otherwise, including for
the diagonal and KFAC's reduce form.
"""


class OutputFactors:
    """Vectors at the model output whose signed outer products sum to the output Hessian.

    Exact factors grouped `"full"` are kept as one square root per position, and each
    factor is built when `vector(e)` asks for it: held at once, `P K` factors of `P`
    positions and `K` columns take `P K` outputs. `vectors` builds them all.

    Args:
        vectors: `[E, N, *output_shape]`, `E` factors for each of the `N` examples.
        signs: `[E, N]` of +1 or -1, or `None` when every sign is +1. Signs below zero come
            from an indefinite Hessian (see `from_dense`).

    Attributes:
        signs: `[E, N]` of +1 or -1, or `None` when every sign is +1.

    Raises:
        FactorError: `vectors` has fewer than 2 dimensions, or `signs` isn't `[E, N]`.
    """

    __slots__ = ("_columns", "_positions", "_vectors", "_where", "signs")

    _vectors: Tensor | None
    _columns: Tensor | None
    _where: Tensor | None
    _positions: int
    signs: Tensor | None

    def __init__(self, vectors: Tensor, signs: Tensor | None = None) -> None:
        if vectors.ndim < 2:
            raise FactorError(
                f"vectors must be [E, N, *output_shape]; got shape {tuple(vectors.shape)}"
            )

        self._set(vectors, None, None, 1, signs)

    @classmethod
    def _per_position(
        cls, columns: Tensor, where: Tensor, positions: int, signs: Tensor | None
    ) -> "OutputFactors":
        """Factors `e = p K + k`: column `k` where `where == p`, zero elsewhere.

        Args:
            columns: `[K, N, *output_shape]`, each position's columns in place.
            where: `[1, 1, *output_shape]`, the position of each output entry, `0` to `P - 1`.
            positions: `P`.
            signs: `[P K, N]`, or `None`.
        """

        out = cls.__new__(cls)
        out._set(None, columns, where, positions, signs)

        return out

    def _set(
        self,
        vectors: Tensor | None,
        columns: Tensor | None,
        where: Tensor | None,
        positions: int,
        signs: Tensor | None,
    ) -> None:
        for name, value in (
            ("_vectors", vectors),
            ("_columns", columns),
            ("_where", where),
            ("_positions", positions),
            ("signs", signs),
        ):
            object.__setattr__(self, name, value)

        if signs is not None and tuple(signs.shape) != self.shape[:2]:
            raise FactorError(
                f"signs must be [E, N] = {self.shape[:2]}; got shape {tuple(signs.shape)}"
            )

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"OutputFactors is immutable; can't set {name}")

    def __repr__(self) -> str:
        signs = None if self.signs is None else tuple(self.signs.shape)

        return f"OutputFactors(shape={self.shape}, signs={signs})"

    @property
    def num(self) -> int:
        """The number of factors per example, `E`."""

        return self.shape[0]

    @property
    def shape(self) -> tuple[int, ...]:
        """`(E, N, *output_shape)`, the shape of `vectors`, without building them."""

        if self._vectors is not None:
            return tuple(self._vectors.shape)

        assert self._columns is not None
        k = self._columns.shape[0]

        return (self._positions * k, *self._columns.shape[1:])

    @property
    def vectors(self) -> Tensor:
        """`[E, N, *output_shape]`, all factors at once.

        Exact factors grouped `"full"` are built here, `E` times the output; `vector(e)`
        builds one.
        """

        if self._vectors is not None:
            return self._vectors

        columns, where = self._parts()
        out = where[0, 0]
        p = torch.arange(self._positions, device=out.device).reshape(-1, *(1,) * out.ndim)
        mask = (out == p)[:, None, None]  # [P, 1, 1, *output_shape]

        return (mask * columns).reshape(self.num, *columns.shape[1:])

    def vector(self, e: int) -> Tensor:
        """Factor `e` of every example, `[N, *output_shape]`."""

        if self._vectors is not None:
            return self._vectors[e]

        columns, where = self._parts()
        p, k = divmod(e, columns.shape[0])

        return columns[k] * (where[0, 0] == p)

    def combine(self, weights: Tensor) -> Tensor:
        """`sum_e weights[e, n] v_e` for every example `n`, `[N, *output_shape]`.

        Args:
            weights: `[E, N]`.
        """

        if self._vectors is not None:
            return torch.einsum("en,en...->n...", weights, self._vectors)

        columns, where = self._parts()
        k, n = columns.shape[0], columns.shape[1]
        w = weights.reshape(self._positions, k, n)[where[0, 0]]  # [*out, K, N]

        return (columns * w.movedim((-2, -1), (0, 1))).sum(0)

    def dense(self) -> Tensor:
        """The matrix the factors stand for, per example: `sum_e s_e v_e v_e^T`.

        Returns:
            `[N, K, K]`, with `K` the number of entries of one example's output, in
            row-major order.

        Examples:
            >>> import torch, hessiankit as hk
            >>> fac = hk.categorical(torch.zeros(2, 3), kind="exact")
            >>> fac.dense().shape
            torch.Size([2, 3, 3])
        """

        e, n = self.shape[:2]
        v = self.vectors.reshape(e, n, -1)

        if self.signs is None:
            return torch.einsum("enk,enl->nkl", v, v)

        return torch.einsum("en,enk,enl->nkl", self.signs.to(v.dtype), v, v)

    def masked(self, mask: Tensor) -> "OutputFactors":
        """Zero the factors where `mask` is False.

        This zeroes output-side factors only. It is not the padding mask of the reductions:
        a masked position is still included in the number of positions and the total
        weight. To leave out padding or void labels, pass `masks` or `output_mask` to
        `compute`.

        Args:
            mask: Boolean, broadcastable to `[N, *output_shape]`.

        Returns:
            New factors with the same signs.

        Raises:
            FactorError: The mask is not boolean or does not broadcast to
                `[N, *output_shape]`.
        """

        if mask.dtype != torch.bool:
            raise FactorError(
                f"mask must be boolean; got dtype {mask.dtype}. A float mask would scale each "
                "outer product by its square; per-example weights belong to the reductions"
            )

        target = self.shape[1:]

        if not _broadcasts(tuple(mask.shape), target):
            raise FactorError(
                f"mask of shape {tuple(mask.shape)} does not broadcast to "
                f"[N, *output_shape] = {target}; add singleton axes where it is constant"
            )

        if self._vectors is not None:
            return OutputFactors(self._vectors * mask.to(self._vectors.dtype), self.signs)

        columns, where = self._parts()
        masked = columns * mask.to(columns.dtype)

        return OutputFactors._per_position(masked, where, self._positions, self.signs)

    def _map(self, fn: Callable[[Tensor], Tensor]) -> "OutputFactors":
        """Apply a change of the output's axes, `fn` on `[E, N, *output_shape]`, to every factor.

        `fn` moves, splits or merges axes after the first two, which it keeps (it reads
        their sizes from its argument), and keeps the values.
        """

        if self._vectors is not None:
            return OutputFactors(fn(self._vectors), self.signs)

        columns, where = self._parts()

        return OutputFactors._per_position(fn(columns), fn(where), self._positions, self.signs)

    def _cast(self, dtype: torch.dtype) -> "OutputFactors":
        """The factors and signs in `dtype`."""

        signs = None if self.signs is None else self.signs.to(dtype)

        if self._vectors is not None:
            return OutputFactors(self._vectors.to(dtype), signs)

        columns, where = self._parts()

        return OutputFactors._per_position(columns.to(dtype), where, self._positions, signs)

    def _parts(self) -> tuple[Tensor, Tensor]:
        assert self._columns is not None and self._where is not None

        return self._columns, self._where


def _check_grouping(grouping: str) -> None:
    """Raise on an unknown `grouping`."""

    if grouping not in get_args(Grouping):
        raise ConfigurationError(f"grouping must be one of {get_args(Grouping)}; got {grouping!r}")


def _broadcasts(shape: tuple[int, ...], target: tuple[int, ...]) -> bool:
    """Whether a tensor of `shape` broadcasts to `target`."""

    try:
        return torch.broadcast_shapes(shape, target) == target
    except RuntimeError:
        return False


def _axis(f: Tensor, dim: int, name: str) -> int:
    """`dim` as a non-negative axis of `f`, not the batch axis."""

    if f.ndim == 1:
        raise FactorError(
            f"f of shape {tuple(f.shape)} has only the batch axis, so it has no {name} axis; "
            f"return [N, 1] from the model (f.unsqueeze(-1)), one output per example"
        )

    if not -f.ndim <= dim < f.ndim:
        raise FactorError(
            f"{name} {dim} is out of range for f of shape {tuple(f.shape)} "
            f"(valid: {-f.ndim} to {f.ndim - 1})"
        )

    axis = dim % f.ndim

    if axis == 0:
        raise FactorError(f"{name} must not be the batch axis (0)")

    return axis


def _check_options(f: Tensor, kind: str, grouping: str, mc_samples: int) -> None:
    """Raise on an unknown option or an output without a batch axis and an output axis."""

    if kind not in get_args(Kind):
        raise ConfigurationError(f"kind must be one of {get_args(Kind)}; got {kind!r}")

    _check_grouping(grouping)

    if mc_samples < 1:
        raise ConfigurationError(f"mc_samples must be at least 1; got {mc_samples}")

    if f.ndim < 2:
        raise FactorError(
            f"f must be [N, ...] with the batch axis first and at least one output axis; "
            f"got shape {tuple(f.shape)}"
        )


def _need_targets(targets: Tensor | None, shape: torch.Size, what: str) -> Tensor:
    """Return `targets` after checking it is there and has `shape`."""

    if targets is None:
        raise FactorError(f'kind="empirical" needs targets ({what} of shape {tuple(shape)})')

    if targets.shape != shape:
        raise FactorError(
            f"targets must be {what} of shape {tuple(shape)}; got shape {tuple(targets.shape)}"
        )

    return targets.detach()


def _check_classes(targets: Tensor, shape: torch.Size, classes: int) -> None:
    """Refuse targets that are not integer class indices in `[0, classes)` of `shape`."""

    y = targets.detach()

    if y.shape != shape:
        raise FactorError(
            f"targets must be class indices of shape {tuple(shape)}; got shape {tuple(y.shape)}"
        )

    if y.is_floating_point() or y.is_complex() or y.dtype == torch.bool:
        raise FactorError(f"targets must be integer class indices; got dtype {y.dtype}")

    if y.numel() and (y.min() < 0 or y.max() >= classes):
        raise FactorError(
            f"targets must be class indices in [0, {classes}); got {y.min().item()}.."
            f"{y.max().item()}. For void labels such as 255 or -100, pass ignore_index= "
            f"(hk.Categorical(ignore_index=255)); in compute, mask them with output_mask"
        )


def _check_labels(targets: Tensor, shape: torch.Size) -> None:
    """Refuse targets that are not labels in `[0, 1]` of `shape`."""

    y = targets.detach()

    if y.shape != shape:
        raise FactorError(
            f"targets must be labels of shape {tuple(shape)}; got shape {tuple(y.shape)}"
        )

    if y.numel() and not bool(((y >= 0) & (y <= 1)).all()):
        raise FactorError(
            f"targets must be labels in [0, 1] (soft labels are fine); got "
            f"{y.min().item()}..{y.max().item()}. For void labels such as -100, pass "
            f"ignore_index= (hk.Bernoulli(ignore_index=-100)); in compute, mask them with "
            f"output_mask"
        )


def _from_sqrt(s: Tensor, grouping: Grouping, signs: Tensor | None = None) -> OutputFactors:
    """Turn per-position square roots into factors.

    Args:
        s: `[N, *pos, C, K]`, with `s s^T` the Hessian at each position.
        grouping: See `Grouping`.
        signs: The signs of the factors, `[E, N]`, or `None`.

    Returns:
        Factors `[E, N, *pos, C]`, with `E = K` for `"columns"` and `E = P K` (`P` positions,
        position-major) for `"full"`. `"full"` keeps `s` and builds each factor when asked.
    """

    columns = s.movedim(-1, 0).contiguous()  # [K, N, *pos, C]

    if grouping == "columns":
        return OutputFactors(columns, signs)

    pos, c = s.shape[1:-2], s.shape[-2]
    p = math.prod(pos)
    where = torch.arange(p, device=s.device).reshape(1, 1, *pos, 1).expand(1, 1, *pos, c)

    return OutputFactors._per_position(columns, where, p, signs)


def categorical(
    f: Tensor,
    *,
    kind: Kind,
    targets: Tensor | None = None,
    generator: torch.Generator | None = None,
    mc_samples: int = 1,
    class_dim: int = -1,
    grouping: Grouping = "full",
) -> OutputFactors:
    """Factors of the softmax cross-entropy loss.

    The exact square root has column `c` equal to `sqrt(p_c) (e_c - p)`. An MC draw is
    `(onehot(y) - p) / sqrt(S)` with `y` drawn from `p`, and the empirical factor is
    `onehot(y) - p` at the targets.

    Args:
        f: Logits `[N, ...]`, the class axis at `class_dim`, any other axes positions.
        kind: `"exact"`, `"mc"` or `"empirical"`.
        targets: Class indices in `[0, C)` of `f`'s shape without the class axis. Needed
            for `"empirical"`; checked whenever given, for every kind, so a void
            label (255, -100) raises instead of being read as a class.
        generator: Random generator for `"mc"`. Labels are drawn with `torch.multinomial`
            over the logits flattened to `[(N, *positions), C]`, in that order.
        mc_samples: Number of draws `S` for `"mc"`.
        class_dim: The class axis of `f`.
        grouping: How exact factors of several positions are grouped.

    Returns:
        Factors `[E, N, *f.shape[1:]]`: `E = positions x C` for exact `"full"`, `E = C` for
        exact `"columns"`, `E = S` for `"mc"`, `E = 1` for `"empirical"`.

    Raises:
        ConfigurationError: Unknown `kind` or `grouping`, or `mc_samples < 1`.
        FactorError: `f` has no output axis, `class_dim` is out of range or the batch axis,
            or the targets are missing, of the wrong shape or type, or out of range.
    """

    _check_options(f, kind, grouping, mc_samples)

    # In at least float32, rounded once at the end: a bfloat16 softmax is coarse.
    out, f = f.dtype, f.to(_working(f.dtype))

    cd = _axis(f, class_dim, "class_dim")
    p = f.movedim(cd, -1).softmax(-1)
    c = p.shape[-1]
    shape = f.shape[:cd] + f.shape[cd + 1 :]

    if targets is not None:
        _check_classes(targets, shape, c)

    if kind == "exact":
        sp = p.sqrt()
        s = torch.diag_embed(sp) - p.unsqueeze(-1) * sp.unsqueeze(-2)
        fac = _from_sqrt(s, grouping)

    elif kind == "mc":
        flat = p.reshape(-1, c)
        draws = []

        for _ in range(mc_samples):
            y = torch.multinomial(flat.detach(), 1, generator=generator).squeeze(-1)
            onehot = torch.nn.functional.one_hot(y, c).to(p.dtype).reshape(p.shape)
            draws.append((onehot - p) / math.sqrt(mc_samples))

        fac = OutputFactors(torch.stack(draws))

    else:
        y = _need_targets(targets, shape, "class indices")
        fac = OutputFactors((torch.nn.functional.one_hot(y.long(), c).to(p.dtype) - p)[None])

    return fac._map(lambda t: t.movedim(-1, cd + 1))._cast(out)


def bernoulli(
    f: Tensor,
    *,
    kind: Kind,
    targets: Tensor | None = None,
    generator: torch.Generator | None = None,
    mc_samples: int = 1,
    grouping: Grouping = "full",
) -> OutputFactors:
    """Factors of the sigmoid binary cross-entropy loss.

    The exact square root is `sqrt(p (1 - p))` on the diagonal. An MC draw is
    `(y - p) / sqrt(S)` with `y ~ Bernoulli(p)`, and the empirical factor is `y - p` at the
    targets.

    Args:
        f: Logits `[N, ..., K]`. The last axis holds the columns, the others positions.
        kind: `"exact"`, `"mc"` or `"empirical"`.
        targets: Labels in `[0, 1]` of `f`'s shape (soft labels are fine). Needed for
            `"empirical"`; checked whenever given, for every kind.
        generator: Random generator for `"mc"`.
        mc_samples: Number of draws `S` for `"mc"`.
        grouping: How exact factors of several positions are grouped.

    Returns:
        Factors `[E, *f.shape]`.

    Raises:
        ConfigurationError: Unknown `kind` or `grouping`, or `mc_samples < 1`.
        FactorError: `f` has no output axis, or the targets are missing, of the wrong
            shape, or outside `[0, 1]`.
    """

    _check_options(f, kind, grouping, mc_samples)

    # In at least float32, rounded once at the end: a bfloat16 sigmoid is coarse.
    out, f = f.dtype, f.to(_working(f.dtype))
    p = torch.sigmoid(f)

    if targets is not None:
        _check_labels(targets, f.shape)

    if kind == "exact":
        fac = _from_sqrt(torch.diag_embed((p * (1 - p)).sqrt()), grouping)

    elif kind == "mc":
        draws = [
            (torch.bernoulli(p.detach(), generator=generator) - p) / math.sqrt(mc_samples)
            for _ in range(mc_samples)
        ]
        fac = OutputFactors(torch.stack(draws))

    else:
        y = _need_targets(targets, f.shape, "labels")
        fac = OutputFactors((y.to(p.dtype) - p).unsqueeze(0))

    return fac._cast(out)


def gaussian(
    f: Tensor,
    *,
    kind: Kind,
    sigma: float | Tensor = 1.0,
    targets: Tensor | None = None,
    generator: torch.Generator | None = None,
    mc_samples: int = 1,
    grouping: Grouping = "full",
) -> OutputFactors:
    """Factors of the Gaussian negative log-likelihood, whose Hessian is `diag(1 / sigma^2)`.

    The exact square root is `1 / sigma` on the diagonal. An MC draw is
    `eps / (sigma sqrt(S))` with `eps ~ N(0, I)`, and the empirical factor is
    `(y - f) / sigma^2` at the targets.

    Args:
        f: Predicted means `[N, ..., K]`. The last axis holds the columns, the others
            positions.
        kind: `"exact"`, `"mc"` or `"empirical"`.
        sigma: Standard deviation, positive: a number or a tensor broadcastable to `f`
            (one per output, say).
        targets: Targets of `f`'s shape. Needed for `"empirical"`.
        generator: Random generator for `"mc"`.
        mc_samples: Number of draws `S` for `"mc"`.
        grouping: How exact factors of several positions are grouped.

    Returns:
        Factors `[E, *f.shape]`.

    Raises:
        ConfigurationError: Unknown `kind` or `grouping`, or `mc_samples < 1`.
        FactorError: `f` has no output axis, `sigma` is not positive or does not broadcast
            to `f`, or the targets are missing or of the wrong shape.
    """

    _check_options(f, kind, grouping, mc_samples)

    # In at least float32, rounded once at the end.
    out, f = f.dtype, f.to(_working(f.dtype))
    sd = torch.as_tensor(sigma, dtype=f.dtype, device=f.device)

    if not _broadcasts(sd.shape, f.shape):
        raise FactorError(
            f"sigma of shape {tuple(sd.shape)} does not broadcast to f of shape {tuple(f.shape)}"
        )

    if not (sd > 0).all():
        raise FactorError("sigma must be positive")

    if kind == "exact":
        fac = _from_sqrt(torch.diag_embed((1 / sd).expand(f.shape)), grouping)

    elif kind == "mc":
        draws = [
            torch.randn(f.shape, generator=generator, dtype=f.dtype, device=f.device)
            / (sd * math.sqrt(mc_samples))
            for _ in range(mc_samples)
        ]
        fac = OutputFactors(torch.stack(draws))

    else:
        y = _need_targets(targets, f.shape, "targets")
        fac = OutputFactors(((y.to(f.dtype) - f) / sd**2).unsqueeze(0))

    return fac._cast(out)


def from_dense(hessian: Tensor, output_shape: tuple[int, ...]) -> OutputFactors:
    """Factors of any per-example output Hessian, through its eigendecomposition.

    With `H = Q diag(lambda) Q^T`, factor `e` is `sqrt(|lambda_e|) q_e` with sign
    `sign(lambda_e)`, so indefinite Hessians work too. An eigenvalue within
    `eps * K * max|lambda|` of zero (`eps` of the Hessian's dtype, and `sqrt(K)` in place of
    `K` in bfloat16 and float16) counts as zero and gets sign +1, so a PSD Hessian gives
    positive signs only. The decomposition runs in at least
    float32, and the factors come back in the Hessian's dtype.

    The factors keep the graph of `hessian`, through `torch.linalg.eigh`. Its gradient is
    not defined at repeated or zero eigenvalues; pass `hessian.detach()` when the factors
    need no gradient.

    Args:
        hessian: `[N, K, K]`, symmetric, with `K = prod(output_shape)`.
        output_shape: The shape of one example's output.

    Returns:
        Factors `[K, N, *output_shape]` with signs `[K, N]`.

    Raises:
        FactorError: `hessian` is not `[N, K, K]` or `K` does not match `output_shape`.
    """

    h = hessian

    if h.ndim != 3 or h.shape[1] != h.shape[2]:
        raise FactorError(f"hessian must be [N, K, K]; got shape {tuple(h.shape)}")

    k = h.shape[1]

    if math.prod(output_shape) != k:
        raise FactorError(
            f"output_shape {tuple(output_shape)} has {math.prod(output_shape)} entries, "
            f"but the hessian is {k} x {k}"
        )

    # In at least float32: torch has no eigh in bfloat16 or float16, and it would be unstable.
    lam, q = torch.linalg.eigh(h.to(_working(h.dtype)))
    v = (q * lam.abs().sqrt().unsqueeze(-2)).permute(2, 0, 1).to(h.dtype)

    # Rounding leaves a zero eigenvalue of a PSD Hessian at -1e-17, say: that is a zero. The
    # rounding is the Hessian's own, so the tolerance takes its dtype's epsilon. Rounding
    # each entry moves the eigenvalues by at most eps * ||H||_F <= eps * sqrt(K) * max|lambda|
    # (Weyl), which bounds the cutoff in bfloat16 and float16, where eps * K reaches 1 from
    # K = 128. float32 and float64 keep eps * K, far below any eigenvalue that matters.
    size = math.sqrt(k) if h.dtype in (torch.bfloat16, torch.float16) else k
    tol = torch.finfo(h.dtype).eps * size * lam.abs().amax(-1, keepdim=True)
    signs = torch.where(lam < -tol, -1.0, 1.0).to(h.dtype).T

    return OutputFactors(v.reshape(k, h.shape[0], *output_shape), signs.contiguous())


def _working(dtype: torch.dtype) -> torch.dtype:
    """The dtype the factors are computed in: `dtype` promoted to at least float32."""

    return torch.promote_types(dtype, torch.float32)
