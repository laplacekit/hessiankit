"""Likelihoods: output factors together with the output's event axes and void labels.

A likelihood says which axes of the model output form one event (the classes of a
pixel, the channels of a Gaussian image) and which are positions. Void labels are target
values that the loss ignores, set by `ignore_index` (-100 for padding tokens, 255 for
unlabeled pixels). A likelihood builds the output mask from them, in the form
`compute(output_mask=...)` takes, and gives factors that are zero at their positions. The
factors come from the helpers `categorical`, `bernoulli`, `gaussian` and `from_dense`;
void labels are replaced by a valid one before they are passed to a helper.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, get_args, runtime_checkable

import torch
from torch import Tensor, nn

from hessiankit.errors import ConfigurationError, FactorError
from hessiankit.factors import (
    Fisher,
    Grouping,
    OutputFactors,
    _from_sqrt,
    bernoulli,
    categorical,
    from_dense,
    gaussian,
)

_ALL: frozenset[Fisher] = frozenset(get_args(Fisher))


@runtime_checkable
class Likelihood(Protocol):
    """What `kfac` and the other one-call functions need from a likelihood.

    `f` is the model output `[N, ...]`, the batch axis first. Axes after the batch axis that
    are not event axes are positions (tokens, pixels).
    """

    def event_axes(self, f: Tensor, /) -> tuple[int, ...]:
        """The non-negative axes of `f` that form one event, the factors' columns."""
        ...

    def output_mask(self, f: Tensor, targets: Tensor | None, /) -> Tensor | None:
        """Boolean, one axis per axis of `f`, size 1 on event axes; `None` masks nothing."""
        ...

    def factors(
        self,
        f: Tensor,
        targets: Tensor | None,
        /,
        *,
        fisher: Fisher,
        mc_samples: int = 1,
        generator: torch.Generator | None = None,
        grouping: Grouping = "full",
    ) -> OutputFactors:
        """Output factors of the negative log-likelihood, zero at void positions."""
        ...

    def fishers(self) -> frozenset[Fisher]:
        """The kinds `factors` can give."""
        ...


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


def _keep(targets: Tensor, shape: torch.Size, ignore_index: float) -> Tensor:
    """`targets != ignore_index`, after checking the targets have `shape`."""

    if targets.shape != shape:
        raise FactorError(
            f"targets must be of shape {tuple(shape)} to find the void labels "
            f"(ignore_index={ignore_index}); got shape {tuple(targets.shape)}"
        )

    return targets.detach() != ignore_index


@dataclass(frozen=True)
class Categorical:
    """Softmax cross-entropy, the class axis at `class_dim`.

    Attributes:
        class_dim: The class axis of the logits: -1 for `[N, C]` and `[N, T, C]`, 1 for
            images `[N, C, H, W]`.
        ignore_index: The void label (`-100` for padding tokens, `255` for void pixels).
            Positions with it get zero factors and `False` in the output mask. `None` when
            no label is void. Any other label outside `[0, C)` raises `FactorError`, for
            every Fisher, so a void label is never read as a class by mistake.

    Examples:
        >>> import torch, hessiankit as hk
        >>> lik = hk.Categorical(class_dim=1, ignore_index=255)
        >>> f = torch.randn(2, 5, 4, 4)  # logits [N, C, H, W]
        >>> y = torch.randint(0, 5, (2, 4, 4))
        >>> y[0, 0, 0] = 255  # a void pixel
        >>> lik.event_axes(f)
        (1,)
        >>> lik.output_mask(f, y).shape
        torch.Size([2, 1, 4, 4])
        >>> lik.factors(f, y, fisher="empirical").num
        1
    """

    class_dim: int = -1
    ignore_index: int | None = None

    def event_axes(self, f: Tensor, /) -> tuple[int, ...]:
        """The class axis, as a non-negative axis of `f`."""

        return (_axis(f, self.class_dim, "class_dim"),)

    def output_mask(self, f: Tensor, targets: Tensor | None, /) -> Tensor | None:
        """`False` where the target is `ignore_index`, with the class axis of size 1.

        Returns:
            `None` without `ignore_index` or targets.

        Raises:
            FactorError: The targets are not of `f`'s shape without the class axis.
        """

        if self.ignore_index is None or targets is None:
            return None

        (cd,) = self.event_axes(f)
        shape = f.shape[:cd] + f.shape[cd + 1 :]

        return _keep(targets, shape, self.ignore_index).unsqueeze(cd)

    def factors(
        self,
        f: Tensor,
        targets: Tensor | None,
        /,
        *,
        fisher: Fisher,
        mc_samples: int = 1,
        generator: torch.Generator | None = None,
        grouping: Grouping = "full",
    ) -> OutputFactors:
        """Factors from `categorical`, zero at void positions.

        Args:
            f: Logits `[N, ...]`.
            targets: Class indices of `f`'s shape without the class axis. Needed for
                `"empirical"` and to find void labels.
            fisher: `"exact"`, `"mc"` or `"empirical"`.
            mc_samples: Number of draws for `"mc"`.
            generator: Random generator for `"mc"`.
            grouping: How exact factors of several positions are grouped.
        """

        mask = self.output_mask(f, targets)

        if mask is not None and targets is not None:
            targets = targets.where(mask.squeeze(self.event_axes(f)[0]), 0)

        fac = categorical(
            f,
            kind=fisher,
            targets=targets,
            generator=generator,
            mc_samples=mc_samples,
            class_dim=self.class_dim,
            grouping=grouping,
        )

        return fac if mask is None else fac.masked(mask)

    def fishers(self) -> frozenset[Fisher]:
        """All three kinds."""

        return _ALL


@dataclass(frozen=True)
class Bernoulli:
    """Sigmoid binary cross-entropy, elementwise.

    There are no event axes: every entry after the batch axis is a position with one
    column (`[N, 1]` for a binary classifier, `[N, H, W]` for a binary mask). Soft labels
    in `[0, 1]` are fine.

    Attributes:
        ignore_index: The void label. Entries with it get zero factors and `False` in the
            output mask. `None` when no label is void. Any other target outside `[0, 1]`
            raises `FactorError`, for every Fisher.

    Examples:
        >>> import torch, hessiankit as hk
        >>> lik = hk.Bernoulli(ignore_index=-100)
        >>> f = torch.randn(4, 1)
        >>> y = torch.tensor([[1.0], [0.0], [-100.0], [1.0]])
        >>> lik.event_axes(f)
        ()
        >>> lik.output_mask(f, y).squeeze(1).tolist()
        [True, True, False, True]
        >>> lik.factors(f, y, fisher="exact").vectors.shape
        torch.Size([1, 4, 1])
    """

    ignore_index: float | None = None

    def event_axes(self, f: Tensor, /) -> tuple[int, ...]:
        """No axis: every entry is a position."""

        return ()

    def output_mask(self, f: Tensor, targets: Tensor | None, /) -> Tensor | None:
        """`False` where the target is `ignore_index`, of `f`'s shape.

        Returns:
            `None` without `ignore_index` or targets.

        Raises:
            FactorError: The targets are not of `f`'s shape.
        """

        if self.ignore_index is None or targets is None:
            return None

        return _keep(targets, f.shape, self.ignore_index)

    def factors(
        self,
        f: Tensor,
        targets: Tensor | None,
        /,
        *,
        fisher: Fisher,
        mc_samples: int = 1,
        generator: torch.Generator | None = None,
        grouping: Grouping = "full",
    ) -> OutputFactors:
        """Factors from `bernoulli`, zero at void entries.

        Args:
            f: Logits `[N, ...]`.
            targets: Labels in `[0, 1]` of `f`'s shape. Needed for `"empirical"` and to
                find void labels.
            fisher: `"exact"`, `"mc"` or `"empirical"`.
            mc_samples: Number of draws for `"mc"`.
            generator: Random generator for `"mc"`.
            grouping: How exact factors of several positions are grouped; `"columns"`
                gives one factor.
        """

        mask = self.output_mask(f, targets)

        if mask is not None and targets is not None:
            targets = targets.where(mask, 0)

        # A trailing column axis of size 1, so every entry is a position for the helper.
        fac = bernoulli(
            f.unsqueeze(-1),
            kind=fisher,
            targets=None if targets is None else targets.unsqueeze(-1),
            generator=generator,
            mc_samples=mc_samples,
            grouping=grouping,
        )
        fac = OutputFactors(fac.vectors.squeeze(-1), fac.signs)

        return fac if mask is None else fac.masked(mask)

    def fishers(self) -> frozenset[Fisher]:
        """All three kinds."""

        return _ALL


@dataclass(frozen=True)
class Gaussian:
    """Gaussian negative log-likelihood with standard deviation `sigma`; `f` is the mean.

    Attributes:
        sigma: Positive: a number, or a tensor broadcastable to `f` (one per channel of
            images `[N, C, H, W]` is `[C, 1, 1]`).
        event_dim: The event axis: -1 for `[N, K]` and `[N, T, K]`, 1 for the channels
            of images `[N, C, H, W]`.

    Examples:
        >>> import torch, hessiankit as hk
        >>> lik = hk.Gaussian(sigma=0.1, event_dim=1)
        >>> f = torch.randn(2, 3, 8, 8)  # predicted noise [N, C, H, W]
        >>> lik.event_axes(f)
        (1,)
        >>> lik.factors(f, None, fisher="exact", grouping="columns").num
        3
    """

    sigma: float | Tensor = 1.0
    event_dim: int = -1

    def event_axes(self, f: Tensor, /) -> tuple[int, ...]:
        """The event axis, as a non-negative axis of `f`."""

        return (_axis(f, self.event_dim, "event_dim"),)

    def output_mask(self, f: Tensor, targets: Tensor | None, /) -> Tensor | None:
        """Always `None`: nothing is void."""

        return None

    def factors(
        self,
        f: Tensor,
        targets: Tensor | None,
        /,
        *,
        fisher: Fisher,
        mc_samples: int = 1,
        generator: torch.Generator | None = None,
        grouping: Grouping = "full",
    ) -> OutputFactors:
        """Factors from `gaussian`, with the event axis moved last for it and back.

        Args:
            f: Means `[N, ...]`.
            targets: Targets of `f`'s shape. Needed for `"empirical"`.
            fisher: `"exact"`, `"mc"` or `"empirical"`.
            mc_samples: Number of draws for `"mc"`.
            generator: Random generator for `"mc"`. MC draws follow the layout with the
                event axis last.
            grouping: How exact factors of several positions are grouped.
        """

        (ed,) = self.event_axes(f)
        sigma = self.sigma

        if isinstance(sigma, Tensor):
            try:
                fits = torch.broadcast_shapes(sigma.shape, f.shape) == f.shape
            except RuntimeError:
                fits = False

            if not fits:
                raise FactorError(
                    f"sigma of shape {tuple(sigma.shape)} does not broadcast to f of shape "
                    f"{tuple(f.shape)}"
                )

            sigma = sigma.to(f.dtype).expand(f.shape).movedim(ed, -1)

        fac = gaussian(
            f.movedim(ed, -1),
            kind=fisher,
            sigma=sigma,
            targets=None if targets is None else targets.movedim(ed, -1),
            generator=generator,
            mc_samples=mc_samples,
            grouping=grouping,
        )

        return OutputFactors(fac.vectors.movedim(-1, ed + 1), fac.signs)

    def fishers(self) -> frozenset[Fisher]:
        """All three kinds."""

        return _ALL


def _last_axes(f: Tensor, event_dims: int) -> tuple[int, ...]:
    """The last `event_dims` axes of `f`, after checking they leave the batch axis out."""

    if not 1 <= event_dims < f.ndim:
        raise FactorError(
            f"event_dims must be from 1 to {f.ndim - 1} for f of shape {tuple(f.shape)}; "
            f"got {event_dims}"
        )

    return tuple(range(f.ndim - event_dims, f.ndim))


def _check_grouping(grouping: str) -> None:
    """Raise on an unknown `grouping`."""

    if grouping not in get_args(Grouping):
        raise ConfigurationError(f"grouping must be one of {get_args(Grouping)}; got {grouping!r}")


def _hessian_factors(h: Tensor, f: Tensor, start: int, grouping: Grouping) -> OutputFactors:
    """Signed factors of the per-position Hessians `h`, `[N, *positions, K, K]`.

    Args:
        h: The Hessian at each position, of the event `f.shape[start:]` flattened to `K`.
        f: The model output; its axes from `start` on form one event.
        start: The first event axis of `f`.
        grouping: How the factors of several positions are grouped.
    """

    n, event = f.shape[0], f.shape[start:]
    pos = f.shape[1:start]
    k, p = math.prod(event), math.prod(pos)

    if p == 1:
        return from_dense(h.reshape(n, k, k), tuple(f.shape[1:]))

    # One eigendecomposition per position: vectors [K, N P, K], signs [K, N P].
    dense = from_dense(h.reshape(n * p, k, k), (k,))
    s = dense.vectors.reshape(k, n, *pos, k).movedim(0, -1)  # [N, *pos, entry, column]
    signs = torch.ones(k, n * p, dtype=s.dtype, device=s.device)

    if dense.signs is not None:
        signs = dense.signs

    signs = signs.reshape(k, n, *pos).movedim(0, -1)  # [N, *pos, column]

    if grouping == "full":
        v = _from_sqrt(s, "full")  # [P K, N, *pos, K], position-major
        e = signs.reshape(n, p * k).T.contiguous()
    elif bool((signs < 0).any()):
        plus = s * (signs > 0).unsqueeze(-2)
        minus = s * (signs < 0).unsqueeze(-2)
        v = _from_sqrt(torch.cat([plus, minus], -1), "columns")
        ones = torch.ones(k, n, dtype=s.dtype, device=s.device)
        e = torch.cat([ones, -ones])
    else:
        v = _from_sqrt(s, "columns")
        e = None

    return OutputFactors(v.reshape(v.shape[0], n, *pos, *event), e)


@dataclass(frozen=True)
class FromHessian:
    """Any likelihood, given its Hessian in the output.

    `hessian(f, targets)` returns the Hessian of the negative log-likelihood in the last
    `event_dims` axes of `f`, flattened row-major to `K` entries: `[N, K, K]`, or
    `[N, *positions, K, K]` when `f` has position axes between the batch and the event.
    It may be indefinite: the factors come from its eigendecomposition (`from_dense`), and
    negative eigenvalues give factors with sign -1. Only `fisher="exact"` is supported.

    Attributes:
        hessian: The per-example (per-position) Hessian, a function of `f` and the targets.
            It gets `f` promoted to at least float32 (float32 for a bfloat16 model), so cast
            any tensor it builds or takes from the model to `f.dtype`.
        event_dims: How many trailing axes of `f` form one event.

    Examples:
        >>> import torch, hessiankit as hk
        >>> def bradley_terry(f, y):  # f = [r_a, r_b], -log sigmoid(+-(r_a - r_b))
        ...     p = torch.sigmoid(f[:, 0] - f[:, 1])
        ...     a = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
        ...     return (p * (1 - p))[:, None, None] * a
        >>> lik = hk.FromHessian(bradley_terry)
        >>> lik.factors(torch.randn(4, 2), None, fisher="exact").dense().shape
        torch.Size([4, 2, 2])
    """

    hessian: Callable[[Tensor, Tensor | None], Tensor]
    event_dims: int = 1

    def event_axes(self, f: Tensor, /) -> tuple[int, ...]:
        """The last `event_dims` axes of `f`."""

        return _last_axes(f, self.event_dims)

    def output_mask(self, f: Tensor, targets: Tensor | None, /) -> Tensor | None:
        """Always `None`: nothing is void."""

        return None

    def factors(
        self,
        f: Tensor,
        targets: Tensor | None,
        /,
        *,
        fisher: Fisher,
        mc_samples: int = 1,
        generator: torch.Generator | None = None,
        grouping: Grouping = "full",
    ) -> OutputFactors:
        """Signed factors of `hessian(f, targets)`.

        Args:
            f: The model output `[N, ...]`.
            targets: Passed on to `hessian`.
            fisher: Must be `"exact"`.
            mc_samples: Unused.
            generator: Unused.
            grouping: How the factors of several positions are grouped. With `"columns"`,
                column `k` of every position goes in one factor per sign, so `E` is `K`, or
                `2 K` when some eigenvalue is negative.

        Raises:
            ConfigurationError: Unknown `grouping`.
            FactorError: `fisher` is not `"exact"`, or the Hessian has the wrong shape.
        """

        _check_grouping(grouping)

        if fisher != "exact":
            raise FactorError(
                f'FromHessian gives fisher="exact" only; got {fisher!r}. Pass fisher="exact", '
                "or build MC or empirical factors yourself and pass them to compute"
            )

        axes = self.event_axes(f)
        k = math.prod(f.shape[axes[0] :])
        want = (*f.shape[: axes[0]], k, k)

        # The Hessian from the output in at least float32, as for the other likelihoods.
        h = self.hessian(f.to(torch.promote_types(f.dtype, torch.float32)), targets)

        if tuple(h.shape) != want:
            raise FactorError(
                f"hessian(f, targets) must be [N, *positions, K, K] = {list(want)} for f of "
                f"shape {tuple(f.shape)} and event_dims={self.event_dims}; "
                f"got shape {tuple(h.shape)}"
            )

        fac = _hessian_factors(h, f, axes[0], grouping)
        signs = None if fac.signs is None else fac.signs.to(f.dtype)

        return OutputFactors(fac.vectors.to(f.dtype), signs)

    def fishers(self) -> frozenset[Fisher]:
        """Only `"exact"`."""

        return frozenset({"exact"})


@dataclass(frozen=True)
class FromLoss:
    """Any loss of one example; its Hessian in the output comes from `torch.func`.

    `loss(f_i, y_i)` returns the loss of one example, or of one position when `f` has
    position axes between the batch and the event. `f_i` is the last `event_dims` axes of
    `f`; `y_i` is the targets at the same batch and position indices, with the targets'
    remaining axes as they are (`[N, T]` class indices for `[N, T, C]` logits). The loss
    returns a scalar, and **hessiankit** sums over the examples and positions. A torch loss
    module works with `reduction="sum"`. A functional loss defaults to `"mean"` too
    (`F.mse_loss`, `F.cross_entropy`), which divides the Hessian by the event size: pass
    `reduction="sum"` to it, as in `lambda f, y: F.mse_loss(f, y, reduction="sum")`.

    The Hessian in `f_i` is `torch.func.vmap` of `torch.func.hessian(loss)` over the batch
    and position axes, and the factors are `FromHessian`'s: signed when the loss is not
    convex in `f`. The loss must run under `vmap`: no `.item()`, and no Python `if` on a
    tensor's value (`torch.where` works). No label is void: a label that the loss
    ignores gives a zero Hessian, but is still included in KFAC's `A` and in
    `total_weight`. Pass `position_mask` to drop such positions, or use
    `hk.Categorical`'s `ignore_index`.

    Attributes:
        loss: The loss of one example (position), a function of `f_i` and `y_i`, or a
            torch loss module with `reduction="sum"`.
        event_dims: How many trailing axes of `f` form one event.

    Raises:
        ConfigurationError: `loss` is a module whose `reduction` is not `"sum"`.

    Examples:
        >>> import torch, hessiankit as hk
        >>> lik = hk.FromLoss(torch.nn.HuberLoss(reduction="sum"))  # delta = 1
        >>> f = torch.zeros(4, 3)
        >>> y = torch.tensor([0.5, -0.2, 3.0]).expand(4, 3)  # the last beyond delta
        >>> lik.factors(f, y, fisher="exact").dense()[0].diagonal()
        tensor([1., 1., 0.])
    """

    loss: Callable[[Tensor, Tensor], Tensor]
    event_dims: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.loss, nn.Module):
            return

        # torch's loss modules keep the reduction in the public attribute `reduction`.
        reduction = getattr(self.loss, "reduction", "sum")

        if reduction != "sum":
            name = type(self.loss).__name__
            why = {
                "mean": ", which divides each example's Hessian by the size of its event",
                "none": ", which returns no scalar",
            }.get(reduction, "")

            raise ConfigurationError(
                f"FromLoss takes the loss of one example and sums it, so the loss must sum: "
                f'pass {name}(reduction="sum"); got reduction={reduction!r}{why}'
            )

    def event_axes(self, f: Tensor, /) -> tuple[int, ...]:
        """The last `event_dims` axes of `f`."""

        return _last_axes(f, self.event_dims)

    def output_mask(self, f: Tensor, targets: Tensor | None, /) -> Tensor | None:
        """Always `None`: nothing is void."""

        return None

    def factors(
        self,
        f: Tensor,
        targets: Tensor | None,
        /,
        *,
        fisher: Fisher,
        mc_samples: int = 1,
        generator: torch.Generator | None = None,
        grouping: Grouping = "full",
    ) -> OutputFactors:
        """Factors of the loss's Hessian (`"exact"`) or of its gradient (`"empirical"`).

        Args:
            f: The model output `[N, ...]`.
            targets: `[N, *positions, ...]`, the batch and position axes of `f` first.
            fisher: `"exact"` or `"empirical"`. The empirical factor is the negative
                gradient of the loss in `f`, one factor per example, as for the other
                likelihoods.
            mc_samples: Unused.
            generator: Unused.
            grouping: How the exact factors of several positions are grouped, as for
                `FromHessian`.

        Raises:
            ConfigurationError: Unknown `fisher` or `grouping`.
            FactorError: `fisher="mc"`, no targets, targets without the batch and position
                axes of `f`, a loss that does not return a scalar, or a loss that fails
                under `torch.func.vmap`.
        """

        _check_grouping(grouping)

        if fisher not in get_args(Fisher):
            raise ConfigurationError(f"fisher must be one of {get_args(Fisher)}; got {fisher!r}")

        if fisher == "mc":
            raise FactorError(
                'FromLoss has no sampler for fisher="mc": a loss gives no distribution to draw '
                'targets from. Pass fisher="exact" or "empirical"'
            )

        if targets is None:
            raise FactorError(
                "FromLoss needs targets: loss(f_i, y_i) takes each example's target. Pass "
                "batches of (inputs, targets)"
            )

        start = self.event_axes(f)[0]
        lead, event = tuple(f.shape[:start]), tuple(f.shape[start:])

        if tuple(targets.shape[:start]) != lead:
            raise FactorError(
                f"targets must start with the batch and position axes of f, {lead}, for f of "
                f"shape {tuple(f.shape)} and event_dims={self.event_dims}; got shape "
                f"{tuple(targets.shape)}"
            )

        # One row per example and position, in at least float32: the loss Hessian and its
        # eigendecomposition aren't formed in bfloat16 or float16.
        rows = math.prod(lead)
        work = torch.promote_types(f.dtype, torch.float32)
        f_rows = f.reshape(rows, *event).to(work)
        y_rows = targets.reshape(rows, *targets.shape[start:])

        if y_rows.is_floating_point():
            y_rows = y_rows.to(torch.promote_types(y_rows.dtype, work))
        exact = fisher == "exact"
        inner = torch.func.hessian(self.loss) if exact else torch.func.grad(self.loss)

        # One call outside vmap, so both Fishers name a loss that isn't scalar.
        with torch.no_grad():
            first = self.loss(f_rows[0].detach(), y_rows[0]) if rows else torch.zeros(())

        if not isinstance(first, Tensor) or first.ndim != 0:
            got = type(first).__name__

            if isinstance(first, Tensor):
                got = f"a tensor of shape {tuple(first.shape)}"

            raise FactorError(
                f"loss(f_i, y_i) must return a scalar tensor; on the first example (f_i of "
                f"shape {event}) it returned {got}"
            )

        try:
            out = torch.func.vmap(inner)(f_rows, y_rows)
        except Warning:
            raise
        except Exception as error:
            raise FactorError(
                f"FromLoss runs loss(f_i, y_i) under torch.func.vmap, with "
                f"torch.func.{'hessian' if exact else 'grad'}, and it failed with "
                f"{type(error).__name__}: {error}. The loss must run on one example's tensors "
                f"under vmap: no .item(), and no Python if on a tensor's value (torch.where "
                f"works)"
            ) from error

        if not exact:
            return OutputFactors(-out.reshape(f.shape).unsqueeze(0).to(f.dtype))

        k = math.prod(event)
        fac = _hessian_factors(out.reshape(*lead, k, k), f, start, grouping)
        signs = None if fac.signs is None else fac.signs.to(f.dtype)

        return OutputFactors(fac.vectors.to(f.dtype), signs)

    def fishers(self) -> frozenset[Fisher]:
        """`"exact"` and `"empirical"`."""

        return frozenset({"exact", "empirical"})
