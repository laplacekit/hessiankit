"""How `kfac(form="auto")` picks KFAC's form: the coherence `r`, and the choice.

`r` measures how much a layer's output gradients agree across an example's positions
(tokens, pixels). It is the trace of reduce's `G` over expand's on the first batch,
`sum_n w_n sum_e ||sum_t d_nte||^2` over `sum_n w_n sum_e sum_t ||d_nte||^2`. `Coherence`
computes its two sums as a reduction, alongside KFAC's own on the first batch.
"""

import warnings
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import ClassVar, Literal

import torch
from torch import Tensor

from hessiankit._reduce import coherent
from hessiankit.errors import HessiankitWarning
from hessiankit.reductions import Capture, KFACType, Layer, Requirements

REDUCE_COHERENCE = 4.0
"""With one output position per example, `form="auto"` takes reduce for a layer whose
coherence `r` on the first batch is above this, else expand. `r` is the trace of reduce's
`G` over expand's: `T` when the output gradients agree at all `T` positions, 1 when only
one position has them, near 0 when they cancel.

Measured against the trace of the exact GGN block (dense `torch.func`), KFAC's trace over
the exact one: a convolution before a global average pool, expand 0.06, reduce 0.96 to
1.00; a head averaged over 16 tokens, expand 0.17, reduce 1.00; attention keys, expand 0.54
to 0.93, reduce 0 (their gradients sum to zero over the positions). Between these, on conv
layers before pooling: at r = 2.1 expand keeps 0.79 and reduce 0.18; at r = 6.4 the two
about tie; from r = 7.4 reduce wins (0.95 against expand's 0.23 at r = 7.4). The crossover
lies somewhere in between, so `hk.plan` marks the layers with 2 <= r <= 8.
With several output positions the form is expand whatever `r` is: each position has its own
output, and reduce, which sums over them, keeps 0.20 of the trace of a SegFormer head's
projection upsampled to the labels, against expand's 0.93.
"""

CLOSE_CALL = (2.0, 8.0)
"""The range of `r`, ends included, where the better form is unclear: `hk.plan` marks a
layer whose form `"auto"` picked there."""

REDUCE_CANCEL_RATIO = 0.1
"""With `form="reduce"` given, `kfac` warns for a layer whose coherence `r` is below this on
the first batch: its output gradients cancel over the positions, and reduce's `G` with them.
`compute` warns the same way on its batch, for every layer a `KFAC` takes in reduce form.
"""

AUTO_REASON = (
    f"one output position: reduce where r > REDUCE_COHERENCE = {REDUCE_COHERENCE}, else expand"
)
SEVERAL_REASON = "expand: several output positions per example ({p})"

Form = Literal["auto", "expand", "reduce"] | Mapping[str, KFACType]
"""The `form` argument of `kfac`, `ekfac` and `plan`: `"auto"`, one form for every layer,
or a form by layer path (the layers not listed take `"auto"`)."""


def form_for(r: float | None, p: int) -> KFACType | None:
    """The form `form="auto"` takes for coherence `r` with `p` output positions per example.

    Reduce only for an output with one position and `r > REDUCE_COHERENCE`. With several
    output positions each position has its own output, and reduce, which sums over all of
    an example's positions, can make `G` 5 times too small (a SegFormer head upsampled to
    the labels), whatever `r` is.
    """

    if p != 1:
        return "expand"

    if r is None:
        return None

    return "reduce" if r > REDUCE_COHERENCE else "expand"


def close_call(r: float | None, p: int) -> bool:
    """Whether the better form is unclear: one output position and `r` in `CLOSE_CALL`."""

    return p == 1 and r is not None and CLOSE_CALL[0] <= r <= CLOSE_CALL[1]


def ratio(summed: Tensor, squares: Tensor) -> float:
    """`summed / squares` as a float; 1 when `squares` is 0 (no gradient reached the layer)."""

    return (summed / squares).item() if squares > 0 else 1.0


@dataclass(frozen=True)
class Coherence:
    """The two sums of `r` per layer, `(summed, squares)`: a reduction like any other."""

    requires: ClassVar[Requirements] = Requirements()

    def init(self, layer: Layer, /) -> tuple[Tensor, Tensor]:
        zero = torch.zeros((), dtype=layer.dtype, device=layer.device)

        return zero, zero

    def update(self, state: tuple[Tensor, Tensor], capture: Capture, /) -> tuple[Tensor, Tensor]:
        summed, squares = coherent(capture.d.detach(), capture.weight)

        return state[0] + summed, state[1] + squares

    def merge(self, a: tuple[Tensor, Tensor], b: tuple[Tensor, Tensor], /) -> tuple[Tensor, Tensor]:
        return a[0] + b[0], a[1] + b[1]


def given_forms(form: Form, layers: Iterable[str]) -> dict[str, KFACType]:
    """The layers whose form is given, with it: none under `"auto"`, all for one form."""

    if isinstance(form, Mapping):
        return dict(form)

    if form == "auto":
        return {}

    return dict.fromkeys(layers, form)


def pick(
    form: Form,
    p: int,
    r: Mapping[str, float],
    positions: Mapping[str, int],
    silent: Collection[str] = (),
) -> dict[str, KFACType]:
    """The form of each layer: the given one, else by `form_for`.

    A given `"reduce"` warns for each layer whose output gradients cancel. With one output
    position, a layer left to `"auto"` in `silent` (all its output gradients zero on the
    first batch, so `r` is undefined) warns that it takes expand without a measured `r`.

    Args:
        form: The `form` argument of `kfac`.
        p: The output's positions per example.
        r: Each layer's coherence on the first batch.
        positions: Each layer's positions per example, for the warning.
        silent: The layers whose output gradients were all zero on the first batch.
    """

    given = given_forms(form, r)

    for name in r:
        if p != 1 or name in given or name not in silent:
            continue

        warnings.warn(
            f"{name}: its output gradients are all zero on the first batch (or "
            f"the batch's weights are), so its form could not be measured and "
            f'is expand. Pass form="expand" or form="reduce" to choose',
            HessiankitWarning,
            stacklevel=5,
        )

    for name, f in given.items():
        if f != "reduce" or r[name] >= REDUCE_CANCEL_RATIO:
            continue

        warn_cancel(
            name,
            r[name],
            f"its {positions[name]} positions on the first batch",
            'Pass form="auto", which takes expand for such a layer, or form="expand"',
            stacklevel=5,
        )

    return {name: given.get(name) or form_for(v, p) or "expand" for name, v in r.items()}


def warn_cancel(name: str, r: float, where: str, instead: str, stacklevel: int) -> None:
    """Warn that the reduce form's `G` of a layer is close to zero.

    Args:
        name: The layer's path.
        r: Its coherence, below `REDUCE_CANCEL_RATIO`.
        where: Over what its output gradients cancel.
        instead: What to pass instead.
        stacklevel: The `stacklevel` `warnings.warn` would take in the caller.
    """

    warnings.warn(
        f"{name}: its output gradients cancel over {where}, so the reduce form's G is "
        f"close to zero (coherence r = {r:.3f}, below REDUCE_CANCEL_RATIO = "
        f"{REDUCE_CANCEL_RATIO}). {instead}",
        HessiankitWarning,
        stacklevel=stacklevel + 1,
    )
