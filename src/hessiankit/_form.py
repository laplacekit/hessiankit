"""KFAC's form under the front door's `form="auto"`: the coherence `r` and the choice.

`r` is the trace of reduce's `G` over expand's on the first batch,
`sum_n w_n sum_e ||sum_t d_nte||^2` over `sum_n w_n sum_e sum_t ||d_nte||^2`. `Coherence`
computes its two sums as a reduction, alongside KFAC's own on the first batch.
"""

import warnings
from collections.abc import Collection, Mapping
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
`G` over expand's: `T` when the output gradients agree at all `T` positions, 1 when one
position has them, near 0 when they cancel.

Measured against the trace of the exact GGN block (dense `torch.func`), KFAC's trace over
the exact one: a convolution before a global average pool, expand 0.06, reduce 0.96 to
1.00; a head averaged over 16 tokens, expand 0.17, reduce 1.00; attention keys, expand 0.54
to 0.93, reduce 0 (their gradients sum to zero over the positions). Between these, on conv
layers before pooling: at r = 2.1 expand keeps 0.79 and reduce 0.18; at r = 6.4 the two
about tie; from r = 7.4 reduce wins (0.95 against expand's 0.23 at r = 7.4). The crossover
lies somewhere in between, so `hk.plan` flags the layers whose `r` falls in `CLOSE_CALL`.
With several output positions the form is expand regardless: a SegFormer head's projection
upsampled to the labels has `r` 2.4, and reduce 0.20 against expand's 0.93.
"""

CLOSE_CALL = (2.0, 8.0)
"""The range of `r`, ends included, where expand and reduce are close and `hk.plan` flags
a layer whose form `form="auto"` picked."""

REDUCE_CANCEL_RATIO = 0.1
"""With `form="reduce"` given, `kfac` warns for a layer whose coherence `r` is below this on
the first batch: its output gradients cancel over the positions, and reduce's `G` with them.
"""

AUTO_REASON = (
    f"one output position: reduce where r > REDUCE_COHERENCE = {REDUCE_COHERENCE}, else expand"
)
SEVERAL_REASON = "expand: several output positions per example ({p})"


def form_for(r: float | None, p: int) -> Literal["expand", "reduce"] | None:
    """The form `form="auto"` takes for coherence `r` with `p` output positions per example.

    Reduce only for an output with one position and `r > REDUCE_COHERENCE`. With several
    output positions, upsampling makes neighbouring positions coherent (`r` 2 to 3 in a
    SegFormer head) while each still has its own output, and reduce, which sums over all of
    an example's positions, can make `G` 5 times too small.
    """

    if p != 1:
        return "expand"

    if r is None:
        return None

    return "reduce" if r > REDUCE_COHERENCE else "expand"


def close_call(r: float | None, p: int) -> bool:
    """Whether `form="auto"` picks between close forms: one output position, `r` in range."""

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


def pick(
    form: Literal["auto", "expand", "reduce"],
    p: int,
    r: Mapping[str, float],
    positions: Mapping[str, int],
    silent: Collection[str] = (),
) -> dict[str, KFACType]:
    """The form of each layer: by `form_for` under `"auto"`, else the given one.

    A given `"reduce"` warns for each layer whose output gradients cancel. Under `"auto"`
    with one output position, a layer in `silent` (no output gradient counted on the first
    batch, so `r` is undefined) warns that it takes expand without a measured `r`.

    Args:
        form: The front door's `form`.
        p: The output's positions per example.
        r: Each layer's coherence on the first batch.
        positions: Each layer's positions per example, for the warning.
        silent: The layers whose output gradients were all zero on the first batch.
    """

    if form == "auto":
        if p == 1:
            for name in r:
                if name not in silent:
                    continue

                warnings.warn(
                    f"{name}: its output gradients are all zero on the first batch (or "
                    f"the batch's weights are), so its form was decided without signal and "
                    f'is expand. Pass form="expand" or form="reduce" to choose',
                    HessiankitWarning,
                    stacklevel=5,
                )

        return {name: form_for(v, p) or "expand" for name, v in r.items()}

    if form == "reduce":
        for name, v in r.items():
            if v >= REDUCE_CANCEL_RATIO:
                continue

            warnings.warn(
                f"{name}: its output gradients cancel over its {positions[name]} "
                f"positions on the first batch, so the reduce form's G is close to zero "
                f"(coherence r = {v:.3f}, below REDUCE_CANCEL_RATIO = {REDUCE_CANCEL_RATIO}). "
                f'Pass form="auto", which takes expand for such a layer, or form="expand"',
                HessiankitWarning,
                stacklevel=5,
            )

    return dict.fromkeys(r, form)
