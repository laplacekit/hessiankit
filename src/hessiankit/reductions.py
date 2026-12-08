"""Reductions: what an approximation does with each layer's inputs and output gradients.

`compute` runs the model once and backpropagates the output factors one at a time. For
every requested layer and every output factor it hands a `Capture` (the layer's inputs `x`
and output gradients `d`, with the masks, weights and signs that go with them) to each
reduction, which folds it into its state. States are per-batch sums: two states merge
into the state of both batches, and `init` gives the zero.

`Diagonal`, `KFAC`, `EKFAC` and `Dense` are the built-in reductions, written against the
same protocol.
A new approximation is a class with `requires`, `init`, `update` and `merge`, passed to
`compute(reductions=...)` or `hk.estimate`; `hessiankit.testing.check_reduction` tests it.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, Literal, Protocol, TypeVar, get_args, runtime_checkable

import torch
from torch import Tensor, nn

from hessiankit._reduce import (
    dense_sum,
    diagonal_sum,
    ekfac_sum,
    kfac_a,
    kfac_g,
    one_hot_diagonal_sum,
)
from hessiankit.errors import ConfigurationError
from hessiankit.factors import Grouping
from hessiankit.results import LayerDense, LayerDiagonal, LayerEKFAC, LayerKron

KFACType = Literal["expand", "reduce"]
"""How KFAC treats several positions per example: expand them as examples, or sum them."""

APositions = Literal["all", "support"]
"""Which positions KFAC's `A` and `T_n` include: all counted ones, or only those where the
layer's output gradient is nonzero for some output factor."""

ConvGroups = Literal["separate", "average"]
"""KFAC on a grouped convolution: one pair of factors per group, or one pair of the inputs
averaged over the groups (Curvlinops 3.0.1)."""


@dataclass(frozen=True)
class Requirements:
    """What a reduction needs from the output factors, checked before any backward pass.

    Attributes:
        signs_allowed: Whether the reduction takes output factors with negative signs (an
            indefinite output Hessian, from `hk.from_dense`). With `False`, `compute` raises
            `FactorError` for such factors, naming the reduction, before any backward pass.
            KFAC needs a positive semidefinite output Hessian, so it sets `False`; the
            diagonal sets `True`.
        grouping: How `hk.estimate` groups exact output factors of several
            positions for this reduction: `"full"` (one factor per position and column,
            exact for any reduction) or `"columns"` (fewer factors, exact for KFAC's expand
            form when positions don't interact, an approximation otherwise). `None` takes
            `"full"`. `compute` takes the factors as given.
        one_hot: Whether the reduction takes layers whose rule hands over token ids
            (`nn.Embedding` under `hk.EmbeddingRule`): `Capture.x` is then ids `[N, T]`.
            With `False`, `compute` raises `ConfigurationError` for such a layer before any
            backward pass, and the one-call functions leave it out under `layers=None`. The
            diagonal sets `True`.
    """

    signs_allowed: bool = True
    grouping: Grouping | None = None
    one_hot: bool = False


@dataclass(frozen=True)
class Layer:
    """A requested layer, as a reduction's `init` and every `Capture` see it.

    Attributes:
        name: The module path, as `named_modules` gives it.
        module: The module. Read it, never change it.
        weight_shape: The shape of the layer's weight.
        d_in: `D_in`, the input features per group, without the bias column. The weight
            flattens to `[d_out, d_in]`.
        d_out: `D_out`, the output features (all groups).
        groups: `G`, the groups of output channels (a grouped convolution's `groups`; 1
            otherwise). Group `g` holds output features `g * D_out / G` to
            `(g + 1) * D_out / G - 1`, and depends only on its own inputs `x[:, :, g]`.
        has_bias: Whether the layer has a bias.
        dtype: The dtype of the results, `compute`'s `dtype`. `x` and `d` come in it.
        device: The device of the results. `meta` when `hk.plan` or `hk.estimate` sizes the
            states (see `Reduction`).
        transposed: Whether the weight is stored `[d_in, d_out]` (its rule's `transposed`,
            as GPT-2's `Conv1D` under `LinearRule(transposed=True)`), so that it flattens
            to the transpose of `[d_out, d_in]`.
        one_hot: Whether the rule hands over token ids (its `one_hot`): the layer is linear
            in one-hot inputs of size `d_in`, `groups` is 1, it has no bias, and
            `Capture.x` holds the ids. An `nn.Embedding` has `d_in = V`, `d_out = E` and
            `transposed`.
        num_parameters: `P`, the entries of the weight and the bias (a property).
    """

    name: str
    module: nn.Module
    weight_shape: tuple[int, ...]
    d_in: int
    d_out: int
    groups: int
    has_bias: bool
    dtype: torch.dtype
    device: torch.device
    transposed: bool = False
    one_hot: bool = False

    @property
    def num_parameters(self) -> int:
        """The number of entries of the weight and the bias."""

        return self.d_out * self.d_in + (self.d_out if self.has_bias else 0)


@dataclass(frozen=True)
class Capture:
    """One layer's inputs and output gradients for one output factor of one batch.

    With `N` examples and `T` positions per example (tokens, the output pixels of a
    convolution; 1 for a layer on `[N, D]`), the per-example gradient of the layer's weight,
    for this output factor `v_ne`, is `sum_t d_nt x_nt^T` per group, and with the bias column
    it gives the bias's gradient too:

        dg = d.unflatten(-1, (layer.groups, -1))           # [N, T, G, D_out / G]
        grad = einsum("ntgo,ntgi->ngoi", dg, x)            # [N, G, D_out / G, D_in (+1)]

    The weighted, signed sum over examples, `sum_n weight_n sign_n grad_n grad_n^T`, is the
    layer's block of the GGN for this factor; summed over the factors and batches, the GGN.

    Masks come in two kinds. A removed position (masked by an entry of `compute`'s `masks`,
    or by the `position_mask` of `hk.kfac` and the other one-call functions) is zero in `x`
    (bias column included) and in `d`, and 0 in `count_mask`. A position an output mask
    leaves out of the count (a void label such as -100 at the output layer's positions)
    keeps its `x` and `d`, since it can still feed kept outputs, and is 0 in `count_mask`
    only. Normalizers such as KFAC's `A` and `T_n` should use `count_mask`.

    Under `create_graph`, `x` and `d` carry their graph, so a state built from them is
    differentiable in the parameters; `sign`, `weight`, `count_mask`, `positions` and
    `support` are constants.

    Attributes:
        layer: The layer (`Layer`): its name, module, sizes and the dtype of the results.
        x: The inputs, `[N, T, G, D_in + 1]` with a column of ones last when the layer has a
            bias, else `[N, T, G, D_in]`. Zero at removed positions. For a layer whose rule
            hands over token ids (`layer.one_hot`), the ids `[N, T]` (int64; `-1` adds to no
            row), not masked: removed positions are zero in `d`.
        d: The output gradients for this factor, `[N, T, D_out]`. Zero at removed
            positions, and zero wherever the factor doesn't reach.
        sign: `[N]`, the factor's sign per example: +1, or -1 for factors of an indefinite
            output Hessian (only for a reduction whose `requires.signs_allowed`).
        weight: `[N]`, the example weights, 0 for an example with no counted position. A
            weight `k` stands for the example repeated `k` times.
        count_mask: `[N, T]`, 1 at the counted positions and 0 elsewhere, in the dtype of
            the results.
        positions: `[N]`, `T_n = count_mask.sum(1)`, the counted positions per example.
        support: `[N, T]` bool, the positions where `d` was nonzero for this output factor
            or an earlier one of the batch. On the last factor (`last`), this covers every
            factor.
        factor: The index `e` of this output factor, from 0.
        num_factors: `E`, the output factors of the batch. Every layer gets one capture
            per factor, in order: for factor 0 every layer, then for factor 1, and so on.
    """

    layer: Layer
    x: Tensor
    d: Tensor
    sign: Tensor
    weight: Tensor
    count_mask: Tensor
    positions: Tensor
    support: Tensor
    factor: int
    num_factors: int

    @property
    def last(self) -> bool:
        """Whether this is the batch's last output factor: `factor == num_factors - 1`."""

        return self.factor == self.num_factors - 1


S = TypeVar("S")


@runtime_checkable
class Reduction(Protocol[S]):
    """Folds captures into a state of type `S`: a per-batch sum, with a zero and a `+`.

    `compute` calls `init` once per layer and batch, then `update` once per output factor
    with that layer's `Capture`, threading the state. `Result.__add__` combines the states
    of two batches with `merge`. The three must form a monoid, which
    `hessiankit.testing.check_reduction` tests:

    - `merge(init(layer), s)` and `merge(s, init(layer))` equal `s`;
    - the state of a batch equals `merge` of the states of its two halves;
    - `merge` is associative.

    In practice, `update` adds to the state what one capture contributes, and `merge` adds
    two states. A state can be any value: a tensor, a dataclass of tensors, a tuple. It is
    a value: `update` and `merge` return a new state and never change their arguments
    (`s = s + ...`, not `s += ...`), since the same state can be merged more than once.

    The laws check only how states compose. A reduction that ignores the
    signs, is off by a constant factor, adds a per-batch term once per output factor
    instead of once per batch, or uses one group of a grouped convolution for all of them
    passes them. Give `check_reduction` a `reference` whenever an exact answer exists.

    `hk.plan(..., reductions=...)` and `hk.estimate` call `init` once per layer with
    `layer.device` the `meta` device before the first batch, to size the states without
    allocating them. An `init` that reads data then fails there; the plan only reports
    its memory as unknown, and `estimate` goes on. `compute` never does this.

    A reduction of a later pass holds tensors of an earlier one as fields (eigenbases,
    factors). `x` and `d` arrive in the run's dtype (`layer.dtype`, float32 in
    `check_reduction`'s float32 run), so cast such fields to `layer.dtype` and
    `layer.device` in `init` or `update`.

    `requires` is only read, so a class attribute (`requires = hk.Requirements()`) is enough.
    """

    @property
    def requires(self) -> Requirements:
        """What the reduction needs: negative signs or not, and a grouping of exact factors."""
        ...

    def init(self, layer: Layer, /) -> S:
        """The zero state of `layer`, on `layer.device` in `layer.dtype`."""
        ...

    def update(self, state: S, capture: Capture, /) -> S:
        """`state` with one capture (one layer, one output factor, one batch) added."""
        ...

    def merge(self, a: S, b: S, /) -> S:
        """The state of the batches of `a` and `b` together."""
        ...


@dataclass(frozen=True)
class Diagonal:
    """The exact diagonal of the GGN, per layer, as a `LayerDiagonal`.

    For each parameter, `sum_n w_n sum_e s_ne (J_n^T v_ne)^2`, `J_n` the Jacobian of example
    `n`'s output in that parameter: the square of the per-example gradient, summed over the
    output factors. It takes negative signs. With several positions per example, the
    per-example gradient sums over the positions before squaring, so the reduction forms it
    `[N, D_out, D_in]` a chunk of examples at a time.

    Attributes:
        chunk_bytes: Upper bound on the bytes of per-example gradients held at once, for
            layers with several positions per example. At least one example is always
            taken.

    Examples:
        >>> import torch, hessiankit as hk
        >>> from torch import nn
        >>> model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)).eval()
        >>> x = torch.randn(16, 4)
        >>> r = hk.compute(
        ...     model, None, x, lambda f: hk.categorical(f, kind="exact"),
        ...     layers=["2"], reductions={"diagonal": hk.Diagonal()},
        ... )
        >>> r.diagonal["2"].weight.shape
        torch.Size([3, 8])
    """

    chunk_bytes: int = 2**28
    requires: ClassVar[Requirements] = Requirements(signs_allowed=True, one_hot=True)

    def __post_init__(self) -> None:
        if isinstance(self.chunk_bytes, bool) or self.chunk_bytes < 1:
            raise ConfigurationError(f"chunk_bytes must be at least 1; got {self.chunk_bytes}")

    def init(self, layer: Layer, /) -> LayerDiagonal:
        """Zeros shaped like the weight and the bias."""

        zeros = torch.zeros(layer.weight_shape, dtype=layer.dtype, device=layer.device)
        bias = None

        if layer.has_bias:
            bias = torch.zeros(layer.d_out, dtype=layer.dtype, device=layer.device)

        return LayerDiagonal(zeros, bias, torch.zeros((), dtype=layer.dtype, device=layer.device))

    def update(self, state: LayerDiagonal, capture: Capture, /) -> LayerDiagonal:
        """Add the squared per-example gradients of one output factor."""

        c = capture
        layer = c.layer
        bias = state.bias

        if layer.one_hot:
            # [d_in, d_out]: the weight's own layout when transposed, as an embedding's.
            out = one_hot_diagonal_sum(c.x, c.d, c.weight * c.sign, layer.d_in)
            out = out if layer.transposed else out.T

        else:
            out = diagonal_sum(c.d, c.x, c.weight * c.sign, self.chunk_bytes)

            if bias is not None:
                out, bias = out[:, :-1], bias + out[:, -1]

            if layer.transposed:
                out = out.T

        # The examples count once per batch, not once per output factor.
        total = state.total_weight + c.weight.sum() if c.last else state.total_weight

        return LayerDiagonal(state.weight + out.reshape(layer.weight_shape), bias, total)

    def merge(self, a: LayerDiagonal, b: LayerDiagonal, /) -> LayerDiagonal:
        """`a + b`."""

        return a + b


@dataclass(frozen=True)
class KFAC:
    """KFAC's Kronecker factors, per layer, as a `LayerKron`.

    With `T_n` the counted positions of example `n` (`Capture.positions`), `m_nt` the count
    mask and `xbar_n` the mean of its counted inputs:

    - expand: `A = sum_n w_n / T_n sum_t m_nt x_nt x_nt^T`,
      `G = sum_n w_n sum_t sum_e d_nte d_nte^T`;
    - reduce: `A = sum_n w_n xbar_n xbar_n^T`,
      `G = sum_n w_n sum_e (sum_t d_nte)(sum_t d_nte)^T`.

    `G` adds up over the output factors; `A` is taken once per batch, on its last factor,
    so that with `a_positions="support"` it includes the positions any factor reached.
    A grouped convolution (`G > 1` groups) gets one `A` and one `G` per group by default,
    from that group's inputs and output gradients, stacked on a leading axis (see
    `LayerKron`). Negative signs raise `FactorError` (`requires.signs_allowed` is `False`),
    since KFAC approximates a positive semidefinite GGN or Fisher.

    Attributes:
        form: `"expand"` or `"reduce"` for every layer, or a form by layer path.
        a_positions: `"all"` includes every counted position in `A` and `T_n`, as Curvlinops
            does. `"support"` includes only those where the layer's output gradient is
            nonzero for some output factor (`Capture.support` on the last factor): a head
            that runs on every token, of which only one reaches the output, gets that
            token's `A`. An example with no such position (a head it doesn't use, a ReLU
            layer with every unit off) keeps all its counted positions, as with `"all"`,
            since it is still included in `total_weight`. Neither changes `G` or
            `total_weight`. `hk.kfac` uses `"support"`.
        conv_groups: For a grouped convolution, `"separate"` gives each group its own
            factors, `A` `[G, D_in (+1), D_in (+1)]` and `G` `[G, D_out / G, D_out / G]`:
            the GGN approximated block-diagonally over the groups. The blocks between groups
            are dropped, though the GGN's aren't zero in general; each group's block is
            KFAC's, as for an ungrouped layer. `"average"` averages the inputs over the
            groups and keeps one full `G` `[D_out, D_out]`, as Curvlinops 3.0.1 does; it is
            a cruder approximation (see Conventions). Layers with one group get the same
            2-D factors either way. `hk.kfac` uses `"separate"`.

    Examples:
        >>> import torch, hessiankit as hk
        >>> from torch import nn
        >>> model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)).eval()
        >>> x = torch.randn(16, 4)
        >>> r = hk.compute(
        ...     model, None, x, lambda f: hk.categorical(f, kind="exact"),
        ...     layers=["0", "2"], reductions={"kron": hk.KFAC({"0": "reduce", "2": "expand"})},
        ... )
        >>> r.kron["2"].a.shape, r.kron["2"].g.shape, r.kron["0"].form
        (torch.Size([9, 9]), torch.Size([3, 3]), 'reduce')
    """

    form: KFACType | Mapping[str, KFACType] = "expand"
    a_positions: APositions = "all"
    conv_groups: ConvGroups = "separate"
    requires: ClassVar[Requirements] = Requirements(signs_allowed=False)

    def __post_init__(self) -> None:
        forms = self.form.values() if isinstance(self.form, Mapping) else [self.form]

        for form in forms:
            if isinstance(form, bool) or form not in get_args(KFACType):
                raise ConfigurationError(
                    f"KFAC's form must be 'expand' or 'reduce', or such a form by layer path; "
                    f"got {self.form!r}"
                )

        if self.a_positions not in get_args(APositions):
            raise ConfigurationError(
                f"a_positions must be 'all' or 'support'; got {self.a_positions!r}"
            )

        if self.conv_groups not in get_args(ConvGroups):
            raise ConfigurationError(
                f"conv_groups must be 'separate' or 'average'; got {self.conv_groups!r}"
            )

    def form_of(self, layer: str) -> KFACType:
        """The form of `layer`."""

        if not isinstance(self.form, Mapping):
            return self.form

        if layer not in self.form:
            raise ConfigurationError(
                f"KFAC(form=...) has no form for layer {layer!r}; it has forms for "
                f"{sorted(self.form)}. Give every requested layer a form"
            )

        return self.form[layer]

    def init(self, layer: Layer, /) -> LayerKron:
        """Zero factors of the layer's sizes, with its form."""

        a = layer.d_in + layer.has_bias
        g = layer.d_out
        lead: tuple[int, ...] = ()

        if self._separate(layer):
            lead, g = (layer.groups,), layer.d_out // layer.groups

        dtype, device = layer.dtype, layer.device

        return LayerKron(
            torch.zeros(*lead, a, a, dtype=dtype, device=device),
            torch.zeros(*lead, g, g, dtype=dtype, device=device),
            torch.zeros((), dtype=dtype, device=device),
            form=self.form_of(layer.name),
        )

    def update(self, state: LayerKron, capture: Capture, /) -> LayerKron:
        """Add one output factor's `G`; on the batch's last factor, add its `A`."""

        c = capture
        form = self.form_of(c.layer.name)
        separate = self._separate(c.layer)
        g = state.g + kfac_g(c.d, c.weight, form, c.layer.groups if separate else 1)

        if not c.last:
            return LayerKron(state.a, g, state.total_weight, form=form)

        m, t = c.count_mask, c.positions

        if self.a_positions == "support":
            reached = m * c.support.to(m.dtype)

            # An example the output gradients never reach is still in total_weight,
            # so it keeps all its counted positions in A, as "all" has them.
            none = (reached.sum(1) == 0).unsqueeze(1)
            m = torch.where(none, m, reached)
            t = m.sum(1)

        a = state.a + kfac_a(c.x, m, c.weight, t, form, separate)

        return LayerKron(a, g, state.total_weight + c.weight.sum(), form=form)

    def merge(self, a: LayerKron, b: LayerKron, /) -> LayerKron:
        """`a + b`; the forms must agree."""

        return a + b

    def _separate(self, layer: Layer) -> bool:
        """Whether the layer gets one pair of factors per group."""

        return self.conv_groups == "separate" and layer.groups > 1


@dataclass(frozen=True)
class EKFAC:
    """EKFAC (George et al., 2018): the GGN's diagonal in KFAC's eigenbases, per layer.

    The second pass of EKFAC. It holds the eigenbases `Q_A` and `Q_G` of KFAC's factors
    from a first pass (`from_kfac`), and sums, per layer, the squares of the per-example
    gradient matrices in them:
    `scale = sum_n w_n sum_e s_ne (Q_G^T grad_ne Q_A)^2`, with
    `grad_ne = sum_t d_nte x_nt^T` per group (see `Capture`). That is the exact diagonal of
    the layer's GGN block in the basis `Q_G ⊗ Q_A`, so the trace is exact (`LayerEKFAC`).
    The scale is linear in the output Hessian, like the diagonal, so it takes negative
    signs. Under `compute(create_graph=True)` the scale is differentiable in the parameters
    and the bases stay fixed.

    The bases have a leading group axis, `[G, ...]`, for a grouped convolution with one pair of
    KFAC factors per group (`conv_groups="separate"`), and 2-D otherwise. 2-D bases on a grouped
    convolution (`conv_groups="average"`) take the full gradient matrix `[D_out, D_in (+1)]`,
    group `g`'s rows from its own inputs `x[:, :, g]`.

    `hk.ekfac` runs both passes with the same choices. With `compute`, run the second pass with the
    first's layers, `fisher`, `mc_samples` and generator (see "Your own approximation").

    Attributes:
        qa: The input basis by layer path: the eigenvectors of KFAC's `a`, as columns.
        qg: The output basis by layer path: the eigenvectors of KFAC's `g`, as columns.

    Examples:
        >>> import torch, hessiankit as hk
        >>> from torch import nn
        >>> model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)).eval()
        >>> batches = [(torch.randn(16, 4), torch.randint(0, 3, (16,)))]
        >>> kron = hk.kfac(model, batches, hk.Categorical()).kron
        >>> r = hk.estimate(model, batches, hk.Categorical(), {"ekfac": hk.EKFAC.from_kfac(kron)})
        >>> r.ekfac["2"].scale.shape
        torch.Size([3, 9])
    """

    qa: Mapping[str, Tensor]
    qg: Mapping[str, Tensor]
    requires: ClassVar[Requirements] = Requirements(signs_allowed=True)

    @classmethod
    def from_kfac(cls, kron: Mapping[str, LayerKron]) -> "EKFAC":
        """The eigenbases of KFAC's factors, by `torch.linalg.eigh` (per group when grouped).

        The factors are detached first, so the bases carry no graph, also when the factors
        come from a `create_graph=True` call.

        Args:
            kron: `LayerKron` by layer path, as in `Result.kron`.
        """

        qa = {name: torch.linalg.eigh(k.a.detach()).eigenvectors for name, k in kron.items()}
        qg = {name: torch.linalg.eigh(k.g.detach()).eigenvectors for name, k in kron.items()}

        return cls(qa, qg)

    def init(self, layer: Layer, /) -> LayerEKFAC:
        """The layer's bases in `layer.dtype` on `layer.device`, and a zero scale.

        Raises:
            ConfigurationError: The layer has no bases, or they don't fit its sizes.
        """

        qa, qg = self._bases(layer)
        shape = (*qg.shape[:-1], qa.shape[-1])
        zero = torch.zeros((), dtype=layer.dtype, device=layer.device)

        return LayerEKFAC(qa, qg, torch.zeros(shape, dtype=layer.dtype, device=layer.device), zero)

    def update(self, state: LayerEKFAC, capture: Capture, /) -> LayerEKFAC:
        """Add one output factor's squared gradients in the state's bases."""

        c = capture
        scale = state.scale + ekfac_sum(c.d, c.x, c.weight * c.sign, state.qa, state.qg)

        # The examples count once per batch, not once per output factor.
        total = state.total_weight + c.weight.sum() if c.last else state.total_weight

        return LayerEKFAC(state.qa, state.qg, scale, total)

    def merge(self, a: LayerEKFAC, b: LayerEKFAC, /) -> LayerEKFAC:
        """`a + b`; the bases must be the same."""

        return a + b

    def _bases(self, layer: Layer) -> tuple[Tensor, Tensor]:
        """The layer's `qa` and `qg`, checked against its sizes and cast to its dtype."""

        name = layer.name

        if name not in self.qa or name not in self.qg:
            raise ConfigurationError(
                f"hk.EKFAC has no bases for layer {name!r}; it has them for "
                f"{sorted(set(self.qa) & set(self.qg))}. Build it from KFAC factors of every "
                f"layer it runs on (hk.EKFAC.from_kfac(result.kron)), or pass layers= with "
                f"those layers"
            )

        qa, qg = self.qa[name], self.qg[name]
        k, groups = layer.d_in + layer.has_bias, layer.groups
        stacked = (groups, k, k), (groups, layer.d_out // groups, layer.d_out // groups)
        whole = (k, k), (layer.d_out, layer.d_out)
        shapes = (tuple(qa.shape), tuple(qg.shape))

        if shapes != whole and not (groups > 1 and shapes == stacked):
            options = f"{list(whole[0])} and {list(whole[1])}"

            if groups > 1:
                options += f", or per group {list(stacked[0])} and {list(stacked[1])}"

            raise ConfigurationError(
                f"hk.EKFAC's bases for layer {name!r} are qa {list(qa.shape)} and qg "
                f"{list(qg.shape)}; the layer needs {options}"
            )

        return (
            qa.to(device=layer.device, dtype=layer.dtype),
            qg.to(device=layer.device, dtype=layer.dtype),
        )


@dataclass(frozen=True)
class Dense:
    """The dense GGN block of each layer, as a `LayerDense`.

    `B = sum_n w_n sum_e s_ne g_ne g_ne^T`, `g_ne` the per-example gradient matrix
    `[D_out, D_in (+1)]` of output factor `e` (see `Capture`), flattened row by row. A
    grouped convolution gets the whole matrix, group `g`'s rows from its own inputs
    `x[:, :, g]`, so the entries between groups are kept. It takes negative signs. The block
    is summed in `layer.dtype`, as the diagonal is.

    A block holds `P^2` entries, `P` the layer's parameter count. `hk.dense` refuses blocks
    of more than `DENSE_MAX_ENTRIES` entries in all; this reduction, through `hk.estimate`
    or `compute`, has no such limit.

    Attributes:
        chunk_bytes: Upper bound on the bytes of per-example gradients held at once. At
            least one example is always taken.

    Examples:
        >>> import torch, hessiankit as hk
        >>> from torch import nn
        >>> model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)).eval()
        >>> x = torch.randn(16, 4)
        >>> r = hk.compute(
        ...     model, None, x, lambda f: hk.categorical(f, kind="exact"),
        ...     layers=["2"], reductions={"dense": hk.Dense()},
        ... )
        >>> r.dense["2"].matrix.shape
        torch.Size([27, 27])
    """

    chunk_bytes: int = 2**28
    requires: ClassVar[Requirements] = Requirements(signs_allowed=True)

    def __post_init__(self) -> None:
        if isinstance(self.chunk_bytes, bool) or self.chunk_bytes < 1:
            raise ConfigurationError(f"chunk_bytes must be at least 1; got {self.chunk_bytes}")

    def init(self, layer: Layer, /) -> LayerDense:
        """A zero `[P, P]` block, `P` the layer's parameter count."""

        p = layer.num_parameters
        zeros = torch.zeros(p, p, dtype=layer.dtype, device=layer.device)

        return LayerDense(zeros, torch.zeros((), dtype=layer.dtype, device=layer.device))

    def update(self, state: LayerDense, capture: Capture, /) -> LayerDense:
        """Add the outer products of one output factor's per-example gradients."""

        c = capture
        matrix = state.matrix + dense_sum(c.d, c.x, c.weight * c.sign, self.chunk_bytes)

        # The examples count once per batch, not once per output factor.
        total = state.total_weight + c.weight.sum() if c.last else state.total_weight

        return LayerDense(matrix, total)

    def merge(self, a: LayerDense, b: LayerDense, /) -> LayerDense:
        """`a + b`."""

        return a + b
