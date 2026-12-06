<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wordmark-dark.svg">
    <img alt="hessiankit" src="docs/assets/wordmark-light.svg" width="330">
  </picture>
</p>

<code><b>hessiankit</b></code> computes the exact GGN diagonal and the KFAC factors of a PyTorch
model, from module hooks and plain autograd, with masks and per-example weights. It is built
for the Laplace approximation and depends on `torch` alone.

Docs: [hessiankit.laplacekit.org](https://hessiankit.laplacekit.org).

## Laplace first

When there is more than one way to do something, <code><b>hessiankit</b></code> picks the one
that serves the Laplace approximation. The Hessian is approximated once, at the MAP estimate.
`hk.compute` returns the exact sum over one batch, and `hk.kfac` and `hk.diagonal` add up
the batches they are given; the caller owns the data loop. Results are deterministic and
accumulate in float64 when asked. The helpers build the GGN and the Fisher, which are
positive semidefinite; `hk.from_dense` takes an indefinite Hessian. The library returns raw
sums and never inverts, scales or damps them, since the posterior does that. Masks,
per-example weights, sequence outputs and large outputs are supported, and the results are
differentiable when asked, for marginal-likelihood training.

## Install

```bash
pip install hessiankit
```

## Usage

```python
import torch
from torch import nn

import hessiankit as hk

model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 3)).eval()
batches = [(torch.randn(64, 10), torch.randint(0, 3, (64,))) for _ in range(4)]
likelihood = hk.Categorical()  # softmax cross-entropy

result = hk.kfac(model, batches, likelihood)

kron = result.kron["2"]
print(kron.g.shape, kron.a.shape, kron.total_weight)  # KFAC: (g / W) ⊗ (a / W)

print(hk.plan(model, batches[0], likelihood))  # what was chosen, and why
```

`hk.kfac` and `hk.diagonal` take the model, an iterable of `(inputs, targets)` batches (a
`DataLoader` works) and a likelihood: `hk.Categorical`, `hk.Bernoulli`, `hk.Gaussian`, or
`hk.FromHessian` for any other output Hessian. They return the sum over the batches.
`hk.plan` runs one forward pass on a batch, and one backward pass of the output's sum to find
the layers the output depends on. For KFAC on an output with one position per example it
runs one more, of a random combination of the output factors, to estimate each layer's
form. It prints the layers, the parameters left out, and every default with its reason. It
computes no Hessian.

Call `model.eval()` first. The model runs in the mode it is in, and in training mode batch
statistics couple the examples and dropout makes the result random. `hk.kfac`,
`hk.diagonal`, `hk.estimate` and `hk.compute` warn (`hk.HessiankitWarning`) once per call
when some module is in training mode, and `hk.plan` adds a note.

The defaults depend on the likelihood, the shape of the output and, for KFAC's form, the
output gradients on the first batch:

- Layers: every module with a rule (`nn.Linear`, `nn.Conv2d`) whose own parameters all
  require grad, that runs once, that the output depends on, and that shares no parameter.
  For a LoRA model these are the adapters and the head. Every trainable parameter that is
  left out appears in `result.uncovered` with the reason.
- Fisher: exact when that takes at most `hk.EXACT_MAX_PASSES` (64) backward passes on the
  first batch, one per output position and class, else Monte Carlo with `hk.MC_SAMPLES`
  samples (4 for KFAC, 32 for the diagonal). Exact and Monte Carlo target the same matrix,
  so the result doesn't change meaning at the threshold. The result records what was used:
  `result.fisher` and `result.mc_samples`, and `result.form` for KFAC (`"per layer"` when
  the layers' forms differ).
- KFAC form: expand on every layer when the output has several positions per example
  (tokens, pixels). With one position, the form is picked per layer by the coherence `r` of
  the layer's output gradients on the first batch, the trace of reduce's `G` over expand's.
  `r` is `T` when all `T` positions push the output the same way, 1 when one position reaches
  it, and 0 when they cancel. Reduce when `r > hk.REDUCE_COHERENCE` (2), as for a convolution
  before a global average pool or a head averaged over tokens, where expand would make `G`
  up to `T` times too small. Expand otherwise: a last-token head, a reward model's pair
  `r(a) - r(b)`, and attention keys, whose gradients sum to zero over the positions. Each
  `LayerKron` records its `form` and `coherence`. `form="expand"` or `form="reduce"`
  applies one form to every layer, and a given reduce warns for a layer whose gradients
  cancel.
- KFAC's `A` counts, per example, only the positions where the layer's output gradient is
  nonzero. A head that runs on every token of which only the last is kept gets the last
  token's `A`.
- Masks: `position_mask=` (an attention mask, say) deletes the padded positions of every
  layer with that many positions. Void labels (`ignore_index`) zero the output factors at
  their positions and leave those positions out of KFAC's `A` of every layer with as many
  positions as the output. Output gradients at hidden layers stay, since a position
  without a loss can still feed the kept outputs (attention, a 3x3 convolution): the
  diagonal is exact for the loss over the kept positions. A layer with other positions (a
  downsampled convolution under void pixels) counts all its positions of every example
  with an unmasked output in `A`. `hk.plan` shows the mask of each layer;
  `hk.compute(masks=...)` takes a finer one.
- Sums accumulate in float64, and the Monte Carlo generator is seeded, so the results are
  reproducible.

Every default can be overridden: `layers=`, `fisher=`, `mc_samples=`, `form=`. A model that
doesn't return its output as a tensor takes `forward=`, e.g. `lambda m, x: m(**x).logits` for
a Hugging Face model.

### By hand

`hk.compute` is the layer underneath. It takes one batch, the layers, and a function that
turns the outputs into output factors, and leaves every choice to the caller:

```python
x = torch.randn(64, 10)


def factors(f):
    return hk.categorical(f, kind="exact")  # the cross-entropy's Hessian in the logits


result = hk.compute(model, None, x, factors, layers=["0", "2"], diagonal=True, kfac="expand")

diag = result.diagonal["2"]
print(diag.weight / diag.total_weight)  # diagonal of the per-example average GGN
```

`compute` takes the model, its parameters (`None` uses the module's own), the inputs, and a
function that turns the outputs into output factors: vectors whose outer products sum to the
loss Hessian in the outputs. `hk.categorical`, `hk.bernoulli` and `hk.gaussian` build them
exactly, by Monte Carlo, or from the targets (the empirical Fisher). `hk.from_dense` takes
any output Hessian. Results add with `+`, so a dataset is a loop over batches.

## Conventions

Every result is a sum over a batch, together with `total_weight`, `W = Σ_n w_n` over the
examples that counted. The library never divides by `W`.

For a layer, `x_nt` is the input at position `t` of example `n` (a patch for a
convolution, with a 1 appended for the bias), `d_nte` the gradient at the layer output from
output factor `e`, `s_ne` the factor's sign, `m_nt` the mask, `w_n` the weight, and
`T_n = Σ_t m_nt`.

The exact diagonal, for every entry of the weight and the bias, squared entry by entry:

```text
diag = Σ_n w_n Σ_e s_ne (Σ_t m_nt d_nte x_ntᵀ)²
```

KFAC, expand:

```text
A = Σ_n (w_n / T_n) Σ_t m_nt x_nt x_ntᵀ
G = Σ_n w_n Σ_t m_nt Σ_e d_nte d_nteᵀ
```

KFAC, reduce, with `x̄_n` the mean of `x_nt` over the unmasked positions:

```text
A = Σ_n w_n x̄_n x̄_nᵀ
G = Σ_n w_n Σ_e (Σ_t m_nt d_nte) (Σ_t m_nt d_nte)ᵀ
```

With one output position per example, the front door picks the form per layer by the
coherence on the first batch,

```text
r = Σ_n w_n Σ_e ‖Σ_t m_nt d_nte‖² / Σ_n w_n Σ_e Σ_t m_nt ‖d_nte‖²
```

reduce when `r > 2`, else expand. With several output positions it takes expand. In its
`A` and `T_n`, `m_nt` is also 0 where `d_nte = 0` for every `e`
(`compute(a_positions="support")`; `compute`'s default counts every unmasked position).

The per-example average GGN block of a layer is approximated by `(G / W) ⊗ (A / W)`.

Masks and weights follow two rules, and the tests check both:

- A weight `k` gives the same sums as the example repeated `k` times.
- A masked position contributes nothing: not to the sums, not to `T_n`, not to `W`. An
  example with no unmasked position does not count.

`masks` gives a layer its own mask, which deletes positions, as padding should be.
`output_mask` masks positions of the output (void labels): it zeroes their output factors,
and leaves them out of `A`, `T_n` and `W` of the layers with as many positions as the
output. It keeps their output gradients (`m_nt = 1` in the diagonal and `G`), since a
position without a loss can still feed the kept outputs. The diagonal is then exact for the
loss over the kept positions.

## Supported layers

- `nn.Linear`, on inputs `[N, D]` or `[N, *positions, D]`.
- `nn.Conv2d`, with any stride, dilation, groups, padding and padding mode.

Other layers need a `LayerRule`, passed as `rules={**hk.DEFAULT_RULES, MyLayer: MyRule()}`.
Layers between the requested ones (activations, norms, pooling, attention) need nothing,
since autograd carries the gradients through them.

## Extending

Three seams take new code, each a protocol passed as an argument; there is no registry and
no plugin entry point. A `LayerRule` covers a new layer type (`rules=`), a `Likelihood` a new
loss, and a `Reduction` a new approximation. A reduction has `requires` (an
`hk.Requirements`), `init(layer)`, the zero of a layer, `update(state, capture)`, which adds
one layer's inputs and output gradients for one output factor (an `hk.Capture`), and
`merge(a, b)`, which adds the sums of two batches. `hk.Diagonal` and `hk.KFAC` are written
the same way.

`hk.compute(..., reductions={"name": r})` runs a reduction on one batch, next to the
built-in ones, and `hk.estimate(model, batches, likelihood, {"name": r})` runs it with the
front door's defaults; its states land in `result.extra["name"]`.
`hessiankit.testing.check_reduction` checks that a reduction is a monoid (an identity, and
the same state however a batch is split and merged), that a weight 2 counts as the example
twice, that it takes negative signs when it says so, and that float32 agrees with float64.
It compares the reduction with the dense GGN block of each layer from `torch.func`
(`hessiankit.testing.dense_ggn`). The docs page "Your own approximation" writes
one, the exact GGN block, and sketches EKFAC's second pass.

## What is refused

Anything outside the math raises, naming the layer and the reason. Most checks run before any
backward pass. Two need gradients and run during the first: the reuse check, on the first
output factor that reaches a layer, and the check that the output reaches every requested
layer.

- A layer without a rule, or an input its rule can't handle (`UnsupportedLayerError`).
- A layer that runs more than once in the forward pass, or shares a parameter with another
  requested layer (`CaptureError`). Its hooks can't tell the calls apart.
- A parameter that is also used outside its layer's call (`FunctionalReuseError`). The
  layer-wise formulas would miss that use.
- A model output that is not one tensor with the batch on dim 0 (`CaptureError`). `call=`
  picks the tensor out (`forward=` in the front door).
- KFAC with negative signs (`FactorError`). KFAC needs a GGN or a Fisher. So does any
  reduction whose `requires.signs_allowed` is `False`; the error names it.
- An `output_mask` together with a layer whose positions differ from the output's and that
  has no entry in `masks` (`FactorError`). Which of its positions to keep is the caller's
  decision.
- From the front door, a Fisher the likelihood can't give (`hk.FromHessian` with `"mc"`) or
  `fisher="empirical"` on a batch without targets (`FactorError`). The message says what to
  pass instead.
- Targets out of range, for every Fisher, also the exact one, which doesn't use them: a
  class label outside `[0, C)` for `hk.Categorical`, a label outside `[0, 1]` for
  `hk.Bernoulli` (`FactorError`). Without the check, a void label such as 255 or -100
  passed without `ignore_index=` would count as a real position.
- Results computed with different choices, added with `+`: an exact and a Monte Carlo
  result, say, different KFAC forms, or a `compute` result, which records no Fisher, and
  a front-door one (`FactorError`).
- An option where it has no effect: `compute(a_positions=...)` or `conv_groups=` without
  `kfac=` (`ConfigurationError`). A KFAC in `reductions=` takes them as `hk.KFAC(...)`.

Every error is an `hk.HessiankitError`. A wrong option value is an `hk.ConfigurationError`,
a wrong type an `hk.ArgumentTypeError`; these are also `ValueError` and `TypeError`, so
`except ValueError` keeps working. A model in training mode runs, with a
`hk.HessiankitWarning`. `hk.__version__` gives the installed version.

## Differences from Curvlinops

On the cases `curvlinops` 3.0.1 supports, the KFAC factors are the same numbers, up to two
stated scales: `a` is `N` times its input covariance, and `MSELoss` has twice the Hessian of
a unit Gaussian. Beyond those cases, <code><b>hessiankit</b></code> takes masks, per-example
weights and any class axis. It has no data loader or training loop: `compute` takes one
batch, and the front door sums over the batches it is given. It also computes the exact GGN
diagonal, at the cost of one backward pass of the batch per output factor.
