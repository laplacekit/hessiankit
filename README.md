# hessiankit

<code><b>hessiankit</b></code> computes the exact GGN diagonal and the KFAC factors of a PyTorch
model, from module hooks and plain autograd, with masks and per-example weights. It is built
for the Laplace approximation and depends on `torch` alone.

Docs: [hessiankit.laplacekit.org](https://hessiankit.laplacekit.org).

## Laplace first

When there is more than one way to do something, <code><b>hessiankit</b></code> picks the one
that serves the Laplace approximation. The Hessian is approximated once, at the MAP estimate.
Each call returns the exact sum over one batch, and the caller adds the batches up. Results
are deterministic and accumulate in float64 when asked. The helpers build the GGN and the
Fisher, which are positive semidefinite; `hk.from_dense` takes an indefinite Hessian. The
library returns raw sums and never inverts, scales or damps them, since the posterior does
that. Masks, per-example weights, sequence outputs and large outputs are supported, and the
results are differentiable when asked, for marginal-likelihood training.

## Install

```bash
pip install hessiankit
```

## Usage

```python
import torch
from torch import nn

import hessiankit as hk

model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 3))
x = torch.randn(64, 10)


def factors(f):
    return hk.categorical(f, kind="exact")  # the cross-entropy's Hessian in the logits


result = hk.compute(model, None, x, factors, layers=["0", "2"], diagonal=True, kfac="expand")

diag, kron = result.diagonal["2"], result.kron["2"]
print(diag.weight / diag.total_weight)  # diagonal of the per-example average GGN
print(kron.g.shape, kron.a.shape)  # its KFAC factors: (g / W) ⊗ (a / W)
```

`compute` takes the model, its parameters (`None` uses the module's own), the inputs, and a
function that turns the outputs into output factors: vectors whose outer products sum to the
loss Hessian in the outputs. `hk.categorical`, `hk.bernoulli` and `hk.gaussian` build them
exactly, by Monte Carlo, or from the targets (the empirical Fisher). `hk.from_dense` takes
any output Hessian. Results add with `+`, so a dataset is a loop over batches.

## Conventions

Every result is a sum over a batch, together with `total_weight`, $W = \sum_n w_n$ over the
examples that counted. The library never divides by $W$.

For a layer, $x_{n,t}$ is the input at position $t$ of example $n$ (a patch for a
convolution, with a 1 appended for the bias), $d_{n,t,e}$ the gradient at the layer output
from output factor $e$, $s_{n,e}$ the factor's sign, $m_{n,t}$ the mask, $w_n$ the weight,
and $T_n = \sum_t m_{n,t}$.

The exact diagonal, for every entry of the weight and the bias:

```math
\operatorname{diag} = \sum_n w_n \sum_e s_{n,e} \Big( \sum_t m_{n,t}\, d_{n,t,e}\, x_{n,t}^\top \Big)^2 .
```

KFAC, expand:

```math
A = \sum_n \frac{w_n}{T_n} \sum_t m_{n,t}\, x_{n,t} x_{n,t}^\top , \qquad
G = \sum_n w_n \sum_t m_{n,t} \sum_e d_{n,t,e} d_{n,t,e}^\top .
```

KFAC, reduce, with $\bar x_n$ the mean of $x_{n,t}$ over the unmasked positions:

```math
A = \sum_n w_n \bar x_n \bar x_n^\top , \qquad
G = \sum_n w_n \sum_e \Big( \sum_t m_{n,t} d_{n,t,e} \Big) \Big( \sum_t m_{n,t} d_{n,t,e} \Big)^\top .
```

The per-example average GGN block of a layer is approximated by $(G / W) \otimes (A / W)$.

Masks and weights follow two rules, and the tests check both:

- A weight $k$ gives the same sums as the example repeated $k$ times.
- A masked position contributes nothing: not to the sums, not to $T_n$, not to $W$. An
  example with no unmasked position does not count.

`output_mask` masks positions of the output (padding tokens, void pixels) and carries over to
the layers with as many positions as the output. `masks` gives a layer its own mask.

## Supported layers

- `nn.Linear`, on inputs `[N, D]` or `[N, *positions, D]`.
- `nn.Conv2d`, with any stride, dilation, groups, padding and padding mode.

Other layers need a `LayerRule`, passed as `rules={**hk.DEFAULT_RULES, MyLayer: MyRule()}`.
Layers between the requested ones (activations, norms, pooling, attention) need nothing,
since autograd carries the gradients through them.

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
  picks the tensor out.
- KFAC with negative signs (`FactorError`). KFAC needs a GGN or a Fisher.
- An `output_mask` together with a layer whose positions differ from the output's and that
  has no entry in `masks` (`FactorError`). Which of its positions to keep is the caller's
  decision.

## Differences from Curvlinops

On the cases `curvlinops` 3.0.1 supports, the KFAC factors are the same numbers, up to two
stated scales: `a` is $N$ times its input covariance, and `MSELoss` has twice the Hessian of
a unit Gaussian. Beyond those cases, <code><b>hessiankit</b></code> takes masks, per-example
weights and any class axis. It has no data loop: it takes one batch and returns its sums. It
also computes the exact GGN diagonal, at the cost of one backward pass of the batch per output
factor.
