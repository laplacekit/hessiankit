<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://hessiankit.laplacekit.org/assets/wordmark-dark.svg">
    <img alt="hessiankit" src="https://hessiankit.laplacekit.org/assets/wordmark-light.svg" width="330">
  </picture>
</p>

<p align="center">
The exact GGN diagonal, KFAC, EKFAC, dense blocks and low-rank approximations of PyTorch models, for the Laplace approximation.
Its only dependency is PyTorch.
</p>

<p align="center">
  <a href="https://hessiankit.laplacekit.org"><img alt="Docs" src="https://img.shields.io/badge/docs-hessiankit.laplacekit.org-0F766E?style=for-the-badge"></a>
  <a href="https://hessiankit.laplacekit.org/quickstart/basics.html"><img alt="Quickstart" src="https://img.shields.io/badge/quickstart-0F766E?style=for-the-badge"></a>
  <a href="https://hessiankit.laplacekit.org/use_cases/classifier.html"><img alt="Use cases" src="https://img.shields.io/badge/use%20cases-0F766E?style=for-the-badge"></a>
  <a href="https://hessiankit.laplacekit.org/reference/index.html"><img alt="Reference" src="https://img.shields.io/badge/reference-0F766E?style=for-the-badge"></a>
  <br>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776ab?style=for-the-badge&logo=python&logoColor=white">
  <img alt="PyTorch 2.15+" src="https://img.shields.io/badge/pytorch-2.15%2B-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white">
  <a href="https://github.com/laplacekit/hessiankit/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-555555?style=for-the-badge"></a>
</p>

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

print(hk.plan(model, batches[0], likelihood))  # what it will do, and why

result = hk.kfac(model, batches, likelihood)  # or hk.diagonal, hk.ekfac, hk.dense

kron = result.kron["2"]
print(kron.g.shape, kron.a.shape, kron.total_weight)  # KFAC: (g / W) ⊗ (a / W)
```

`batches` is any iterable of `(inputs, targets)`, a `DataLoader` say.
The result is the sum over all batches, with the total weight `W` of the examples that went in.
`result.uncovered` lists every trainable parameter that was left out, and why.
`hk.plan` shows the layers, the Fisher and the KFAC form the call picks; each can be overridden.

Call `model.eval()` first: in training mode, batch norm couples the examples and dropout makes the result random.

<code><b>hessiankit</b></code> gives the Hessian approximation, not the posterior or the predictions: those are [<code><b>laplacekit</b></code>](https://laplacekit.org)'s job.

## What is supported

The rows are Hessian types, the matrix being approximated, and the columns are factorizations, the structure kept of each layer's block.

| Hessian type | Diagonal | KFAC | EKFAC | Dense block | Low-rank |
|---|---|---|---|---|---|
| GGN, `fisher="exact"` | ✅ | ✅ | ✅ | ✅ | ✅ |
| Monte Carlo Fisher, `fisher="mc"` | ✅ | ✅ | ✅ | ✅ | ✅ |
| Empirical Fisher, `fisher="empirical"` | ✅ | ✅ | ✅ | ✅ | ✅ |
| GGN of any loss, `hk.FromLoss`, `hk.FromHessian` | ✅ | ✅ | ✅ | ✅ | ✅ |
| Signed GGN, for a loss that isn't convex (its output Hessian has negative eigenvalues) | ✅ | ❌ | ❌ | ✅ | ✅ |
| Full Hessian, with the network's second derivatives (`torch.func.hessian` on small models) | ❌ | ❌ | ❌ | ❌ | ❌ |

The columns are the calls `hk.diagonal`, `hk.kfac`, `hk.ekfac`, `hk.dense` and `hk.low_rank`.
Each of the first four takes `model, batches, likelihood` and the row's `fisher=` (`"exact"` where the row names none); `hk.low_rank(result, k)` takes the `ekfac` or `dense` blocks of a result.
`hk.FromHessian` gives only the GGN, and `hk.FromLoss` the GGN and the empirical Fisher.
KFAC refuses a signed GGN with a `FactorError`, since it needs a positive semidefinite matrix, and so does `hk.ekfac`, whose first pass is KFAC; `hk.low_rank` then takes the `dense` blocks.
The full Hessian isn't computed at all: it needs the network's second derivatives, which <code><b>hessiankit</b></code> never takes.
Every factorization is per layer: the blocks between layers are not computed, and `hessiankit.testing.dense_ggn` gives each layer's block from `torch.func` as a reference on small models.
KFAC comes in its expand and reduce forms. See the [Quickstart](https://hessiankit.laplacekit.org/quickstart/basics.html).

- **Likelihoods:** `hk.Categorical`, `hk.Bernoulli` and `hk.Gaussian`. For any other loss, `hk.FromLoss` takes the loss of one example (a torch loss with `reduction="sum"` works), and `hk.FromHessian` takes its Hessian.
- **Layers:** the weights and biases of `nn.Linear`, `nn.Conv1d` and `nn.Conv2d` (any stride, dilation, groups and padding), and of `nn.LayerNorm`, `nn.RMSNorm`, `nn.GroupNorm` and `nn.BatchNorm1d`, `2d` and `3d` (in eval mode). Autograd carries the gradients through any module between them; the parameters of other modules, such as `nn.Embedding`, go to `result.uncovered`.
- **Models:** classifiers, Hugging Face models with LoRA, LLMs, segmentation, diffusion and reward models. See the [Use cases](https://hessiankit.laplacekit.org/use_cases/classifier.html).
- **Masks and weights:** position masks for padding, void labels (labels the loss ignores, set by `ignore_index`, such as `-100` tokens), and per-example weights.

The [Conventions](https://hessiankit.laplacekit.org/conventions.html) page has the formulas and maps them to Curvlinops and BackPACK.
[What isn't covered or is refused](https://hessiankit.laplacekit.org/conventions.html#what-isnt-covered-or-is-refused) lists the limits, and [Why](https://hessiankit.laplacekit.org/why.html) explains the design.

## Extending

A new layer type is a `LayerRule`, a new loss a `Likelihood`, and a new approximation a `Reduction`.
Each is a small protocol passed as an argument.
See [Your own layers](https://hessiankit.laplacekit.org/quickstart/layers.html) and [Your own approximation](https://hessiankit.laplacekit.org/quickstart/extending.html).

## License

MIT.
