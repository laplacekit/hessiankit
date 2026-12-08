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

model = nn.Sequential(
  nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 3)
).eval()

batches = ... # iterable or DataLoader

likelihood = hk.Categorical()  # softmax cross-entropy
per_layer_hessian = hk.kfac(model, batches, likelihood)  # or hk.diagonal, hk.ekfac, hk.dense
```

See the [Quickstart](https://hessiankit.laplacekit.org/quickstart/basics.html).

## What is supported

| Hessian type                                                                           | Diagonal | KFAC | EKFAC | Dense block | Low-rank |
| -------------------------------------------------------------------------------------- | -------- | ---- | ----- | ----------- | -------- |
| GGN, `fisher="exact"`                                                                  | ✅       | ✅   | ✅    | ✅          | ✅       |
| Monte Carlo Fisher, `fisher="mc"`                                                      | ✅       | ✅   | ✅    | ✅          | ✅       |
| Empirical Fisher, `fisher="empirical"`                                                 | ✅       | ✅   | ✅    | ✅          | ✅       |
| GGN of any loss, `hk.FromLoss`, `hk.FromHessian`                                       | ✅       | ✅   | ✅    | ✅          | ✅       |
| Signed GGN, for a loss that isn't convex (its output Hessian has negative eigenvalues) | ✅       | ➖   | ➖    | ✅          | ✅       |

See the [Quickstart](https://hessiankit.laplacekit.org/quickstart/basics.html).

- **Likelihoods:** `hk.Categorical`, `hk.Bernoulli` and `hk.Gaussian`. For any other loss, `hk.FromLoss` takes the loss of one example (a torch loss with `reduction="sum"` works), and `hk.FromHessian` takes its Hessian.
- **Layers:** the weights and biases of `nn.Linear`, `nn.Conv1d` and `nn.Conv2d`, and of `nn.LayerNorm`, `nn.RMSNorm`, `nn.GroupNorm` and `nn.BatchNorm1d`, `2d` and `3d` (in eval mode).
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
