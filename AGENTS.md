# AGENTS.md

**hessiankit**: Hessian approximations for PyTorch models. It computes the exact
GGN diagonal, the KFAC factors (expand and reduce), EKFAC, the dense GGN block
of each layer and low-rank approximations of the last two, with masks and
per-example weights, from module hooks and plain autograd. It depends on
`torch` alone.

**Laplace first.** When there is more than one way to do something, pick the
one that serves the Laplace approximation over the one that serves optimization
or geometry research. In practice: the approximation once, at the MAP, summed
exactly over the whole dataset; deterministic, in float64 when asked; GGN and
Fisher by default, so the result is positive semidefinite; the raw statistic,
an unscaled sum left to the caller; masks, per-example weights, sequence
outputs and many outputs; differentiable when asked. The user is anyone
fitting a Laplace approximation in PyTorch, laplacekit among them, and the
library never imports laplacekit.

## Using hessiankit

One call per approximation, over an iterable of `(inputs, targets)` batches:

```python
import hessiankit as hk

model.eval()  # batch statistics and dropout would make the result wrong
likelihood = hk.Categorical()  # or Bernoulli, Gaussian, FromLoss, FromHessian
print(hk.plan(model, next(iter(batches)), likelihood))  # first: what it will do
result = hk.kfac(model, batches, likelihood)  # or hk.diagonal, hk.ekfac, hk.dense
kron = result.kron["head"]  # kron.a, kron.g, kron.total_weight
```

- **Call `model.eval()` first.** The model runs in the mode it is in; in
  training mode batch statistics couple the examples and dropout is random.
  `hk.kfac`, `hk.diagonal`, `hk.estimate` and `hk.compute` warn
  (`hk.HessiankitWarning`) when some module is in training mode, and `hk.plan`
  adds a note.
- **Print `hk.plan` first.** It runs one forward pass, and one backward pass
  to find the layers the output depends on (for KFAC on a
  one-position output, one more to estimate each layer's form), and lists
  the layers, every trainable parameter left out (`uncovered`, with the
  reason), the Fisher, and each layer's KFAC form and mask. It computes no
  Hessian.
- **Pick the likelihood from the loss.** Cross-entropy: `hk.Categorical`, with
  `class_dim=1` for `[N, C, H, W]` logits and `ignore_index` for void labels
  (`-100` tokens, `255` pixels). Binary: `hk.Bernoulli`. Squared error:
  `hk.Gaussian(sigma, event_dim)`. Anything else: `hk.FromLoss`, or
  `hk.FromHessian`. `hk.FromLoss(loss)` takes the loss of one example (a
  torch loss module with `reduction="sum"`), gets the Hessian from
  `torch.func` and gives `fisher="exact"` and `"empirical"`. For a loss that
  isn't convex, `fisher="exact"` gives signed factors, which KFAC refuses;
  `fisher="empirical"` gives no signed factors, and KFAC takes it.
- **Hugging Face models** take `forward=lambda m, x: m(**x).logits` (the
  call must return one tensor, batch first), and padded batches take
  `position_mask=lambda x: x["attention_mask"]`, which removes the padded
  positions from every factor. For a causal LM, shift the labels (label `t` is token `t + 1`;
  Hugging Face collators give them unshifted), not the logits, so the output
  keeps one position per token and the `-100` labels leave the prompt out of
  each layer's `A`. Void labels never zero a
  hidden layer's output gradients, because a prompt token still feeds the
  answer through attention; `G` and the diagonal keep its terms.
- **KFAC form.** With several output positions per example (tokens,
  pixels), `form="auto"` (the default) takes expand on every layer. With
  one, it computes both forms on the first batch and measures each layer's
  coherence `r`, the trace of reduce's `G` over expand's: `T` when the output
  gradients agree at all `T` positions of a layer, 1 when only one position
  has them, near 0 when they cancel. Reduce is kept where `r` is above
  `hk.REDUCE_COHERENCE` (4), as for positions pooled into the output, where
  expand's `G` is up to `T` times too small. Elsewhere expand is kept: a
  last-token head, a reward pair `r(a) - r(b)`, and attention keys, whose
  gradients sum to zero over the positions. `result.kron[name]` records
  `form` and `coherence`. Between `r` = 2 and 8 the better form is unclear;
  `hk.plan` marks those layers with `*` and prints the `form={path: form}`
  mapping that flips only them. `A` sums only over the positions where the
  layer's output gradient is nonzero, so a last-token head gets its last
  token's `A`.
- **Stacked copies:** a layer that sees each example `k` times on dim 0, as
  `torch.cat` of `k` blocks of the batch (a siamese encoder on
  `torch.cat([a, b])`), takes `stacked={path: k}`. Its copies become
  positions (`k T` per example, copy-major); weights stay per example.
  Without it, `k N` rows raise a `CaptureError` that names the option.
- **Overrides:** `layers=`, `fisher=` (`"exact"`, `"mc"`, `"empirical"`),
  `mc_samples=`, `form=` (`"expand"` or `"reduce"` for every layer, or a
  mapping by layer path whose unlisted layers keep `"auto"`'s choice; a given
  reduce warns, `hk.HessiankitWarning`, for a layer whose gradients cancel;
  `hk.compute` warns the same way for a KFAC in the reduce form, on its batch).
  For a finer mask per layer, call `hk.compute` (one batch, every choice
  passed in) with `masks=`.
- **Exact or Monte Carlo:** exact factors take one backward pass per output
  position and class (or entry of an event), and the default switches to
  Monte Carlo above `hk.EXACT_MAX_PASSES` (64) passes on the first batch.
  Both target the same matrix. Exact factors grouped `"full"` keep each
  position's square root and are built one at a time
  (`OutputFactors.vector(e)`); `.vectors` builds all `P K` at once.
  `hk.compute` with factors grouped `"columns"` gives Curvlinops' exact KFAC,
  which differs when positions interact (attention).
- **Norms:** the weight and bias of `nn.LayerNorm`, `nn.RMSNorm`,
  `nn.GroupNorm` and `nn.BatchNorm1d/2d/3d` have rules, one group per
  channel: KFAC's `a` is `[C, 2, 2]` with a bias and `[C, 1, 1]` without
  (`nn.RMSNorm`, `nn.LayerNorm(bias=False)`), and `g` is `[C, 1, 1]`. A BatchNorm in
  training mode or without running statistics is refused by its rule. A norm
  without affine parameters has nothing to compute and is not a layer.
- **Embeddings:** `nn.Embedding` has a rule, `hk.EmbeddingRule`, that hands
  over token ids `[N, T]` (`one_hot = True`; `-1` at `padding_idx`) instead
  of one-hot inputs. Only reductions with `Requirements(one_hot=True)` take
  it, among the built-ins `hk.Diagonal`: its diagonal `[V, E]` sums over the
  batch's (example, token) pairs, `O(N T E)` at any `V`. `hk.kfac`,
  `hk.ekfac`, `hk.dense` and `hk.estimate` with another reduction list it in
  `uncovered` ("takes token ids"); named in `layers=`, `ConfigurationError`.
  The rule refuses `max_norm`, `scale_grad_by_freq` and 1-D ids
  `0, ..., T - 1` (nanoGPT's `wpe(torch.arange(T))`, shared by the batch).
- **Uncovered:** layers without a rule (anything but `nn.Linear`,
  `nn.Conv1d`, `nn.Conv2d`, `nn.Embedding`, the norms above and their
  subclasses: `nn.MultiheadAttention`, GPT-2's `Conv1D`, a model's own
  norm class such as Llama's `LlamaRMSNorm`), subclasses whose output isn't
  their parent's (a norm with a fused activation), frozen layers, tied weights,
  layers that run more than once, layers the output doesn't depend on (an
  auxiliary head), and layers whose input (as their rule gives it) doesn't
  have exactly `N` rows (`k N` under `stacked=`): a position embedding on
  `[1, T]`, or `k N` rows without `stacked=`, which the reason names. Trainable ones are reported, never dropped
  silently. A `LayerRule` passed through `rules=` covers a new layer type;
  GPT-2's `Conv1D` takes `hk.LinearRule(transposed=True)` (a weight stored
  `[in, out]`; `Layer.transposed`, the diagonal in the weight's shape, the
  rest in `[D_out, D_in]` order) and a norm class such as `LlamaRMSNorm`
  takes `hk.RMSNormRule(eps=...)`.
- **Low precision:** bfloat16 and float16 models, and float32 models under
  `torch.autocast`, run through `hk.kfac`, `hk.diagonal` and the other
  one-call functions. The passes run in the
  model's dtype; the output factors, `from_dense`'s `eigh`, `plan`'s
  coherence and `testing.dense_ggn` work in at least float32; the products
  and sums run in `dtype=` (`hk.compute` without it: the output's dtype,
  at least float32). The gradient check (`check_reuse`) compares autograd's gradient of a layer's
  parameters with the one rebuilt from the recorded inputs and output
  gradients, and refuses the layer when they differ; its tolerance comes from
  the dtype the layer ran in (`_reuse_tolerance` in `_capture.py`): `1e-8` for float64,
  else `max(1e-3, 2 * eps)`, so 0.0156 for bfloat16. `nn.LayerNorm` and
  `nn.Embedding` in bfloat16 or float16 aren't checked
  (`_skips_reuse_check`): torch's backward sums their gradients in that
  dtype and can be off by more than half (LayerNorm at 65,536 rows; an
  embedding row repeated 1,000 times with gradients of one sign, 31%). A
  plain `nn.LayerNorm` or `nn.Embedding` is covered anyway; a subclass is
  left out under `layers=None` and warns when named.
  `tests/test_low_precision.py` checks the one-call functions against
  float64 with the same rounded weights.
- **Results are sums.** Divide by `total_weight` for the per-example
  average (per group for a grouped convolution). The docs page
  "Approximation error" compares every factorization and Hessian type with
  the exact GGN of a small model. For the GGN diagonal of a conv net, use
  `hk.diagonal`, not KFAC's diagonal.
- **EKFAC:** `hk.ekfac` runs `hk.kfac`, then `hk.estimate` with
  `hk.EKFAC.from_kfac(result.kron)`: KFAC's eigenbases `qa`, `qg` and `scale`,
  the GGN's diagonal in them (`result.ekfac[name]`, a `LayerEKFAC`). Both
  passes take the same layers, Fisher, `mc_samples` (`MC_SAMPLES["ekfac"]`,
  32) and draws (a given generator's state is restored before the second
  pass), so `batches` must be a list or a `DataLoader`; an iterator raises.
  No `create_graph`. The block is `(Q_G ⊗ Q_A) diag(scale) (Q_G ⊗ Q_A)^T`.
- **Dense blocks:** `hk.dense` takes `hk.kfac`'s keywords minus `form` and
  gives `result.dense[name]`, a `LayerDense` whose `matrix` `[P, P]` is in the
  gradient-matrix order. It takes signed factors. Before any data it raises
  `ConfigurationError` above `hk.DENSE_MAX_ENTRIES` entries in all; pass
  `layers=`, or `hk.estimate` with `hk.Dense` to go past it.
- **Low rank:** `hk.low_rank(result.ekfac, k)` or `hk.low_rank(result.dense, k)`
  keeps the top `k` eigenpairs over all the given layers (`LayerLowRank`:
  `vectors`, `values`, `total_weight`), ranked by `|value|`, with no pass of
  its own.
- The docs' Quickstart has a page per Hessian type (GGN, Monte Carlo Fisher,
  empirical Fisher, any loss) and per Hessian factorization (diagonal, KFAC,
  EKFAC, dense blocks, low-rank); Home and the README hold the type by
  factorization table.
- The docs' "Use cases" pages (classifier, encoder with LoRA, LLM,
  segmentation, diffusion, reward model) show each case end to end.

## Extending hessiankit

There are three extension points, each a public protocol passed as an argument.
There is no registry and no entry point.

- **`LayerRule`** (`rules={**hk.DEFAULT_RULES, MyLayer: MyRule()}`): a layer
  type, and its subclasses unless `rules` lists them too (the first class in
  the MRO wins). `check` refuses inputs it can't handle, `inputs` gives
  `[N, T, G, D_in]`, `grads` gives `[N, T, D_out]`. A rule for a layer on
  one-hot inputs may set `one_hot = True` and give token ids `[N, T]`
  from `inputs` (see Embeddings). `compute` checks a rule
  against autograd's gradient on the first factor (`check_reuse`). Test it
  against the dense GGN diagonal from `torch.func` (docs page "Your own
  layers").
- **`Likelihood`**: a loss. `event_axes`, `output_mask` (void labels),
  `factors` (output factors, honouring `fisher`, `mc_samples`, `generator`,
  `grouping`) and `fishers`. `hk.FromHessian` covers any loss with a dense
  per-example output Hessian, `hk.FromLoss` any loss `torch.func` can
  differentiate. Test its factors' `dense()` against
  `torch.func.hessian` of the loss.
- **`Reduction`** (`compute(reductions={name: r})`, `hk.estimate(model,
  batches, likelihood, {name: r})`): an approximation. `requires`
  (`hk.Requirements`: `signs_allowed`, `grouping`, `one_hot` for layers on
  token ids, whose `Capture.x` is then the ids), `init(layer)` (the zero
  for an `hk.Layer`), `update(state, capture)` (one `hk.Capture`: one layer,
  one output factor, one batch) and `merge(a, b)`. States are per-batch sums
  that form a monoid; `Result.__add__` merges them. `"diagonal"`, `"kron"`,
  `"ekfac"` and `"dense"` are kept for `hk.Diagonal`, `hk.KFAC`, `hk.EKFAC`
  and `hk.Dense`; other names land in `Result.extra`. A multi-pass method
  takes the previous result as a field, and the caller loops. Test it with
  `hessiankit.testing.check_reduction(r, model, batch, likelihood,
  reference=...)`: identity, monoid over two halves, associativity over three
  parts, a weight `k` equal to `k` copies, float32 against float64, the same
  laws again with signed factors when `requires.signs_allowed`, and, with
  `reference(block, layer)`, a function of the dense GGN block of each layer
  (`hessiankit.testing.dense_ggn`; `hessiankit.testing.matrix_order` reorders
  it into the gradient matrices' order). `position_mask=` runs every check
  with some positions removed. The laws check only how states compose: pass a
  reference. States are values (no in-place updates); `init` runs on the
  `meta` device in `hk.plan` and `hk.estimate`; fields from an earlier pass
  are cast to `layer.dtype` and `layer.device`. The built-ins are written
  against the same protocol, so new behaviour of the diagonal or KFAC goes into
  their reduction, not into the engine.

## Where things are

- The design, the plan and the execution ledger live outside this repo, in the
  author's private planning directory. Read the design and the current plan
  before changing behaviour. Never put design notes, plans or local paths in
  the repo.
- `src/hessiankit/`: `errors.py` (exception and warning types), `factors.py`
  (output factors), `rules.py` (layer rules and `DEFAULT_RULES`), `results.py`
  (result types), `likelihoods.py` (likelihood objects), `reductions.py` (the
  `Reduction` protocol, `Capture`, `Layer`, `Requirements`, and the built-in
  `Diagonal`, `KFAC`, `EKFAC` and `Dense`), `compute.py` (`compute`, one
  batch with every choice passed in, and the engine that feeds the
  reductions), `defaults.py` (the defaults and `Plan`), `front.py` (the
  one-call functions `kfac`, `ekfac`, `diagonal`, `dense` and `estimate`,
  over all batches with defaults, and `plan`), `lowrank.py` (`low_rank`, the
  top eigenpairs of EKFAC or dense blocks across layers), `testing.py`
  (`check_reduction`, `dense_ggn`, `matrix_order`). Modules with a leading
  `_` hold internals: `_capture.py` (forward with hooks, backward per
  factor), `_reduce.py` (the diagonal's, KFAC's, EKFAC's and the dense
  blocks' math, masks and weights), `_layers.py` (the default layers of
  the one-call functions), `_form.py` (KFAC's form under `form="auto"`).
  `__init__.py` holds the docstring, the re-exports and `__all__`.
- `tests/`: one file per topic. `tests/reference.py` builds dense references
  with `torch.func`, independent of the package. `tests/use_cases.py` holds
  small pure-torch versions of the use-case models (classifiers, LoRA, encoder, LM,
  segmentation, diffusion, reward model). Curvlinops is a test-only
  reference.
- `bench/`: benchmarks, not in CI. `bench/diag_mnist.py --data <MNIST root>`
  times the diagonal and KFAC on laplacekit #17's MLP.
- `docs/`: Quarto site. `docs/quickstart/*.py` and `docs/use_cases/*.py` are
  percent-format scripts that execute when the docs render; the use-case
  pages build tiny random Hugging Face models (`transformers`, `peft`, in the
  docs group). Commit `docs/_freeze/` with every docs change. A new page goes
  into `project: render` and its sidebar in `docs/_quarto.yml`; a new module
  gets its own section under `quartodoc`. `tests/test_docs.py` checks the
  sidebar links and front matter.

## Commands

Always go through `uv` (never a global Python). The machine is CPU only.

```bash
make sync        # uv sync --group docs
make check       # ruff check + format check, ty, pytest (the CI gate)
make test TESTS=tests/test_package.py ARGS="-k public"
make fix         # ruff fixes, then format
make typecheck   # ty
make docs        # quartodoc reference + Quarto render into docs/_site; frozen
                 # pages (docs/_freeze/) re-execute only when their source changed
make docs-full   # clear docs/_freeze/ and re-execute every page
make docs-serve  # live preview at localhost:4200 (PORT=... to change)
make docs-pages  # Cloudflare's build: frozen outputs only, no torch, own .venv-docs
```

## Rules

- **torch only.** The one runtime dependency is `torch`. Use public torch API
  only: `register_forward_hook`, `Tensor.register_hook`,
  `torch.autograd.grad`, `torch.func.functional_call`, `torch.nn.functional`.
  No import of a private name (`torch._*`, `torch.utils._*`) in `src/`; a
  guard test enforces it.
- **Words.** Say Hessian, GGN, Fisher, output factors. A guard test in
  `tests/test_package.py` rejects the umbrella term for them in `src/`.
- **No global state.** No registries keyed by names; rules are passed as a
  mapping. No string dispatch beyond typed `Literal` options.
- **Never mutate the model.** Remove hooks in `finally`, also on errors.
- **Per-batch sums.** Results are per-batch sums plus `total_weight`. The
  library never divides by it.
- **Masks and weights.** A weight `k` equals the example repeated `k` times. A
  masked position contributes nothing to any factor, to `T_n`, or to
  `total_weight`; an example with no unmasked position gets weight 0. Masks
  derived from the output mask (void labels) leave positions out of the count
  (KFAC's `A`, `T_n` and the example count), never the output gradients `d`: a position without a
  loss can still feed the kept outputs. Explicit `masks` and `position_mask`
  remove positions from everything, `d` included.
- **Errors name what is wrong.** Raise a `HessiankitError` subclass that says
  which layer, shape or option failed, and what to pass instead. A wrong option
  value is a `ConfigurationError` (also a `ValueError`), a wrong type an
  `ArgumentTypeError` (also a `TypeError`); never a bare `ValueError` or
  `TypeError` (a test checks).
- **No silent pitfalls.** An option that has no effect where it is given
  raises; a value the math can't use (an out-of-range target) raises even when
  the computation wouldn't read it. A result that is computed as asked but is
  likely not what was meant (a model in training mode, a reduce form that
  cancels) warns with `HessiankitWarning`. `hk.kfac`, `hk.diagonal` and the other
  one-call functions record their choices on the `Result` (`fisher`,
  `mc_samples`, `form`).
- **Typing.** `ty` must be clean on `src`. Public names are typed; prefer
  fixing types over suppressions, and justify any `# ty: ignore[...]`.
- **Tests first.** Every change comes with tests that fail before it. Compare
  against independent references (dense matrices from `torch.func`,
  Curvlinops), not against the package's own helpers.
- **Test machine.** torch tests on macOS can segfault at random; rerun once.
  Run the full `make check` on a Linux machine before committing.

## Style

- Code: typed, frozen dataclasses. Generous blank lines between logical blocks
  inside functions (after the docstring, between setup, computation and return,
  around loops and if-blocks). Dense functions get sent back.
- Docstrings: Google style, short and plain. No marketing words.
- API reference, docstrings, README and this file: impersonal, direct, short
  sentences.
- Quickstart pages (`docs/quickstart/`): the author's voice ("we"), short.
  Math is visible and comes first: a short paragraph with the idea and the
  defining equation, then the code, then a figure. Longer derivations go in a
  collapsed "The math" callout. Figures use the shared style (transparent
  background, grey text and axes, teal and orange maps, never magma) and
  Inter Display, which `docs/ipython` sets for every page; pages don't set
  fonts.
- All prose: GitHub alerts (README) or Quarto callouts (docs) for notes; the
  `---` dash sparingly. The name is **hessiankit** in prose: `**hessiankit**`
  in the docs, `<code><b>hessiankit</b></code>` in the README. Code imports it
  as `import hessiankit as hk`.

## Releases

Versions, tags, releases and PyPI are the author's. Never change `version` in
`pyproject.toml`. A published release tagged `hessiankit-<version>` runs
`.github/workflows/release.yml`: build, smoke test, trusted publishing.

## Git

- Work on `main`. Code commits are fine. No `Co-Authored-By` trailer.
- Push `main` to `origin` after each finished task.
