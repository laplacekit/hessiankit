"""Independent references for the tests: dense Hessians through `torch.func`, and the dense
matrices the factorizations stand for, built by hand from their fields. Nothing here imports
the package."""

import math

import torch
from torch import Tensor


def nll(kind_name: str, f: Tensor, **kw) -> Tensor:
    """Per-example negative log-likelihood of `f` (`[N, *output_shape]`), shape `[N]`.

    Missing targets are zeros; they do not change the Hessian of any of the three.
    """

    targets = kw.get("targets")

    if kind_name == "categorical":
        class_dim = kw.get("class_dim", -1)
        assert -f.ndim <= class_dim < f.ndim, class_dim
        class_dim %= f.ndim
        logp = f.log_softmax(class_dim)

        if targets is None:
            targets = torch.zeros(f.shape[:class_dim] + f.shape[class_dim + 1 :], dtype=torch.long)

        picked = logp.gather(class_dim, targets.long().unsqueeze(class_dim)).squeeze(class_dim)

        return -picked.reshape(f.shape[0], -1).sum(-1)

    if kind_name == "bernoulli":
        y = torch.zeros_like(f) if targets is None else targets.to(f.dtype)
        per = torch.nn.functional.binary_cross_entropy_with_logits(f, y, reduction="none")

        return per.reshape(f.shape[0], -1).sum(-1)

    if kind_name == "gaussian":
        y = torch.zeros_like(f) if targets is None else targets.to(f.dtype)
        sigma = torch.as_tensor(kw.get("sigma", 1.0), dtype=f.dtype)
        per = 0.5 * (y - f) ** 2 / sigma**2

        return per.reshape(f.shape[0], -1).sum(-1)

    raise ValueError(kind_name)


def nll_hessian(kind_name: str, f: Tensor, keep_graph: bool = False, **kw) -> Tensor:
    """Per-example Hessian of the negative log-likelihood in `f`, shape `[N, K, K]`.

    Each example's Hessian comes from `torch.func.hessian` of its own scalar loss. With
    `keep_graph`, `f` is not detached, so the Hessians are differentiable in it.
    """

    n = f.shape[0]
    k = math.prod(f.shape[1:])
    hessians = []

    for i in range(n):
        sub = {
            key: (value[i : i + 1] if key == "targets" and value is not None else value)
            for key, value in kw.items()
        }

        def loss(fi: Tensor, sub: dict = sub) -> Tensor:
            return nll(kind_name, fi.unsqueeze(0), **sub).sum()

        fi = f[i] if keep_graph else f[i].detach()
        hessians.append(torch.func.hessian(loss)(fi).reshape(k, k))

    return torch.stack(hessians)


def outer_sum(fac) -> Tensor:
    """`sum_e s_e v_e v_e^T` per example, shape `[N, K, K]`."""

    v = fac.vectors.reshape(fac.vectors.shape[0], fac.vectors.shape[1], -1)
    signs = torch.ones(v.shape[:2], dtype=v.dtype) if fac.signs is None else fac.signs

    return torch.einsum("en,enk,enl->nkl", signs.to(v.dtype), v, v)


def dense_ggn(module, params, x: Tensor, hessian, keep_graph: bool = False) -> dict[str, Tensor]:
    """Diagonal of `sum_n J_n^T H_n J_n` for every parameter, from per-example Jacobians.

    `J_n` is `torch.func.jacrev` of `functional_call` on example `n` alone. `hessian` is
    either the per-example output Hessians `[N, K, K]` or output factors, whose signed outer
    products give them. `params` (full names) override the module's own; `None` uses them.
    With `keep_graph`, `params` are not detached, so the result is differentiable in them.
    """

    if not isinstance(hessian, Tensor):
        hessian = outer_sum(hessian)

    theta = {k: v.detach() for k, v in module.named_parameters()}
    theta.update({k: v if keep_graph else v.detach() for k, v in (params or {}).items()})

    def output(p: dict, xi: Tensor) -> Tensor:
        return torch.func.functional_call(module, p, (xi.unsqueeze(0),))[0].reshape(-1)

    diag = {k: torch.zeros_like(v) for k, v in theta.items()}

    for i in range(x.shape[0]):
        jac = torch.func.jacrev(output)(theta, x[i])

        for k, j in jac.items():
            j = j.reshape(j.shape[0], -1)  # [K, P]
            d = torch.einsum("kp,kl,lp->p", j, hessian[i].to(j.dtype), j)
            diag[k] = diag[k] + d.reshape(diag[k].shape)

    return diag


class _Run(torch.nn.Module):
    """Runs `run(model, x)`, so `functional_call` can swap the model's parameters."""

    def __init__(self, model, run) -> None:
        super().__init__()
        self.m = model
        self.run = run

    def forward(self, x):
        return self.run(self.m, x)


def ggn_block(model, run, x, hessian: Tensor, names: list[str]) -> Tensor:
    """`sum_n J_n^T H_n J_n` for the parameters `names`, their dense GGN block.

    `J_n` is `torch.func.jacrev` of example `n`'s output (`run(model, x_n)`, flattened) in
    those parameters, flattened and concatenated in the order of `names`, with example `n`
    alone; `x` is a tensor or a dict of tensors with the batch first. `hessian` holds the
    output Hessians `[N, K, K]`.
    """

    wrap = _Run(model, run)
    theta = {f"m.{k}": v.detach() for k, v in model.named_parameters()}
    total = 0

    for i in range(hessian.shape[0]):
        xi = {k: v[i : i + 1] for k, v in x.items()} if isinstance(x, dict) else x[i : i + 1]

        def output(sub: dict, xi=xi) -> Tensor:
            return torch.func.functional_call(wrap, {**theta, **sub}, (xi,))[0].reshape(-1)

        jac = torch.func.jacrev(output)({f"m.{k}": theta[f"m.{k}"] for k in names})
        j = torch.cat([v.reshape(v.shape[0], -1) for v in jac.values()], 1)
        total = total + j.T @ hessian[i].to(j.dtype) @ j

    return total


def ggn_block_trace(model, run, x, hessian: Tensor, names: list[str]) -> float:
    """The trace of `ggn_block`."""

    return ggn_block(model, run, x, hessian, names).trace().item()


def by_rows(block: Tensor, d_out: int, d_in: int) -> Tensor:
    """A block over `[W flat, b]` reordered to the rows of `[W | b]`, as `kron(G, A)` has them.

    `W` is `[d_out, d_in]` row-major; each output row takes its weights, then its bias.
    """

    w = torch.arange(d_out * d_in).reshape(d_out, d_in)
    order = torch.cat([w, d_out * d_in + torch.arange(d_out)[:, None]], 1).reshape(-1)

    return block[order][:, order]


def ggn_rows(model, run, x, hessian: Tensor, layer: str) -> Tensor:
    """The dense GGN block of `layer` (`ggn_block`), in the rows of `[W | b]` with a bias."""

    module = model.get_submodule(layer)
    weight = module.weight
    names = [f"{layer}.weight"]

    if getattr(module, "bias", None) is None:
        return ggn_block(model, run, x, hessian, names)

    block = ggn_block(model, run, x, hessian, [*names, f"{layer}.bias"])

    return by_rows(block, weight.shape[0], weight[0].numel())


def per_example_hessian(loss, f: Tensor, y: Tensor | None) -> Tensor:
    """`[N, K, K]`: the Hessian of `loss(f_n, y_n)` in `f_n`, one example at a time."""

    k = math.prod(f.shape[1:])
    out = []

    for i in range(f.shape[0]):
        yi = None if y is None else y[i : i + 1]

        def one(fi: Tensor, yi=yi) -> Tensor:
            return loss(fi.unsqueeze(0), yi)

        out.append(torch.func.hessian(one)(f[i].detach()).reshape(k, k))

    return torch.stack(out)


def softmax_hessian(f: Tensor, y: Tensor | None = None) -> Tensor:
    """The cross-entropy's Hessian in the logits `[..., C]`: PSD, with a zero eigenvalue."""

    p = f.softmax(-1)

    return torch.diag_embed(p) - p[..., :, None] * p[..., None, :]


def cauchy(f: Tensor, y: Tensor) -> Tensor:
    """The Cauchy loss `sum log(1 + (y - f)^2)`, not convex: its Hessian has negative signs."""

    return torch.log1p((y - f) ** 2).sum()


def relative(a: Tensor, b: Tensor) -> float:
    """`||a - b|| / ||b||` (Frobenius), with `a` cast to `b`'s dtype."""

    return float((a.to(b.dtype) - b).norm() / b.norm())


# Dense matrices of the factorizations, in the gradient matrices' order ----------------------


def basis(qa: Tensor, qg: Tensor) -> Tensor:
    """`Q_G ⊗ Q_A`, block-diagonal over the groups for stacked bases `[G, ., .]`."""

    if qa.dim() == 2:
        return torch.kron(qg, qa)

    return torch.block_diag(*[torch.kron(g, a) for g, a in zip(qg, qa, strict=True)])


def kron_matrix(k) -> Tensor:
    """KFAC's approximation of the summed block, `(G ⊗ A) / W`, from an `hk.LayerKron`, in
    float64."""

    a, g = k.a.to(torch.float64), k.g.to(torch.float64)
    pairs = [(g, a)] if a.dim() == 2 else zip(g, a, strict=True)

    return torch.block_diag(*[torch.kron(gi, ai) for gi, ai in pairs]) / k.total_weight


def ekfac_matrix(e) -> Tensor:
    """EKFAC's summed block `Q diag(scale) Q^T`, `Q = Q_G ⊗ Q_A`, from an `hk.LayerEKFAC`, in
    float64."""

    q = basis(e.qa.to(torch.float64), e.qg.to(torch.float64))

    return q @ torch.diag(e.scale.to(torch.float64).reshape(-1)) @ q.T
