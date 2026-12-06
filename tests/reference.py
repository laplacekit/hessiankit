"""Independent references for the tests: dense Hessians through `torch.func`."""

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
