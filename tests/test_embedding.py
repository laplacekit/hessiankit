"""`nn.Embedding` under the diagonal: its rule hands over token ids, and `hk.Diagonal` takes them.

An embedding is a linear layer on one-hot inputs, with its weight stored `[V, E]`. The
references are the dense GGN from `torch.func` (`tests/reference.py`) and a twin that feeds
one-hot floats to an `nn.Linear(V, E, bias=False)` holding the transposed weight.
"""

import re
import warnings

import pytest
import torch
import torch.nn.functional as F
from reference import dense_ggn, softmax_hessian
from torch import Tensor, nn

import hessiankit as hk
from hessiankit.testing import check_reduction

# The rule ----------------------------------------------------------------------------------


def test_rule_gives_ids_per_position_with_padding_as_minus_one():
    emb = nn.Embedding(7, 3, padding_idx=0)
    ids = torch.tensor([[0, 4, 4], [6, 0, 2]], dtype=torch.int32)
    rule = hk.EmbeddingRule()

    got = rule.inputs(emb, ids)

    assert got.dtype == torch.int64
    assert got.tolist() == [[-1, 4, 4], [6, -1, 2]]
    assert rule.inputs(emb, torch.tensor([3, 5])).tolist() == [[3], [5]]
    assert rule.inputs(emb, torch.zeros(2, 2, 2, dtype=torch.long)).shape == (2, 4)
    assert rule.grads(emb, torch.randn(2, 3, 3)).shape == (2, 3, 3)
    assert rule.grads(emb, torch.randn(2, 3)).shape == (2, 1, 3)
    assert hk.EmbeddingRule.one_hot is True
    assert hk.EmbeddingRule.transposed is True


@pytest.mark.parametrize(
    "make,x,match",
    [
        (lambda: nn.Embedding(7, 3, max_norm=1.0), torch.tensor([[1, 2]]), "max_norm"),
        (
            lambda: nn.Embedding(7, 3, scale_grad_by_freq=True),
            torch.tensor([[1, 2]]),
            "scale_grad_by_freq",
        ),
        (lambda: nn.Embedding(7, 3), torch.tensor([[1.0, 2.0]]), "integer"),
        (lambda: nn.Embedding(7, 3), torch.tensor(3), "batch axis"),
        (lambda: nn.Embedding(7, 3), torch.arange(5), r"0, 1, \.\.\., 4"),
        (lambda: nn.Linear(3, 3), torch.tensor([[1, 2]]), "nn.Embedding"),
    ],
    ids=["max-norm", "scale-grad", "float", "scalar", "positions", "not-embedding"],
)
def test_rule_refuses(make, x, match):
    with pytest.raises(hk.UnsupportedLayerError, match=rf"e: .*{match}"):
        hk.EmbeddingRule().check(make(), x, "e")


def test_rule_takes_one_example_of_id_zero_unordered_flat_ids_and_sparse():
    rule = hk.EmbeddingRule()

    rule.check(nn.Embedding(7, 3), torch.tensor([0]), "e")
    rule.check(nn.Embedding(7, 3), torch.tensor([2, 0, 1]), "e")
    rule.check(nn.Embedding(7, 3, sparse=True), torch.tensor([[1, 2]]), "e")


# The diagonal from ids -----------------------------------------------------------------------

DT = torch.float64
V, E, C, N, T = 7, 3, 4, 5, 6
RULES = {**hk.DEFAULT_RULES, nn.Embedding: hk.EmbeddingRule()}
LAYERS = ["embed", "head"]


class TokenNet(nn.Module):
    """Token embedding, tanh, a linear head: logits `[N, T, C]` (or `[N, C]` on `[N]` ids)."""

    def __init__(self, vocab: int = V, padding_idx: int | None = None, sparse: bool = False):
        super().__init__()
        self.embed = nn.Embedding(vocab, E, padding_idx=padding_idx, sparse=sparse)
        self.head = nn.Linear(E, C)

    def features(self, ids: Tensor) -> Tensor:
        return self.embed(ids)

    def forward(self, ids: Tensor) -> Tensor:
        return self.head(torch.tanh(self.features(ids)))


class OneHotTwin(nn.Module):
    """`TokenNet` on one-hot floats: `nn.Linear(V, E, bias=False)` holds the weight's transpose."""

    def __init__(self, net: TokenNet):
        super().__init__()
        vocab = net.embed.num_embeddings
        self.embed = nn.Linear(vocab, E, bias=False).to(DT)
        self.head = nn.Linear(E, C).to(DT)
        self.pad = net.embed.padding_idx

        with torch.no_grad():
            self.embed.weight.copy_(net.embed.weight.T)
            self.head.load_state_dict(net.head.state_dict())

    def features(self, ids: Tensor) -> Tensor:
        x = F.one_hot(ids.long(), self.embed.in_features).to(DT)

        if self.pad is not None:
            x = x * (ids != self.pad).unsqueeze(-1)

        return self.embed(x)

    def forward(self, ids: Tensor) -> Tensor:
        return self.head(torch.tanh(self.features(ids)))


class Stacked(nn.Module):
    """Both halves `x[:, 0]` and `x[:, 1]` of `[N, 2, T]` through one call of `net`'s layers."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: Tensor) -> Tensor:
        n = x.shape[0]
        h = self.net.features(torch.cat([x[:, 0], x[:, 1]]))

        return self.net.head(torch.tanh(h.reshape(2, n, *h.shape[1:]).sum(0)))


def token_net(**kw) -> TokenNet:
    torch.manual_seed(0)

    return TokenNet(**kw).to(DT).eval()


def token_ids(*shape: int, vocab: int = V) -> Tensor:
    ids = torch.randint(0, vocab, shape, generator=torch.Generator().manual_seed(1))

    if ids.ndim == 2:
        ids[0, 1] = ids[0, 0]  # a token twice in one example

    return ids


def labels(*shape: int) -> Tensor:
    return torch.randint(0, C, shape, generator=torch.Generator().manual_seed(2))


def exact(f: Tensor) -> hk.OutputFactors:
    return hk.categorical(f, kind="exact")


def seq_hessian(f: Tensor) -> Tensor:
    """The cross-entropy's Hessian per example over all its outputs: `[N, T C, T C]`."""

    h = softmax_hessian(f.detach())

    if h.ndim == 3:
        return h

    return torch.stack([torch.block_diag(*hn) for hn in h])


def diagonal(model: nn.Module, x: Tensor, layers=("embed",), **kw) -> hk.Result:
    kw.setdefault("rules", RULES)

    return hk.compute(
        model, None, x, kw.pop("factors", exact), layers=list(layers), diagonal=True, **kw
    )


@pytest.mark.parametrize("shape", [(N, T), (N,)], ids=["positions", "flat"])
def test_diagonal_is_the_dense_ggn_diagonal(shape):
    model = token_net()
    ids = token_ids(*shape)

    got = diagonal(model, ids, LAYERS)
    want = dense_ggn(model, None, ids, seq_hessian(model(ids)))

    assert got.diagonal["embed"].weight.shape == (V, E)
    assert got.diagonal["embed"].bias is None
    torch.testing.assert_close(got.diagonal["embed"].weight, want["embed.weight"])
    torch.testing.assert_close(got.diagonal["head"].weight, want["head.weight"])


def _both(option: str, model: nn.Module, twin: nn.Module) -> tuple[hk.Result, hk.Result]:
    """The same call on the embedding and on its one-hot twin."""

    ids, y = token_ids(N, T), labels(N, T)
    gen = torch.Generator().manual_seed(3)
    mask = torch.rand(N, T, generator=gen) > 0.3

    if option == "stacked":
        x = torch.stack([ids, token_ids(N, T).flip(0)], 1)

        return (
            diagonal(Stacked(model), x, layers=["net.embed", "net.head"], stacked={"net.embed": 2}),
            diagonal(Stacked(twin), x, layers=["net.embed", "net.head"], stacked={"net.embed": 2}),
        )

    if option in ("position_mask", "void"):
        y = y.masked_fill(~mask, -100) if option == "void" else y
        pm = {"position_mask": lambda x: mask} if option == "position_mask" else {}
        kw = {"layers": LAYERS, "fisher": "exact", "rules": RULES, **pm}

        return (
            hk.diagonal(model, [(ids, y)], hk.Categorical(ignore_index=-100), **kw),
            hk.diagonal(twin, [(ids, y)], hk.Categorical(ignore_index=-100), **kw),
        )

    kw = {}

    if option == "weights":
        kw["weights"] = torch.tensor([1.0, 0.0, 2.0, 3.0, 0.5], dtype=DT)
    elif option == "masks":
        kw["masks"] = {"embed": mask, "head": mask}
    elif option == "signed":
        a = torch.randn(N, T * C, T * C, generator=gen, dtype=DT)
        h = a + a.transpose(1, 2)
        kw["factors"] = lambda f: hk.from_dense(h, (T, C))
    elif option == "create_graph":
        kw["create_graph"] = True

    return diagonal(model, ids, LAYERS, **kw), diagonal(twin, ids, LAYERS, **kw)


@pytest.mark.parametrize(
    "option",
    ["plain", "weights", "masks", "position_mask", "void", "stacked", "signed", "create_graph"],
)
def test_diagonal_equals_the_one_hot_twin(option):
    model = token_net()
    twin = OneHotTwin(model).eval()

    got, want = _both(option, model, twin)
    prefix = "net." if option == "stacked" else ""
    emb, head = f"{prefix}embed", f"{prefix}head"

    if option == "create_graph":
        assert got.diagonal[emb].weight.requires_grad

    torch.testing.assert_close(got.diagonal[emb].weight, want.diagonal[emb].weight.T)
    torch.testing.assert_close(got.diagonal[head].weight, want.diagonal[head].weight)
    torch.testing.assert_close(got.diagonal[emb].total_weight, want.diagonal[emb].total_weight)


def test_padding_row_is_zero_and_the_rest_is_the_twin_without_those_positions():
    model = token_net(padding_idx=2)
    twin = OneHotTwin(model).eval()
    ids = token_ids(N, T)
    ids[:, 0] = 2

    got = diagonal(model, ids)
    want = diagonal(twin, ids)

    assert bool((got.diagonal["embed"].weight[2] == 0).all())
    torch.testing.assert_close(got.diagonal["embed"].weight, want.diagonal["embed"].weight.T)


def test_all_padding_batch_adds_zero():
    model = token_net(padding_idx=2)
    ids = torch.full((N, T), 2)

    got = diagonal(model, ids, LAYERS, check_reuse=False)

    assert bool((got.diagonal["embed"].weight == 0).all())
    assert got.diagonal["embed"].total_weight.item() == N


def test_large_vocabulary_equals_the_twin():
    # The twin's one-hot input fits at this size (3.2M entries); the embedding never builds
    # one. Rows of tokens the batch doesn't use are exactly zero.
    vocab = 50_000
    model = token_net(vocab=vocab)
    twin = OneHotTwin(model).eval()
    ids = token_ids(4, 16, vocab=vocab)

    got = diagonal(model, ids).diagonal["embed"].weight
    want = diagonal(twin, ids).diagonal["embed"].weight.T

    used = torch.zeros(vocab, dtype=torch.bool)
    used[ids.flatten()] = True

    torch.testing.assert_close(got[used], want[used])
    assert bool((got[~used] == 0).all())


def test_check_reduction_of_the_diagonal_on_an_embedding():
    model = token_net()

    check_reduction(
        hk.Diagonal(),
        model,
        (token_ids(N, T), labels(N, T)),
        hk.Categorical(),
        reference=lambda block, layer: torch.diagonal(block).reshape(layer.weight_shape),
        view=lambda s: s.weight,
        layers=["embed"],
        rules=RULES,
    )


def test_user_reduction_with_one_hot_gets_ids():
    seen = []

    class Seen:
        requires = hk.Requirements(one_hot=True)

        def init(self, layer):
            return None

        def update(self, state, capture):
            layer = capture.layer
            seen.append((layer.one_hot, layer.d_in, layer.d_out, layer.groups, layer.has_bias))
            seen.append((capture.x.dtype, tuple(capture.x.shape), tuple(capture.d.shape)))

            return state

        def merge(self, a, b):
            return a

    model = token_net()
    ids = token_ids(N, T)
    hk.compute(model, None, ids, exact, layers=["embed"], reductions={"s": Seen()}, rules=RULES)

    assert seen[0] == (True, V, E, 1, False)
    assert seen[1] == (torch.int64, (N, T), (N, T, E))


def test_reductions_without_ids_refuse_an_embedding():
    model = token_net()

    with pytest.raises(
        hk.ConfigurationError, match=r"embed: .*reductions\['kron'\].*KFAC.*hk\.diagonal"
    ):
        hk.compute(
            model, None, token_ids(N, T), exact, layers=["embed"], kfac="expand", rules=RULES
        )


class FunctionalHead(nn.Module):
    """An embedding whose weight a functional head uses too, outside the embedding's call."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(V, E)

    def forward(self, ids: Tensor) -> Tensor:
        return F.linear(torch.tanh(self.embed(ids)), self.embed.weight[:C])


def test_embedding_weight_used_by_a_functional_head_raises_naming_layers():
    torch.manual_seed(0)
    model = FunctionalHead().to(DT).eval()

    with pytest.raises(hk.FunctionalReuseError, match=r"embed\.weight.*layers="):
        diagonal(model, token_ids(N, T))


def test_sparse_embedding_passes_the_gradient_check():
    ids = token_ids(N, T)

    got = diagonal(token_net(sparse=True), ids)
    want = diagonal(token_net(), ids)

    torch.testing.assert_close(got.diagonal["embed"].weight, want.diagonal["embed"].weight)


def test_int32_ids_equal_int64():
    model = token_net()
    ids = token_ids(N, T)

    got = diagonal(model, ids.int())
    want = diagonal(model, ids)

    torch.testing.assert_close(got.diagonal["embed"].weight, want.diagonal["embed"].weight)


# The default layers ----------------------------------------------------------------------------


def batches(model_ids: Tensor | None = None) -> list[tuple[Tensor, Tensor]]:
    return [(token_ids(N, T) if model_ids is None else model_ids, labels(N, T))]


def no_ids(method: str) -> str:
    return f"takes token ids, which {method} doesn't; hk.diagonal covers it"


def test_diagonal_covers_the_embedding_and_the_others_list_it():
    model = token_net()
    lik = hk.Categorical()

    r = hk.diagonal(model, batches(), lik, fisher="exact")

    assert list(r.diagonal) == ["embed", "head"]
    assert r.uncovered == {}
    assert list(hk.plan(model, batches()[0], lik, method="diagonal").layers) == LAYERS

    for call, method in ((hk.kfac, "KFAC"), (hk.ekfac, "EKFAC"), (hk.dense, "Dense")):
        r = call(model, batches(), lik)

        assert r.uncovered == {"embed.weight": no_ids(method)}, method

    p = hk.plan(model, batches()[0], lik)

    assert list(p.layers) == ["head"]
    assert dict(p.uncovered) == {"embed.weight": no_ids("KFAC")}


def test_estimate_and_check_reduction_with_kfac_list_the_embedding():
    model = token_net()
    lik = hk.Categorical()

    r = hk.estimate(model, batches(), lik, {"kron": hk.KFAC("expand")})

    assert list(r.kron) == ["head"]
    assert r.uncovered == {"embed.weight": no_ids("KFAC")}

    r = hk.estimate(model, batches(), lik, {"kron": hk.KFAC("expand"), "diagonal": hk.Diagonal()})

    assert r.uncovered == {"embed.weight": no_ids("KFAC")}

    r = hk.estimate(model, batches(), lik, {"diagonal": hk.Diagonal()})

    assert list(r.diagonal) == LAYERS

    check_reduction(hk.KFAC("expand"), model, batches()[0], lik)


def test_naming_the_embedding_for_kfac_raises_before_data():
    model = token_net()

    with pytest.raises(hk.ConfigurationError, match=r"embed: .*KFAC.*hk\.diagonal"):
        hk.kfac(model, batches(), hk.Categorical(), layers=["embed"])

    with pytest.raises(hk.ConfigurationError, match=r"embed: .*Dense.*hk\.diagonal"):
        hk.plan(model, batches()[0], hk.Categorical(), method="dense", layers=["embed", "head"])


def test_dense_size_check_leaves_a_large_embedding_out():
    torch.manual_seed(0)
    model = TokenNet(vocab=50_000).to(DT).eval()

    r = hk.dense(model, batches(token_ids(N, T, vocab=50_000)), hk.Categorical())

    assert list(r.dense) == ["head"]
    assert r.uncovered == {"embed.weight": no_ids("Dense")}


class GPTLike(nn.Module):
    """Token and position embeddings; positions as Hugging Face passes them (`[1, T]`) or as
    nanoGPT does (`torch.arange(T)`, no batch axis)."""

    def __init__(self, batch_axis: bool = True, length: int = T):
        super().__init__()
        self.wte = nn.Embedding(V, E)
        self.wpe = nn.Embedding(length, E)
        self.head = nn.Linear(E, C)
        self.batch_axis = batch_axis

    def forward(self, ids: Tensor) -> Tensor:
        pos = torch.arange(ids.shape[1])
        pos = pos[None] if self.batch_axis else pos

        return self.head(torch.tanh(self.wte(ids) + self.wpe(pos)))


def gpt(batch_axis: bool = True, length: int = T) -> GPTLike:
    torch.manual_seed(0)

    return GPTLike(batch_axis, length).to(DT).eval()


@pytest.mark.parametrize(
    "batch_axis,length,reason",
    [
        (True, T, r"its input has 1 row, not one per example \(5\): shared by the batch"),
        (False, N, r"its rule refuses its input: wpe: its ids are 0, 1, \.\.\., 4 .*arange"),
        (False, 2 * N, r"its rule refuses its input: wpe: .*arange"),
        (False, 3, r"its rule refuses its input: wpe: .*arange"),
    ],
    ids=["hugging-face", "nanogpt-t-n", "nanogpt-t-2n", "nanogpt-t-3"],
)
def test_position_embedding_shared_by_the_batch_is_uncovered(batch_axis, length, reason):
    model = gpt(batch_axis, length)
    ids = token_ids(N, length)

    r = hk.diagonal(model, [(ids, labels(N, length))], hk.Categorical(), fisher="exact")

    assert list(r.diagonal) == ["wte", "head"]
    assert set(r.uncovered) == {"wpe.weight"}
    assert re.search(reason, r.uncovered["wpe.weight"]), r.uncovered["wpe.weight"]


class SharedInput(nn.Module):
    """A linear layer on a constant `[1, D]` input, broadcast over the batch."""

    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(E, E)
        self.bias = nn.Linear(E, E)
        self.head = nn.Linear(E, C)
        self.register_buffer("const", torch.ones(1, E))

    def forward(self, x: Tensor) -> Tensor:
        return self.head(torch.tanh(self.inp(x) + self.bias(self.const)))


def test_linear_on_a_batch_shared_input_is_uncovered():
    torch.manual_seed(0)
    model = SharedInput().to(DT).eval()
    x = torch.randn(N, E, dtype=DT)

    r = hk.diagonal(model, [(x, labels(N))], hk.Categorical(), fisher="exact")

    assert list(r.diagonal) == ["inp", "head"]
    assert r.uncovered["bias.weight"] == (
        "its input has 1 row, not one per example (5): shared by the batch, as a position embedding"
    )


class Siamese(nn.Module):
    """One encoder on both halves of `[N, 2, D]`, stacked as `torch.cat` on dim 0."""

    def __init__(self):
        super().__init__()
        self.enc = nn.Linear(E, E)
        self.head = nn.Linear(E, C)

    def forward(self, x: Tensor) -> Tensor:
        n = x.shape[0]
        h = torch.tanh(self.enc(torch.cat([x[:, 0], x[:, 1]])))

        return self.head(h[:n] - h[n:])


def test_k_n_rows_without_stacked_list_the_stacked_hint():
    torch.manual_seed(0)
    model = Siamese().to(DT).eval()
    data = [(torch.randn(N, 2, E, dtype=DT), labels(N))]

    r = hk.diagonal(model, data, hk.Categorical(), fisher="exact")

    assert list(r.diagonal) == ["head"]
    assert "pass stacked={'enc': 2}" in r.uncovered["enc.weight"]

    r = hk.diagonal(model, data, hk.Categorical(), fisher="exact", stacked={"enc": 2})

    assert list(r.diagonal) == ["enc", "head"]


def test_named_layer_with_shared_input_raises_capture_error():
    with pytest.raises(hk.CaptureError, match="wpe"):
        hk.diagonal(gpt(), batches(), hk.Categorical(), layers=["wpe"])


def test_gpt2_first_batch_of_one_then_more_raises_naming_wpe():
    # With one example in the first batch, [1, T] is one row per example, so wpe is taken;
    # the next batch shows it isn't.
    ids, y = token_ids(N, T), labels(N, T)

    with pytest.raises(hk.CaptureError, match="wpe"):
        hk.diagonal(gpt(), [(ids[:1], y[:1]), (ids, y)], hk.Categorical())


class Scaled(nn.Embedding):
    """An embedding scaled after the lookup, as Gemma 3's: not `nn.Embedding`'s output."""

    def forward(self, ids: Tensor) -> Tensor:
        return super().forward(ids) * 2.0


def test_embedding_subclass_with_another_forward_is_uncovered():
    model = token_net()
    model.embed = Scaled(V, E).to(DT)

    r = hk.diagonal(model, batches(), hk.Categorical(), fisher="exact")

    assert list(r.diagonal) == ["head"]
    assert "subclasses nn.Embedding, but its output isn't" in r.uncovered["embed.weight"]


# Low precision ---------------------------------------------------------------------------------


class Pooled(nn.Module):
    """Embedding, mean over the tokens, a linear head: logits `[N, C]`."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(V, E)
        self.head = nn.Linear(E, C)

    def forward(self, ids: Tensor) -> Tensor:
        return self.head(torch.tanh(self.embed(ids).mean(1)))


def test_bfloat16_diagonal_of_a_plain_embedding_with_a_row_repeated_1000_times():
    # Pooled over the tokens, every position of a row gets the same gradient. torch's
    # bfloat16 embedding backward sums them in bfloat16, too coarse for the gradient check
    # (31% off at 1,000), so the check is skipped for a plain nn.Embedding, without a warning.
    torch.manual_seed(0)
    model = Pooled().to(torch.bfloat16).eval()
    ids = torch.full((4, 1000), 3)
    y = labels(4)

    with warnings.catch_warnings():
        warnings.simplefilter("error", hk.HessiankitWarning)
        got = hk.diagonal(model, [(ids, y)], hk.Categorical(), fisher="exact", dtype=DT)

    want = hk.diagonal(model.to(DT), [(ids, y)], hk.Categorical(), fisher="exact")

    torch.testing.assert_close(
        got.diagonal["embed"].weight, want.diagonal["embed"].weight, rtol=0.05, atol=1e-8
    )


class Renamed(nn.Embedding):
    """A subclass with `nn.Embedding`'s own forward."""


def test_bfloat16_embedding_subclass_is_left_out_and_warns_when_named():
    model = token_net()
    model.embed = Renamed(V, E).to(DT)
    model = model.to(torch.bfloat16)
    data = [(token_ids(N, T), labels(N, T))]

    r = hk.diagonal(model, data, hk.Categorical(), fisher="exact")

    assert list(r.diagonal) == ["head"]
    assert "Renamed subclasses nn.Embedding" in r.uncovered["embed.weight"]
    assert "bfloat16" in r.uncovered["embed.weight"]

    with pytest.warns(hk.HessiankitWarning, match=r"embed: .*nn\.Embedding"):
        hk.diagonal(model, data, hk.Categorical(), fisher="exact", layers=["embed"])


# Mixing Hessian types in one pass --------------------------------------------------------------


class KFACSkippingIds(hk.KFAC):
    """KFAC that takes layers on token ids and leaves them alone, next to `hk.Diagonal`."""

    requires = hk.Requirements(signs_allowed=False, one_hot=True)

    def init(self, layer):
        return None if layer.one_hot else super().init(layer)

    def update(self, state, capture):
        return state if capture.layer.one_hot else super().update(state, capture)

    def merge(self, a, b):
        return a if a is None else super().merge(a, b)


def test_one_pass_kfac_and_diagonal_equals_two_calls():
    model = token_net()
    ids = token_ids(N, T)
    reductions = {"rest": KFACSkippingIds("expand"), "diagonal": hk.Diagonal()}

    one = hk.compute(model, None, ids, exact, layers=LAYERS, reductions=reductions)
    kron = hk.compute(model, None, ids, exact, layers=["head"], kfac="expand")
    diag = hk.compute(model, None, ids, exact, layers=["embed"], diagonal=True)

    assert one.extra["rest"]["embed"] is None
    torch.testing.assert_close(one.extra["rest"]["head"].a, kron.kron["head"].a)
    torch.testing.assert_close(one.extra["rest"]["head"].g, kron.kron["head"].g)
    torch.testing.assert_close(one.diagonal["embed"].weight, diag.diagonal["embed"].weight)


def test_one_pass_through_estimate_over_batches():
    # The docs' snippet: hk.estimate over two batches merges the None state of the embedding.
    model = token_net()
    data = batches() + batches()
    reductions = {"rest": KFACSkippingIds("expand"), "diagonal": hk.Diagonal()}

    got = hk.estimate(model, data, hk.Categorical(), reductions, fisher="exact")
    want = hk.diagonal(model, data, hk.Categorical(), fisher="exact")

    assert got.uncovered == {}
    assert got.extra["rest"]["embed"] is None
    assert got.extra["rest"]["head"].a.shape == (E + 1, E + 1)
    torch.testing.assert_close(got.diagonal["embed"].weight, want.diagonal["embed"].weight)


# Found in review -------------------------------------------------------------------------------


class PosEmb(nn.Embedding):
    """BART's learned position embedding: takes `[N, T]` ids, looks up `arange(T)` `[1, T]`."""

    def forward(self, ids: Tensor) -> Tensor:
        return super().forward(torch.arange(ids.shape[1])[None])


class Bartish(nn.Module):
    def __init__(self):
        super().__init__()
        self.wte = nn.Embedding(V, E)
        self.pos = PosEmb(T, E)
        self.head = nn.Linear(E, C)

    def forward(self, ids: Tensor) -> Tensor:
        return self.head(torch.tanh(self.wte(ids) + self.pos(ids)))


def test_embedding_subclass_whose_output_is_shared_by_the_batch_is_uncovered():
    torch.manual_seed(0)
    model = Bartish().to(DT).eval()

    for call in (hk.kfac, hk.diagonal):
        r = call(model, batches(), hk.Categorical())

        assert "pos" not in (r.diagonal or r.kron)
        assert "pos.weight" in r.uncovered

    assert "output isn't nn.Embedding's" in r.uncovered["pos.weight"]

    with pytest.raises(hk.CaptureError, match="pos"):
        hk.diagonal(model, batches(), hk.Categorical(), layers=["pos"])


class Flattened(nn.Module):
    """A linear layer on the batch flattened with its positions, as OPT's `fc1`."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(E, E)
        self.head = nn.Linear(E, C)

    def forward(self, x: Tensor) -> Tensor:
        h = torch.tanh(self.fc(x.reshape(-1, E))).reshape(x.shape)

        return self.head(h)


def test_flattened_positions_are_not_told_to_pass_stacked_alone():
    torch.manual_seed(0)
    model = Flattened().to(DT).eval()
    x = torch.randn(N, T, E, dtype=DT)

    r = hk.diagonal(model, [(x, labels(N, T))], hk.Categorical(), fisher="exact")

    assert "fc.weight" in r.uncovered
    assert "x.reshape(-1, D)" in r.uncovered["fc.weight"]
    assert "isn't covered" in r.uncovered["fc.weight"]
